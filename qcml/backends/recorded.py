# Copyright 2026 Albert Nieto

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Record a model's circuit once, then only compute its angles.

Through :class:`~qcml.backends.pennylane_device.BackendDevice`, PennyLane builds a
new circuit object for every run, which training does thousands of times. Here the
gates are recorded once as a :class:`~qcml.circuits.Circuit` whose angles are
parameters. JAX computes the angles, the backend gets one table with a row per
run, and the gradient is the parameter-shift rule carried back by JAX.

A circuit that cannot be recorded (gates that take an array, sampling, other
measurements, gates that depend on the data) runs through PennyLane as before.
"""

from __future__ import annotations

import logging

import jax
import jax.numpy as jnp
import numpy as np
import pennylane as qml

from qcml.backends.base import _CONTROLLED
from qcml.backends.pennylane_device import _SAME, BackendDevice, _supported
from qcml.circuits import Circuit, Parameter

logger = logging.getLogger(__name__)


def model_qnode(dev, data_gradient: bool = False, **settings):
    """``qml.qnode(dev, **settings)``, but recorded once if ``dev`` runs a backend.

    The circuit's first argument holds the trained values. A gradient with respect
    to another argument (the data) raises ``NotImplementedError``, unless
    ``data_gradient=True``; it then costs two more runs per angle that uses data.

    Example:
        >>> import pennylane as qml
        >>> from qcml.backends.pennylane_device import BackendDevice
        >>> from qcml.backends.recorded import model_qnode
        >>> @model_qnode(BackendDevice("pennylane", wires=1))
        ... def circuit(angle):
        ...     qml.RY(angle, wires=0)
        ...     return qml.expval(qml.PauliZ(0))
        >>> round(float(circuit(0.0)), 6)
        1.0
    """

    def decorate(fn):
        qnode = qml.QNode(fn, dev, **settings)
        # A hardware backend (``prefetch``) batches its own jobs.
        recordable = isinstance(dev, BackendDevice) and not hasattr(
            dev.backend, "prefetch"
        )
        if recordable:
            return _Recorded(fn, dev, qnode, data_gradient)
        return qnode

    return decorate


class _NotRecordable(Exception):
    pass


@jax.custom_jvp
def _data(value):
    return value


@_data.defjvp
def _no_gradient(primals, tangents):
    raise NotImplementedError(
        "on a backend, gradients exist for the circuit's first argument only"
    )


class _Recorded:
    def __init__(self, fn, dev, qnode, data_gradient):
        self.fn, self.dev, self.qnode = fn, dev, qnode
        self.data_gradient = data_gradient
        self._plans: dict = {}  # one per shape of the arguments

    def __call__(self, params, *data):
        if not self.data_gradient:
            data = tuple(jax.tree.map(_data, data))
        plan = self._plan(params, data)
        if plan is None:
            return self.qnode(params, *data)
        return plan(params, data)

    def recorded(self, params, *data) -> bool:
        """Whether calls with arguments of these shapes use a recorded circuit."""
        return self._plan(params, data) is not None

    def _plan(self, params, data):
        key = str(
            jax.tree.map(lambda a: (jnp.shape(a), jnp.result_type(a)), (params, data))
        )
        if key not in self._plans:
            try:
                self._plans[key] = _Plan(
                    self.fn, self.dev, params, data, self.data_gradient
                )
            except _NotRecordable as reason:
                logger.info(
                    "running %s through PennyLane: %s", self.fn.__name__, reason
                )
                self._plans[key] = None
        return self._plans[key]


class _Plan:
    def __init__(self, fn, dev, params, data, data_gradient):
        self.dev = dev
        found: dict = {}

        def angles(params, data):
            returned = []

            def run():
                returned.append(fn(params, *data))
                return returned[-1]

            tape = qml.tape.make_qscript(run)()
            if tape.shots.total_shots is not None:
                raise _NotRecordable("it samples with shots")
            (tape,), _ = qml.devices.preprocess.decompose(
                tape, stopping_condition=_supported, name="recorded"
            )
            gates, values = [], []
            for op in tape.operations:
                qubits = tuple(dev.wires.index(w) for w in op.wires)
                if op.name in _SAME:
                    name, extra = _SAME[op.name], ()
                elif op.name == "GlobalPhase":
                    continue  # no effect on expectation values or probabilities
                elif op.name == "PauliRot":
                    name, extra = "pauli_rot", (op.hyperparameters["pauli_word"],)
                elif op.name in ("Identity", "Barrier"):
                    continue
                else:
                    raise _NotRecordable(f"the gate {op.name} takes an array")
                slots = [Parameter(len(values) + i) for i in range(len(op.data))]
                for value in op.data:
                    if jnp.ndim(value) != 0:
                        raise _NotRecordable(f"an angle of {op.name} is an array")
                    values.append(jnp.real(value))
                gates.append((name, qubits, *slots, *extra))
            found["gates"] = gates
            found["measured"] = [self._measured(m) for m in tape.measurements]
            found["single"] = not isinstance(returned[0], (tuple, list))
            return jnp.stack(values) if values else jnp.zeros(0)

        try:
            shape = jax.eval_shape(angles, params, data).shape
        except jax.errors.ConcretizationTypeError as error:
            raise _NotRecordable("its gates depend on the values") from error
        self.circuit = Circuit(len(dev.wires), found["gates"])
        self.measured, self.single = found["measured"], found["single"]
        self.sizes = [size for _, _, size in self.measured]
        self.angles = jax.jit(angles)
        self.trained = self._trained(params, data, shape[0], data_gradient)
        self.run = self._differentiable()

    def _measured(self, measurement):
        name = type(measurement).__name__
        if name == "ProbabilityMP":
            wires = measurement.wires or self.dev.wires
            qubits = [self.dev.wires.index(w) for w in wires]
            return "probabilities", qubits, 2 ** len(qubits)
        if name == "ExpectationMP" and measurement.obs.pauli_rep is not None:
            return "expectation", self.dev._words(measurement.obs), 1
        raise _NotRecordable(f"it measures {name}")

    def _trained(self, params, data, n_angles, data_gradient) -> np.ndarray:
        """Which angles need a slope: found by differentiating once."""
        leaves, tree = jax.tree.flatten(params)
        if not n_angles:
            return np.zeros(0, dtype=int)
        rng = np.random.default_rng(0)

        def draw(leaf):
            return jnp.asarray(rng.uniform(0.1, 1.0, jnp.shape(leaf)))

        point = jax.tree.unflatten(tree, [draw(leaf) for leaf in leaves])
        # The data is drawn too: an angle w * x has no slope in w where x is 0.
        other = jax.tree.map(draw, data)
        argnums = (0, 1) if data_gradient else 0
        slopes = jax.jacfwd(self.angles, argnums)(point, other)
        used = np.zeros(n_angles, dtype=bool)
        for slope in jax.tree.leaves(slopes):
            used |= np.any(np.asarray(slope).reshape(n_angles, -1) != 0, axis=1)
        return np.flatnonzero(used)

    def _values(self, table: np.ndarray) -> np.ndarray:
        """What is measured, for every row of angles, side by side."""
        backend = self.dev.backend
        columns = []
        for kind, what, _ in self.measured:
            if kind == "expectation":
                values = backend.expectation(self.circuit, what, table)
                columns.append(np.asarray(values).reshape(len(table), 1))
            else:
                values = backend.probabilities(self.circuit, table, qubits=what)
                columns.append(np.asarray(values).reshape(len(table), -1))
        return np.concatenate(columns, axis=1).astype(float)

    def _forward(self, angles):
        angles = np.asarray(angles, dtype=float)
        table = angles.reshape(int(np.prod(angles.shape[:-1])), angles.shape[-1])
        return self._values(table).reshape(angles.shape[:-1] + (sum(self.sizes),))

    def _backward(self, angles, cotangent):
        """``cotangent . d(values)/d(angles)`` by the parameter-shift rule."""
        angles = np.asarray(angles, dtype=float)
        cotangent = np.asarray(cotangent, dtype=float)
        table = angles.reshape(int(np.prod(angles.shape[:-1])), angles.shape[-1])
        weights = cotangent.reshape(len(table), -1)
        controlled = {
            slot.index
            for gate in self.circuit.gates
            if gate[0] in _CONTROLLED
            for slot in gate[2:]
            if isinstance(slot, Parameter)
        }
        root = np.sqrt(2)
        moves = []  # (angle, step, factor)
        for i in self.trained:
            if i in controlled:  # the four-term rule
                near, far = (root + 1) / (4 * root), -(root - 1) / (4 * root)
                for step, factor in ((np.pi / 2, near), (3 * np.pi / 2, far)):
                    moves += [(i, step, factor), (i, -step, -factor)]
            else:
                moves += [(i, np.pi / 2, 0.5), (i, -np.pi / 2, -0.5)]
        gradient = np.zeros_like(table)
        if moves:
            moved = np.repeat(table[None], len(moves), axis=0)
            for k, (i, step, _) in enumerate(moves):
                moved[k, :, i] += step
            values = self._values(moved.reshape(-1, table.shape[1]))
            values = values.reshape(len(moves), len(table), -1)
            for k, (i, _, factor) in enumerate(moves):
                gradient[:, i] += factor * np.sum(values[k] * weights, axis=1)
        return gradient.reshape(angles.shape)

    def _differentiable(self):
        size = sum(self.sizes)
        dtype = jax.dtypes.canonicalize_dtype(np.float64)

        def call(angles):
            shape = angles.shape[:-1] + (size,)
            return jax.pure_callback(
                self._forward,
                jax.ShapeDtypeStruct(shape, dtype),
                angles,
                vmap_method="broadcast_all",
            )

        run = jax.custom_vjp(call)

        def backward(angles, cotangent):
            gradient = jax.pure_callback(
                self._backward,
                jax.ShapeDtypeStruct(angles.shape, angles.dtype),
                angles,
                cotangent,
                vmap_method="broadcast_all",
            )
            return (gradient,)

        run.defvjp(lambda angles: (call(angles), angles), backward)
        return run

    def __call__(self, params, data):
        flat = self.run(self.angles(params, data))
        parts, start = [], 0
        for kind, _, size in self.measured:
            part = flat[..., start : start + size]
            parts.append(part[..., 0] if kind == "expectation" else part)
            start += size
        return parts[0] if self.single else tuple(parts)
