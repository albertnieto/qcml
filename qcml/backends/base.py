# Copyright 2026 Albert Nieto
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""What every backend can do. Only :meth:`Backend.state` differs between them."""

from __future__ import annotations

import functools
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np

from qcml.backends import density
from qcml.circuits import Circuit, Parameter
from qcml.circuits.ir import rows, walk
from qcml.measurement import basis_change, group_qubit_wise, signs
from qcml.noise import NoiseModel

# Gates whose values need four extra runs for the gradient instead of two.
_CONTROLLED = frozenset({"crz", "cu", "controlled"})


def _checked_state(state: Callable) -> Callable:
    """``state`` with an error for a wrong shape or a length that is not 1."""

    @functools.wraps(state)
    def checked(self, circuit, params=None):
        result = state(self, circuit, params)
        batch = () if params is None else np.shape(params)[:-1]
        want = (*batch, 2**circuit.n_qubits)
        problem = None
        if np.shape(result) != want:
            problem = f"an array of shape {np.shape(result)}, not {want}"
        elif (values := _concrete(result)) is not None:
            # The squared length without a copy of the states, which can be large.
            parts = np.ascontiguousarray(values, dtype=complex).view(float)
            squares = np.einsum("...i,...i->...", parts, parts)
            if not np.all(np.abs(np.sqrt(squares) - 1) < 1e-4):  # also catches NaN
                problem = "a state that does not have length 1"
        if problem:
            raise ValueError(
                f"the backend {self.name!r} returned {problem}; test it with "
                "qcml.backends.check_backend"
            )
        return result

    return checked


def _concrete(array) -> np.ndarray | None:
    """The numbers of ``array``, or ``None`` while JAX is only tracing it."""
    try:
        return np.asarray(array)
    except Exception as error:
        if type(error).__name__ != "TracerArrayConversionError":
            raise
        return None


def _array_module(array):
    """NumPy, or ``jax.numpy`` for JAX arrays, so that gradients keep working."""
    if isinstance(array, np.ndarray):
        return np
    import jax.numpy as jnp

    return jnp


def circuit_backend(backend):
    """The ``backend`` a quantum model has to reach through
    :class:`~qcml.backends.pennylane_device.BackendDevice`.

    ``None`` for qcml's own PennyLane backend: that is the simulator a model uses
    without a backend, where JAX compiles the circuits and their gradients. A
    ``BackendDevice`` gets each gradient from extra runs, which is much slower.
    """
    if backend == "pennylane":
        return None
    if isinstance(backend, Backend) and type(backend).__module__ == (
        "qcml.backends.pennylane"
    ):
        return None
    return backend


def _check_words(observable, n_qubits: int) -> None:
    for word, _ in observable:
        if len(word) != n_qubits or set(word) - set("IXYZ"):
            raise ValueError(f"Pauli word {word!r} does not fit {n_qubits} qubits")


def _pauli_action(word: str) -> tuple[int, np.ndarray]:
    """``(P v)[i] = phase[i] * v[i ^ flip]`` for the Pauli word ``P``."""
    n = len(word)
    index = np.arange(2**n)
    flip, phase = 0, np.ones(2**n, dtype=complex)
    for q, letter in enumerate(word):
        position = n - 1 - q
        bit = (index >> position) & 1
        if letter in "XY":
            flip |= 1 << position
        if letter == "Y":
            phase *= np.where(bit, 1j, -1j)
        elif letter == "Z":
            phase *= 1 - 2 * bit
    return flip, phase


def _one_set(circuit: Circuit, params) -> np.ndarray:
    params = np.asarray(circuit.check_params(params), dtype=float)
    if params.ndim != 1:
        raise ValueError("an objective takes one set of parameters")
    return params


def shift_gradient(measure: Callable, circuit: Circuit, params) -> np.ndarray:
    """Gradient of ``measure(circuit with values)`` by the parameter shift rule.

    ``measure`` must be linear in the density matrix: an expectation value, a
    probability or a squared overlap.

    Raises:
        ValueError: If a parameter is inside an ``if`` or ``while`` block, where
            the rule does not hold.
    """
    _refuse_trained_blocks(circuit)
    params = np.asarray(params, dtype=float)
    gates = circuit.resolved(params)
    gradient = np.zeros(len(params))

    def moved(position: int, slot: int, step: float) -> float:
        gate = list(gates[position])
        gate[slot] = gate[slot] + step
        changed = [*gates[:position], tuple(gate), *gates[position + 1 :]]
        return float(measure(Circuit(circuit.n_qubits, changed)))

    def difference(position: int, slot: int, step: float) -> float:
        return moved(position, slot, step) - moved(position, slot, -step)

    for position, gate in enumerate(circuit.gates):
        for slot in range(2, len(gate)):
            parameter = gate[slot]
            if not isinstance(parameter, Parameter) or parameter.scale == 0:
                continue
            near = difference(position, slot, np.pi / 2)
            if gate[0] in _CONTROLLED:
                far = difference(position, slot, 3 * np.pi / 2)
                root = np.sqrt(2)
                slope = ((root + 1) * near - (root - 1) * far) / (4 * root)
            else:
                slope = near / 2
            gradient[parameter.index] += parameter.scale * slope
    return gradient


def _one_slot_each(circuit: Circuit) -> tuple[Circuit, list[Parameter]]:
    """``circuit`` with a parameter of its own for every value that is trained.

    Value ``k`` of the new circuit is ``sources[k]`` of the old one. A circuit that
    already uses each parameter once, as it is, comes back unchanged.
    """
    used = [v for gate in circuit.gates for v in gate[2:] if isinstance(v, Parameter)]
    if used == [Parameter(i) for i in range(circuit.n_params)]:
        return circuit, used
    count = iter(range(len(used)))
    gates = [
        (
            *g[:2],
            *(Parameter(next(count)) if isinstance(v, Parameter) else v for v in g[2:]),
        )
        for g in circuit.gates
    ]
    return Circuit(circuit.n_qubits, gates), used


def _refuse_trained_blocks(circuit: Circuit) -> None:
    for gate in circuit.gates:
        if gate[0] in ("if", "while") and any(
            isinstance(v, Parameter) for inner in walk([gate]) for v in inner[2:]
        ):
            raise ValueError("a parameter inside an if or while block has no gradient")


def expectation_of_state(state, observable: Sequence[tuple[str, float]], n_qubits: int):
    """Expectation value of a sum of Pauli words in state vectors.

    See :meth:`Backend.expectation` for the arguments.
    """
    if isinstance(state, np.ndarray):
        from qcml.backends.builtin import averages

        states = np.ascontiguousarray(state, dtype=complex)
        rows = states.reshape(-1, 2**n_qubits)
        found = averages(rows, list(observable), n_qubits)
        return found.reshape(state.shape[:-1]) if state.ndim > 1 else found[0]
    _check_words(observable, n_qubits)
    xp = _array_module(state)
    index = np.arange(2**n_qubits)
    total = 0.0
    for word, coefficient in observable:
        flip, phase = _pauli_action(word)
        # A word of only I and Z is diagonal: nothing has to move.
        moved = phase * (state[..., index ^ flip] if flip else state)
        total = total + coefficient * xp.sum(xp.conj(state) * moved, axis=-1).real
    return total


class WeightedForm(NamedTuple):
    """An observable plus weighted overlaps with fixed states, as a function of a state.

    Its value is ``<state| O |state> + sum w |<other|state>|^2``. Backends with their
    own gradients recognise it in :meth:`Backend.objective`; the others call it.
    """

    observable: list
    overlaps: list = []  # (weight, state)

    def __call__(self, state):
        n = round(np.log2(state.shape[-1]))
        xp = _array_module(state)
        total = expectation_of_state(state, self.observable, n)
        for weight, other in self.overlaps:
            total = total + weight * xp.abs(xp.vdot(other, state)) ** 2
        return total


def _check_weighted(circuit: Circuit, params, measured, weights, wanted) -> tuple:
    """The input of :meth:`Backend.weighted_gradient` as arrays and a set."""
    _refuse_trained_blocks(circuit)
    params = np.asarray(params, dtype=float)
    if params.ndim != 2 or params.shape[1] != circuit.n_params:
        raise ValueError(
            f"params needs one row per run with {circuit.n_params} values, "
            f"got the shape {params.shape}"
        )
    n_values = 0
    for kind, what in measured:
        if kind not in ("expectation", "probabilities"):
            raise ValueError(
                f"measured takes 'expectation' and 'probabilities', got {kind!r}"
            )
        n_values += 1 if kind == "expectation" else 2 ** len(what)
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (len(params), n_values):
        raise ValueError(
            f"weights needs the shape {(len(params), n_values)}, got {weights.shape}"
        )
    return params, weights, set(range(circuit.n_params) if wanted is None else wanted)


class Objective(NamedTuple):
    """A cost of a circuit: ``value(params)`` and ``value_and_grad(params)``."""

    value: Callable
    value_and_grad: Callable


class Backend(ABC):
    """Runs circuits.

    ``params`` has shape ``(n_params,)``, or ``(batch, n_params)`` to run the
    circuit once per row; results then start with a batch axis. Qubit 0 is the
    most significant bit of a basis state.
    """

    name: str

    def __init_subclass__(cls, **kwargs):
        """Check what ``state`` returns in backends that are not part of qcml."""
        super().__init_subclass__(**kwargs)
        if "state" in cls.__dict__ and not cls.__module__.startswith("qcml."):
            cls.state = _checked_state(cls.__dict__["state"])

    @abstractmethod
    def state(self, circuit: Circuit, params=None):
        """The final state, shape ``(2**n,)`` or ``(batch, 2**n)``.

        It has length (norm) 1. A backend of your own that returns anything else
        raises ``ValueError``.
        """

    def apply_kraus(
        self, rho: np.ndarray, kraus: Sequence[np.ndarray], qubits: tuple[int, ...]
    ) -> np.ndarray:
        r""":math:`\sum_k K_k \rho K_k^\dagger`: the heavy step of noisy runs.

        Every gate, error and measurement of a circuit with noise or measurement
        goes through this method, so a fast backend can replace it (or
        :meth:`apply_channels`, for many at once). The rules of the noise (timing,
        order, measurement results) stay in qcml.

        Args:
            rho: Complex matrix of shape ``(2**n, 2**n)``, qubit 0 the most
                significant bit. It must not be changed.
            kraus: Matrices of shape ``(2**k, 2**k)``, not always unitary. The
                first of ``qubits`` is their most significant bit.
            qubits: ``k`` different qubits.

        Returns:
            A new matrix of the shape of ``rho``.
        """
        return density.apply_channels(rho, [(kraus, qubits)])

    def apply_channels(self, rho: np.ndarray, channels: Sequence[tuple]) -> np.ndarray:
        """:meth:`apply_kraus` for several channels, one after another.

        qcml collects everything between two measurements and calls this once, which
        costs less than a call for each gate and error.

        Args:
            rho: As for :meth:`apply_kraus`. It must not be changed.
            channels: Pairs ``(kraus, qubits)``, with the Kraus matrices as one
                complex array of shape ``(number, 2**k, 2**k)``.

        Returns:
            A new matrix of the shape of ``rho``.
        """
        if type(self).apply_kraus is Backend.apply_kraus:
            return density.apply_channels(rho, channels)
        for kraus, qubits in channels:
            rho = self.apply_kraus(rho, kraus, qubits)
        return rho

    def _branches(
        self, circuit: Circuit, params, noise: NoiseModel | None
    ) -> tuple[list[dict], bool]:
        """Density matrices by bit values, one dict per batch row."""
        params = circuit.check_params(params)
        params = np.asarray(params, dtype=float)
        batch, batched = rows(circuit.resolved(params), params)
        n = circuit.n_qubits
        out = []
        for gates in batch:
            if gates and gates[0][0] == "amplitudes":
                start = self.state(Circuit(n, gates[:1]))
                gates = gates[1:]
            else:
                start = np.eye(1, 2**n)[0]
            out.append(
                density.simulate(
                    n,
                    circuit.n_bits,
                    gates,
                    np.asarray(start),
                    noise,
                    self.apply_channels,
                )
            )
        return out, batched

    def density_matrix(
        self, circuit: Circuit, params=None, noise: NoiseModel | None = None
    ) -> np.ndarray:
        """The mixed state, averaged over all measurement results.

        Args:
            circuit: The circuit, with or without measurement.
            params: As for :meth:`state`.
            noise: Errors to add.

        Returns:
            Shape ``(2**n, 2**n)``, or with a batch axis first.

        Raises:
            ValueError: With more than 12 qubits.
        """
        branches, batched = self._branches(circuit, params, noise)
        rhos = [sum(by_bits.values()) for by_bits in branches]
        return np.stack(rhos) if batched else rhos[0]

    def bit_probabilities(
        self, circuit: Circuit, params=None, noise: NoiseModel | None = None
    ) -> dict[str, float]:
        """The chance of each set of values of the classical bits at the end.

        Returns:
            ``{"10": 0.5, ...}``; the leftmost character is classical bit 0.

        Raises:
            ValueError: For a batch of parameters.
        """
        branches, batched = self._branches(circuit, params, noise)
        if batched:
            raise ValueError("bit_probabilities takes one set of parameters")
        return {
            "".join(map(str, key)): float(np.trace(rho).real)
            for key, rho in sorted(branches[0].items())
        }

    def probabilities(
        self,
        circuit: Circuit,
        params=None,
        qubits: Sequence[int] | None = None,
        noise: NoiseModel | None = None,
    ):
        """Outcome probabilities of ``qubits`` (default: all), in the given order.

        With measurement in the circuit, the average over all results.

        Raises:
            ValueError: If a qubit is repeated or outside the circuit.
        """
        n = circuit.n_qubits
        qubits = list(range(n)) if qubits is None else list(qubits)
        if len(set(qubits)) != len(qubits) or any(not 0 <= q < n for q in qubits):
            raise ValueError(f"qubits {qubits} must be distinct and below {n}")
        if noise is None and not circuit.is_dynamic:
            state = self.state(circuit, params)
            probs = _array_module(state).abs(state) ** 2
        else:
            rho = self.density_matrix(circuit, params, noise)
            probs = np.clip(np.diagonal(rho, axis1=-2, axis2=-1).real, 0, None)
            if noise is not None and noise.readout:
                errors = [noise.readout_of(q) for q in range(n)]
                probs = np.apply_along_axis(
                    density.flip_probabilities, -1, probs, errors
                )
        batch = probs.shape[:-1]
        lead = len(batch)
        probs = probs.reshape(batch + (2,) * n)
        rest = tuple(lead + q for q in range(n) if q not in qubits)
        probs = probs.sum(axis=rest) if rest else probs
        kept = sorted(qubits)
        order = list(range(lead)) + [lead + kept.index(q) for q in qubits]
        return probs.transpose(order).reshape(batch + (2 ** len(qubits),))

    def expectation(
        self,
        circuit: Circuit,
        observable: Sequence[tuple[str, float]],
        params=None,
        noise: NoiseModel | None = None,
        shots: int | None = None,
        seed: int = 0,
    ):
        """Expectation value of a sum of Pauli words.

        Args:
            circuit: The circuit.
            observable: Pairs ``(word, coefficient)``; the leftmost letter of a
                word such as ``"ZIX"`` belongs to qubit 0. Coefficients are real.
            params: Values of the circuit's parameters.
            noise: Errors to add.
            shots: Estimate from this many simulated runs per group of words
                (see :func:`qcml.measurement.group_qubit_wise`) instead of
                computing the exact value. The gates that turn a measurement to X
                or Y also suffer ``noise``, as on real hardware.
            seed: Seed of the simulated runs.

        Raises:
            ValueError: If a word does not fit the circuit, or ``shots`` is not
                a positive integer.
        """
        n = circuit.n_qubits
        observable = list(observable)
        _check_words(observable, n)
        if shots is not None:
            return self._estimate(circuit, observable, params, noise, shots, seed)
        if noise is None and not circuit.is_dynamic:
            return expectation_of_state(self.state(circuit, params), observable, n)
        rho = self.density_matrix(circuit, params, noise)
        # tr(rho P) is the sum of the expectation values in the columns of rho.
        total = 0.0
        index = np.arange(2**n)
        for word, coefficient in observable:
            flip, phase = _pauli_action(word)
            values = phase * rho[..., index ^ flip, index]
            total = total + coefficient * values.sum(axis=-1).real
        return total

    def _estimate(self, circuit, observable, params, noise, shots, seed):
        if int(shots) != shots or shots < 1:
            raise ValueError(f"shots must be a positive integer, got {shots!r}")
        total = sum(c for word, c in observable if set(word) <= {"I"})
        for number, (basis, terms) in enumerate(group_qubit_wise(observable)):
            rotated = Circuit(circuit.n_qubits, [*circuit.gates, *basis_change(basis)])
            probs = np.asarray(
                self.probabilities(rotated, params, noise=noise), dtype=float
            )
            rng = np.random.default_rng([seed, number])
            table = probs.reshape(-1, probs.shape[-1])
            counts = np.stack(
                [rng.multinomial(int(shots), p / p.sum()) for p in table]
            ).reshape(probs.shape)
            for word, coefficient in terms:
                total = total + coefficient * (counts @ signs(word)) / shots
        return total

    def objective(self, circuit: Circuit, of_state: Callable) -> Objective:
        """``of_state(final state)`` as a function of the parameters.

        ``of_state`` must be a quadratic form ``<state| M |state>``, such as an
        expectation value or a squared overlap. The gradient comes from the
        parameter shift rule: the circuit is run again with one value moved,
        twice per value, or four times inside a controlled gate. Both functions
        of the result take parameters of shape ``(n_params,)``.
        """

        def value(params) -> float:
            return float(of_state(self.state(circuit, _one_set(circuit, params))))

        def value_and_grad(params) -> tuple[float, np.ndarray]:
            params = _one_set(circuit, params)
            gradient = shift_gradient(
                lambda bound: float(of_state(self.state(bound))), circuit, params
            )
            return value(params), gradient

        return Objective(value, value_and_grad)

    def expectation_objective(
        self,
        circuit: Circuit,
        observable: Sequence[tuple[str, float]],
        noise: NoiseModel | None = None,
        shots: int | None = None,
        seed: int = 0,
    ) -> Objective:
        """:meth:`expectation` as a function of the parameters, with gradient.

        Arguments as for :meth:`expectation`. With ``shots``, the gradient is
        estimated from the same simulated runs and so is noisy.
        """
        observable = list(observable)
        n = circuit.n_qubits
        _check_words(observable, n)
        if noise is None and shots is None and not circuit.is_dynamic:
            return self.objective(circuit, WeightedForm(observable))

        def measure(bound: Circuit) -> float:
            return float(self.expectation(bound, observable, None, noise, shots, seed))

        def value(params) -> float:
            return measure(circuit.bind(_one_set(circuit, params)))

        def value_and_grad(params) -> tuple[float, np.ndarray]:
            params = _one_set(circuit, params)
            return value(params), shift_gradient(measure, circuit, params)

        return Objective(value, value_and_grad)

    @property
    def _own_gradients(self) -> bool:
        """Whether :meth:`weighted_gradient` is the backend's own."""
        return type(self).weighted_gradient is not Backend.weighted_gradient

    def measured_values(self, circuit: Circuit, params, measured) -> np.ndarray:
        """Several results of a circuit side by side, one row per row of ``params``.

        Args:
            circuit: The circuit.
            params: Shape ``(rows, n_params)``.
            measured: Pairs ``("expectation", observable)``, which give one column,
                and ``("probabilities", qubits)``, which give ``2**len(qubits)``.

        Returns:
            Real numbers of shape ``(rows, n_values)``.
        """
        columns = []
        for kind, what in measured:
            if kind == "expectation":
                values = self.expectation(circuit, what, params)
            elif kind == "probabilities":
                values = self.probabilities(circuit, params, qubits=what)
            else:
                raise ValueError(
                    f"measured takes 'expectation' and 'probabilities', got {kind!r}"
                )
            columns.append(np.asarray(values).reshape(len(params), -1))
        return np.concatenate(columns, axis=1).astype(float)

    def weighted_gradient(
        self,
        circuit: Circuit,
        params,
        measured,
        weights,
        wanted: Sequence[int] | None = None,
    ) -> np.ndarray:
        r"""Slopes of a weighted sum of results, for many rows of parameters.

        Row ``r`` of the result is the gradient of
        :math:`\sum_k w_{rk} v_k(\theta_r)`, where :math:`v_k` are the columns of
        :meth:`measured_values`. Training a model asks for this in every step.

        Here it costs two circuit runs per angle and row (parameter-shift rule;
        four for an angle of a controlled gate). A simulator that can go backwards
        through a circuit should replace this method: for one row the weighted sum
        is a single observable, so one pass is enough for all angles.
        :func:`qcml.backends.check_backend` tests it.

        Args:
            circuit: The circuit. Its fixed values are single values, no batches.
            params: Shape ``(rows, n_params)``.
            measured: As for :meth:`measured_values`.
            weights: Real numbers of shape ``(rows, n_values)``.
            wanted: Parameters whose slope is needed (default: all). The others
                may be left at 0.

        Returns:
            Shape ``(rows, n_params)``.

        Raises:
            ValueError: If a shape does not fit, or a parameter is inside an ``if``
                or ``while`` block.
        """
        params, weights, wanted = _check_weighted(
            circuit, params, measured, weights, wanted
        )
        gradient = np.zeros_like(params)
        circuit, sources = _one_slot_each(circuit)
        controlled = {
            v.index
            for gate in circuit.gates
            if gate[0] in _CONTROLLED
            for v in gate[2:]
            if isinstance(v, Parameter)
        }
        root = np.sqrt(2)
        moves = []  # (slot, step, factor)
        for slot, source in enumerate(sources):
            if source.index not in wanted or source.scale == 0:
                continue
            if slot in controlled:  # the four-term rule
                near, far = (root + 1) / (4 * root), -(root - 1) / (4 * root)
                for step, factor in ((np.pi / 2, near), (3 * np.pi / 2, far)):
                    moves += [(slot, step, factor), (slot, -step, -factor)]
            else:
                moves += [(slot, np.pi / 2, 0.5), (slot, -np.pi / 2, -0.5)]
        if not moves or not len(params):
            return gradient
        table = np.stack([s.value(params) for s in sources], axis=1)
        moved = np.repeat(table[None], len(moves), axis=0)
        for k, (slot, step, _) in enumerate(moves):
            moved[k, :, slot] += step
        values = self.measured_values(
            circuit, moved.reshape(-1, table.shape[1]), measured
        ).reshape(len(moves), len(params), -1)
        for k, (slot, _, factor) in enumerate(moves):
            source = sources[slot]
            slope = factor * np.sum(values[k] * weights, axis=1)
            gradient[:, source.index] += source.scale * slope
        return gradient

    def gradient(
        self,
        circuit: Circuit,
        observable: Sequence[tuple[str, float]],
        params=None,
        noise: NoiseModel | None = None,
    ) -> np.ndarray:
        """How :meth:`expectation` changes with each parameter.

        Args:
            circuit: The circuit.
            observable: As for :meth:`expectation`.
            params: Shape ``(n_params,)``.
            noise: Errors to add.

        Raises:
            ValueError: If a parameter is inside an ``if`` or ``while`` block.
        """
        objective = self.expectation_objective(circuit, observable, noise)
        return objective.value_and_grad(params)[1]

    def sample(
        self,
        circuit: Circuit,
        params=None,
        shots: int = 1024,
        seed: int = 0,
        noise: NoiseModel | None = None,
    ) -> np.ndarray:
        """Simulated measurements of every qubit.

        Returns:
            Bits of shape ``(shots, n)`` or ``(batch, shots, n)``; column ``q``
            is qubit ``q``.

        Raises:
            ValueError: If ``shots`` is not a positive integer.
        """
        if int(shots) != shots or shots < 1:
            raise ValueError(f"shots must be a positive integer, got {shots!r}")
        probs = np.asarray(
            self.probabilities(circuit, params, noise=noise), dtype=float
        )
        rng = np.random.default_rng(seed)
        rows = probs.reshape(-1, probs.shape[-1])
        outcomes = np.stack(
            [rng.choice(len(p), size=int(shots), p=p / p.sum()) for p in rows]
        )
        shifts = np.arange(circuit.n_qubits - 1, -1, -1)
        bits = (outcomes[..., None] >> shifts) & 1
        return bits.reshape(probs.shape[:-1] + (int(shots), circuit.n_qubits))
