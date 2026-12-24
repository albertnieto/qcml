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

"""The PennyLane backend. Works inside ``jax.jit``, ``jax.vmap`` and ``jax.grad``.

Importing it enables 64-bit JAX, like the rest of qcml's quantum code.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pennylane as qml

from qcml.backends.base import Backend, Objective
from qcml.circuits import Circuit

jax.config.update("jax_enable_x64", True)

_FIXED = {
    "h": qml.Hadamard,
    "x": qml.PauliX,
    "y": qml.PauliY,
    "z": qml.PauliZ,
    "s": qml.S,
    "t": qml.T,
    "cx": qml.CNOT,
    "cz": qml.CZ,
    "swap": qml.SWAP,
    "ccx": qml.Toffoli,
}
_ANGLES = {
    "rx": qml.RX,
    "ry": qml.RY,
    "rz": qml.RZ,
    "p": qml.PhaseShift,
    "u": qml.U3,
    "crz": qml.CRZ,
    "cp": qml.ControlledPhaseShift,
    "rxx": qml.IsingXX,
    "ryy": qml.IsingYY,
    "rzz": qml.IsingZZ,
}


def _apply(name: str, qubits: tuple, *values) -> None:
    wires = list(qubits)
    if name in ("delay", "barrier"):
        return  # no effect on an ideal state
    if name in _FIXED:
        _FIXED[name](wires=wires)
    elif name in _ANGLES:
        _ANGLES[name](*values, wires=wires)
    elif name == "cu":
        qml.ctrl(qml.U3, control=wires[0])(*values, wires=wires[1])
    elif name == "gphase":
        qml.GlobalPhase(-values[0])  # PennyLane's sign is the opposite one
    elif name == "pauli_rot":
        qml.PauliRot(values[0], values[1], wires=wires)
    elif name == "unitary":
        qml.QubitUnitary(jnp.asarray(values[0]), wires=wires)
    elif name == "amplitudes":
        qml.StatePrep(jnp.asarray(values[0]), wires=wires)
    else:  # "controlled"
        n_controls, inner, *rest = values
        qml.ctrl(_apply, control=wires[:n_controls])(
            inner, tuple(wires[n_controls:]), *rest
        )


class PennyLaneBackend(Backend):
    """State vectors from PennyLane's ``default.qubit``."""

    name = "pennylane"

    def state(self, circuit: Circuit, params=None):
        """See :meth:`Backend.state`."""
        circuit.require_static()
        params = circuit.check_params(params)
        device = qml.device("default.qubit", wires=circuit.n_qubits)

        @qml.qnode(device, diff_method="backprop")
        def run(values):
            for gate in circuit.resolved(values):
                _apply(*gate)
            return qml.state()

        state = run(params)
        # A circuit that ignores a batch of parameters still gives one row each.
        if params.ndim == 2 and state.ndim == 1:
            state = jnp.broadcast_to(state, (params.shape[0], state.shape[0]))
        return state

    def objective(self, circuit: Circuit, of_state) -> Objective:
        """See :meth:`Backend.objective`. Compiled, with gradients from JAX."""
        circuit.require_static()

        def cost(params):
            return of_state(self.state(circuit, params))

        value = jax.jit(cost)
        value_and_grad = jax.jit(jax.value_and_grad(cost))

        def both(params) -> tuple[float, np.ndarray]:
            result, gradient = value_and_grad(jnp.asarray(params, dtype=float))
            return float(result), np.asarray(gradient)

        return Objective(
            lambda params: float(value(jnp.asarray(params, dtype=float))), both
        )
