# Copyright 2024 Albert Nieto

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""State-vector simulator.

Gates are applied by contracting their matrix with only the qubits they act
on (a tensor contraction). Memory therefore grows as ``2**n`` with the number
of qubits, instead of ``4**n`` for building the full matrix of every gate.
"""

from __future__ import annotations

from typing import Any

from .backend import ArrayBackend, get_backend
from .circuit import QuantumCircuit
from .gates import GATES


class QuantumSimulator:
    """Simulate a :class:`~qcml.simulator.QuantumCircuit` on a state vector.

    Args:
        num_qubits: Number of qubits. The state starts in ``|0...0>``.
        backend: ``"numpy"``, ``"jax"`` or ``"torch"``. Defaults to the
            backend set with :func:`~qcml.simulator.set_backend`.
        seed: Seed for :meth:`measure_all`. Use it for reproducible samples.

    Attributes:
        state: Current state vector with shape ``(2**num_qubits,)``.
    """

    def __init__(
        self, num_qubits: int, backend: str | None = None, seed: int | None = None
    ):
        if num_qubits < 1:
            raise ValueError("A simulator needs at least one qubit.")
        self.num_qubits = num_qubits
        self.backend: ArrayBackend = get_backend(backend)
        self.seed = seed
        self._seed_used = False
        self.reset()

    def reset(self) -> None:
        """Return the state to ``|0...0>``."""
        initial = [0.0] * (2**self.num_qubits)
        initial[0] = 1.0
        self.state = self.backend.asarray(initial)

    def _gate_matrix(self, gate_info: dict[str, Any]):
        name = gate_info["name"]
        params = gate_info.get("params") or {}
        if "matrix" in params:
            return self.backend.asarray(params["matrix"])
        if name not in GATES:
            raise ValueError(f"Unknown gate {name!r}.")
        _, builder = GATES[name]
        kwargs = {k: v for k, v in params.items() if k != "matrix"}
        return builder(backend=self.backend, **kwargs)

    def apply_gate(self, matrix, targets: list[int]) -> None:
        """Apply a unitary ``matrix`` to the qubits in ``targets``.

        Args:
            matrix: Array of shape ``(2**k, 2**k)`` where ``k = len(targets)``.
            targets: Qubits the gate acts on. For controlled gates the first
                target is the control.
        """
        bk = self.backend
        k = len(targets)
        n = self.num_qubits
        expected = (2**k, 2**k)
        if tuple(matrix.shape) != expected:
            raise ValueError(
                f"Gate on {k} qubit(s) must have shape {expected}, got {tuple(matrix.shape)}."
            )
        gate = bk.reshape(matrix, (2,) * (2 * k))
        state = bk.reshape(self.state, (2,) * n)
        # Contract the gate's input indices with the target axes of the state.
        state = bk.tensordot(gate, state, axes=(list(range(k, 2 * k)), list(targets)))
        # tensordot puts the new target axes first; move them back in place.
        state = bk.moveaxis(state, list(range(k)), list(targets))
        self.state = bk.reshape(state, (2**n,))

    def run(self, circuit: QuantumCircuit) -> None:
        """Apply every gate of ``circuit`` to the current state."""
        if circuit.num_qubits != self.num_qubits:
            raise ValueError(
                f"Circuit has {circuit.num_qubits} qubits but the simulator has "
                f"{self.num_qubits}."
            )
        for gate_info in circuit.get_gate_sequence():
            self.apply_gate(self._gate_matrix(gate_info), gate_info["targets"])

    def get_probabilities(self):
        """Return the probability of every basis state, shape ``(2**n,)``."""
        return self.backend.probabilities(self.state)

    def measure_all(self, num_shots: int = 1):
        """Sample basis-state indices from the current state.

        The state itself is not changed.

        Args:
            num_shots: Number of samples to draw.

        Returns:
            An integer array with shape ``(num_shots,)``.
        """
        seed = None if self._seed_used else self.seed
        self._seed_used = True
        return self.backend.sample(self.get_probabilities(), num_shots, seed)
