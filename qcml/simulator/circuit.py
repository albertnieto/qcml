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

"""A lightweight description of a quantum circuit as a list of gates."""

from __future__ import annotations

from typing import Any

from .gates import GATES


class QuantumCircuit:
    """An ordered list of gates acting on ``num_qubits`` qubits.

    Qubit ``0`` is the most significant bit of a basis-state index, the same
    convention as PennyLane. Gate methods return the circuit, so calls can be
    chained.

    Example:
        >>> from qcml.simulator import QuantumCircuit, QuantumSimulator
        >>> bell = QuantumCircuit(2).h(0).cnot(0, 1)
        >>> sim = QuantumSimulator(2)
        >>> sim.run(bell)
        >>> [round(float(p), 3) for p in sim.get_probabilities()]
        [0.5, 0.0, 0.0, 0.5]
    """

    def __init__(self, num_qubits: int):
        if num_qubits < 1:
            raise ValueError("A circuit needs at least one qubit.")
        self.num_qubits = num_qubits
        self.gates: list[dict[str, Any]] = []

    def __len__(self) -> int:
        return len(self.gates)

    def __repr__(self) -> str:
        return f"QuantumCircuit(num_qubits={self.num_qubits}, gates={len(self)})"

    def _check_targets(self, targets: list[int]) -> None:
        for q in targets:
            if not 0 <= q < self.num_qubits:
                raise ValueError(
                    f"Qubit index {q} is out of range for a "
                    f"{self.num_qubits}-qubit circuit."
                )
        if len(set(targets)) != len(targets):
            raise ValueError(f"A gate cannot act twice on the same qubit: {targets}.")

    def _append(self, name: str, targets: list[int], params=None) -> QuantumCircuit:
        self._check_targets(targets)
        gate: dict[str, Any] = {"name": name, "targets": targets}
        if params is not None:
            gate["params"] = params
        self.gates.append(gate)
        return self

    # Single-qubit gates
    def x(self, target: int) -> QuantumCircuit:
        return self._append("X", [target])

    def y(self, target: int) -> QuantumCircuit:
        return self._append("Y", [target])

    def z(self, target: int) -> QuantumCircuit:
        return self._append("Z", [target])

    def h(self, target: int) -> QuantumCircuit:
        return self._append("H", [target])

    def s(self, target: int) -> QuantumCircuit:
        return self._append("S", [target])

    def t(self, target: int) -> QuantumCircuit:
        return self._append("T", [target])

    def rx(self, target: int, theta) -> QuantumCircuit:
        return self._append("RX", [target], {"theta": theta})

    def ry(self, target: int, theta) -> QuantumCircuit:
        return self._append("RY", [target], {"theta": theta})

    def rz(self, target: int, theta) -> QuantumCircuit:
        return self._append("RZ", [target], {"theta": theta})

    # Two-qubit gates
    def cnot(self, control: int, target: int) -> QuantumCircuit:
        return self._append("CNOT", [control, target])

    def cz(self, control: int, target: int) -> QuantumCircuit:
        return self._append("CZ", [control, target])

    def swap(self, qubit1: int, qubit2: int) -> QuantumCircuit:
        return self._append("SWAP", [qubit1, qubit2])

    def add_gate(
        self, name: str, targets: list[int], params: dict[str, Any] | None = None
    ) -> QuantumCircuit:
        """Append any gate.

        Args:
            name: A gate name from :data:`qcml.simulator.gates.GATES`, or any
                name when ``params`` contains a ``"matrix"`` entry.
            targets: Qubits the gate acts on, in order.
            params: Gate parameters, e.g. ``{"theta": 0.5}`` for rotations or
                ``{"matrix": U}`` for a custom unitary of shape
                ``(2**len(targets), 2**len(targets))``.
        """
        params_given = params or {}
        if name not in GATES and "matrix" not in params_given:
            raise ValueError(
                f"Unknown gate {name!r}. Use one of {sorted(GATES)} or pass a "
                "custom unitary with params={'matrix': U}."
            )
        return self._append(name, list(targets), params)

    def get_gate_sequence(self) -> list[dict[str, Any]]:
        """Return the gates in the order they are applied."""
        return self.gates
