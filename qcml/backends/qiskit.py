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

"""The Qiskit backend (optional: ``pip install "qcml[qiskit]"``).

Qiskit numbers qubits the other way round: its qubit 0 is the least significant
bit. Placing qcml's qubit ``q`` on Qiskit's qubit ``n - 1 - q`` makes the two
state vectors identical. This backend returns values only: no gradients.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Statevector

from qcml.backends.base import Backend
from qcml.circuits import Circuit
from qcml.circuits.ir import batch_size

_PAULI = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1, -1]),
}
_SAME_NAME = frozenset(
    [
        "h",
        "x",
        "y",
        "z",
        "s",
        "t",
        "rx",
        "ry",
        "rz",
        "p",
        "u",
        "cx",
        "cz",
        "swap",
        "ccx",
        "crz",
        "cp",
        "rxx",
        "ryy",
        "rzz",
    ]
)


def _rotation(angle: float, word: str) -> np.ndarray:
    matrix = np.eye(1)
    for letter in word:
        matrix = np.kron(matrix, _PAULI[letter])
    half = angle / 2
    return np.cos(half) * np.eye(len(matrix)) - 1j * np.sin(half) * matrix


def _append(qc: QuantumCircuit, name: str, qubits: tuple, *values) -> None:
    """Add one gate; ``qubits`` are positions in ``qc`` in qcml's order."""
    wires = [qc.num_qubits - 1 - q for q in qubits]
    if name in _SAME_NAME:
        getattr(qc, name)(*(float(v) for v in values), *wires)
    elif name == "cu":
        qc.cu(*(float(v) for v in values), 0.0, *wires)
    elif name == "gphase":
        qc.global_phase += float(values[0])
    elif name in ("unitary", "pauli_rot"):
        matrix = (
            values[0] if name == "unitary" else _rotation(float(values[0]), values[1])
        )
        # A Qiskit matrix reads its qubit list from the least significant bit.
        qc.append(UnitaryGate(np.asarray(matrix)), wires[::-1])
    else:  # "controlled"
        n_controls, inner, *rest = values
        k = len(qubits) - n_controls
        body = QuantumCircuit(k)
        _append(body, inner, tuple(range(k)), *rest)
        gate = body.to_gate().control(n_controls, annotated=False)
        qc.append(gate, wires[:n_controls] + wires[n_controls:][::-1])


def _row(gate: tuple, i: int) -> tuple:
    """Gate number ``i`` of a batch: batched values are indexed, others kept."""
    name, qubits, *values = gate
    if batch_size(name, tuple(values)) is None:
        return gate
    inner, start = (values[1], 2) if name == "controlled" else (name, 0)
    for k in range(start, len(values)):
        if batch_size(inner, (values[k],)) is not None:
            values[k] = values[k][i]
    return (name, qubits, *values)


def _run(n: int, gates: list) -> np.ndarray:
    """The state vector for gates whose values are not batched."""
    qc = QuantumCircuit(n)
    start = np.zeros((2,) * n, dtype=complex)
    start[(0,) * n] = 1
    for name, qubits, *values in gates:
        if name == "amplitudes":
            index = [slice(None) if q in qubits else 0 for q in range(n)]
            block = np.asarray(values[0]).reshape((2,) * len(qubits))
            start[(0,) * n] = 0
            start[tuple(index)] = block.transpose(np.argsort(qubits))
        else:
            _append(qc, name, qubits, *values)
    return np.asarray(Statevector(start.reshape(-1)).evolve(qc).data)


class QiskitBackend(Backend):
    """State vectors from Qiskit."""

    name = "qiskit"

    def state(self, circuit: Circuit, params=None):
        """See :meth:`Backend.state`."""
        params = np.asarray(circuit.check_params(params), dtype=float)
        gates = circuit.resolved(params)
        sizes = [batch_size(name, tuple(values)) for name, _, *values in gates]
        if params.ndim == 2:
            sizes.append(len(params))
        batch = {size for size in sizes if size is not None}
        if not batch:
            return _run(circuit.n_qubits, gates)
        if len(batch) > 1:
            raise ValueError(f"batches of different sizes: {sorted(batch)}")
        return np.stack(
            [
                _run(circuit.n_qubits, [_row(gate, i) for gate in gates])
                for i in range(batch.pop())
            ]
        )
