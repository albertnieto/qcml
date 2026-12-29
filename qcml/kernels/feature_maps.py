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
r"""The circuits of the built-in quantum kernels, in qcml's own format.

Each function takes one data point and returns the :class:`~qcml.circuits.Circuit`
that prepares :math:`|\phi(x)\rangle` from :math:`|0\rangle`, so any backend can
run it. The formulas are those of the kernels in
:mod:`qcml.kernels.quantum_kernels`, which also have a faster built-in path.

Except for ``amplitude_circuit``, a feature ``x[i]`` can also be an array with one
value per data point. The angles of the circuit are then arrays, and running it
gives one state per data point.
"""

from __future__ import annotations

import numpy as np

from qcml.circuits import Circuit

__all__ = [
    "amplitude_circuit",
    "angle_circuit",
    "covariant_circuit",
    "hamiltonian_circuit",
    "hardware_efficient_circuit",
    "iqp_circuit",
    "pauli_circuit",
    "separable_circuit",
]


def _number(value):
    """One value, or an array with one value per data point."""
    return np.asarray(value, dtype=float) if np.ndim(value) else float(value)


def separable_circuit(x, encoding_layers: int = 1) -> Circuit:
    """``RX(pi/4)`` then ``RY(x_i)`` on qubit ``i``, ``encoding_layers`` times."""
    gates = []
    for _ in range(encoding_layers):
        for q, value in enumerate(x):
            gates += [("rx", (q,), np.pi / 4), ("ry", (q,), _number(value))]
    return Circuit(len(x), gates)


def angle_circuit(x, rotation: str = "Y") -> Circuit:
    """One rotation per feature, about the axis ``rotation``."""
    name = {"X": "rx", "Y": "ry", "Z": "rz"}[rotation]
    return Circuit(len(x), [(name, (q,), _number(value)) for q, value in enumerate(x)])


def amplitude_circuit(amplitudes) -> Circuit:
    """The features as amplitudes; ``amplitudes`` has length ``2**n`` and norm 1."""
    n = len(amplitudes).bit_length() - 1
    return Circuit(n, [("amplitudes", tuple(range(n)), np.asarray(amplitudes))])


def iqp_circuit(x, repeats: int = 1, feature_map: str = "pennylane") -> Circuit:
    """Hadamards and data-dependent phases, see ``iqp_embedding_kernel``."""
    x = [_number(v) for v in x]
    n = len(x)
    havlicek = feature_map == "havlicek"
    gates = []
    for _ in range(repeats):
        gates += [("h", (q,)) for q in range(n)]
        gates += [("rz", (q,), -2 * x[q] if havlicek else x[q]) for q in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                angle = (
                    -2 * (np.pi - x[i]) * (np.pi - x[j]) if havlicek else x[i] * x[j]
                )
                gates.append(("rzz", (i, j), angle))
    return Circuit(n, gates)


def pauli_circuit(x, terms: list, repeats: int = 2) -> Circuit:
    r"""Hadamards, then :math:`e^{-i\,\theta_g P}` for each term.

    Args:
        x: The data point; its length is the number of qubits.
        terms: ``(qubit group, Pauli word)`` pairs; the last letter of the word
            acts on the first qubit of the group, as in Qiskit.
        repeats: How often the layer is applied.
    """
    x = np.asarray(x, dtype=float)
    gates = []
    for _ in range(repeats):
        gates += [("h", (q,)) for q in range(len(x))]
        for group, word in terms:
            group = tuple(int(q) for q in group)
            if len(group) == 1:
                angle = x[group[0]]
            else:
                angle = np.prod(np.pi - x[list(group)], axis=0)
            # pauli_rot is exp(-i angle P / 2), its first letter for group[0]
            gates.append(("pauli_rot", group, 2 * _number(angle), word[::-1]))
    return Circuit(len(x), gates)


def hardware_efficient_circuit(
    x, pairs: list, layers: int = 2, rotations=("Y", "Z"), entangler: str = "CNOT"
) -> Circuit:
    """Layers of rotations by the features and two-qubit gates on ``pairs``."""
    names = [{"X": "rx", "Y": "ry", "Z": "rz"}[axis] for axis in rotations]
    two = {"CNOT": "cx", "CZ": "cz"}[entangler]
    gates = []
    for _ in range(layers):
        for q, value in enumerate(x):
            gates += [(name, (q,), _number(value)) for name in names]
        gates += [(two, tuple(pair)) for pair in pairs]
    return Circuit(len(x), gates)


def covariant_circuit(x, edges: list, fiducial_angle: float = np.pi / 2) -> Circuit:
    """A graph state, then ``RZ`` and ``RX`` on each qubit by two features."""
    n = len(x) // 2
    gates = [("ry", (q,), fiducial_angle) for q in range(n)]
    gates += [("cz", tuple(edge)) for edge in edges]
    for q in range(n):
        gates += [("rz", (q,), _number(x[2 * q + 1])), ("rx", (q,), _number(x[2 * q]))]
    return Circuit(n, gates)


def hamiltonian_circuit(x, angles, step: float, trotter_steps: int) -> Circuit:
    """Fixed random one-qubit states, then Trotter steps of a Heisenberg chain.

    Args:
        x: The data point; the circuit has one qubit more than features.
        angles: ``(phi, theta, omega)`` for the start state of each qubit.
        step: Factor of the feature in the angle of each two-qubit gate.
        trotter_steps: Number of Trotter steps.
    """
    gates = []
    for q, (phi, theta, omega) in enumerate(angles):
        gates += [
            ("rz", (q,), float(phi)),
            ("ry", (q,), float(theta)),
            ("rz", (q,), float(omega)),
        ]
    for _ in range(trotter_steps):
        for j, value in enumerate(x):
            gates += [
                (name, (j, j + 1), step * _number(value))
                for name in ("rxx", "ryy", "rzz")
            ]
    return Circuit(len(x) + 1, gates)
