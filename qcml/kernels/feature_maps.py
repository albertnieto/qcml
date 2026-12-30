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

import itertools

import numpy as np

from qcml.circuits import Circuit

__all__ = [
    "amplitude_circuit",
    "angle_circuit",
    "covariant_circuit",
    "haar_random_rotation_angles",
    "hamiltonian_circuit",
    "hardware_efficient_circuit",
    "iqp_circuit",
    "pauli_circuit",
    "pqk_observables",
    "qubit_groups",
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


_ENTANGLEMENTS = ("full", "linear", "circular")


def qubit_groups(n_qubits: int, size: int, entanglement: str) -> list[tuple]:
    """The qubit groups one Pauli string acts on, in Qiskit's order."""
    if entanglement not in _ENTANGLEMENTS:
        raise ValueError(
            f"Unknown entanglement {entanglement!r}. Expected one of {_ENTANGLEMENTS}."
        )
    if size > n_qubits:
        raise ValueError(
            f"A Pauli string on {size} qubits needs at least {size} features, "
            f"got {n_qubits}."
        )
    if size == 1 or entanglement == "full":
        return list(itertools.combinations(range(n_qubits), size))
    linear = [tuple(range(i, i + size)) for i in range(n_qubits - size + 1)]
    if entanglement == "linear" or size == n_qubits:
        return linear
    wrapped = [
        tuple((start + i) % n_qubits for i in range(size))
        for start in range(n_qubits - size + 1, n_qubits)
    ]
    return wrapped + linear


def haar_random_rotation_angles(n_qubits: int, seed: int) -> np.ndarray:
    """Angles ``(phi, theta, omega)`` such that ``qml.Rot(...)|0>`` is Haar random.

    ``Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi)``. On ``|0>`` the
    first ``RZ`` only adds a global phase, ``theta`` sets the polar angle and
    ``omega`` the azimuth on the Bloch sphere. A uniformly random point on the
    sphere (the Haar measure for single-qubit states) has a uniform azimuth
    and ``cos(theta)`` uniform in ``[-1, 1]``.
    """
    rng = np.random.default_rng(seed)
    u = rng.uniform(size=(n_qubits, 3))
    return np.stack(
        [2 * np.pi * u[:, 0], np.arccos(1 - 2 * u[:, 1]), 2 * np.pi * u[:, 2]],
        axis=1,
    )


def pqk_observables(n_qubits: int, paulis: str, subsystem: int, groups: str) -> list:
    """The measured Pauli strings, each as ``[(letter, qubit), ...]``."""
    if not 1 <= subsystem <= n_qubits:
        raise ValueError(f"subsystem must be between 1 and {n_qubits} qubits.")
    # every Pauli string on a group, except the identity (it is always 1)
    strings = [
        word
        for word in itertools.product("I" + paulis, repeat=subsystem)
        if set(word) != {"I"}
    ]
    return [
        [(letter, q) for letter, q in zip(word, group, strict=True) if letter != "I"]
        for word in strings
        for group in qubit_groups(n_qubits, subsystem, groups)
    ]
