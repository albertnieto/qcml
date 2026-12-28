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

"""The matrix of every gate, as NumPy arrays.

Used to simulate density matrices. Each backend is tested against the same
definitions.
"""

from __future__ import annotations

import functools

import numpy as np

_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]])
_Z = np.diag([1.0 + 0j, -1])
_PAULI = {"I": np.eye(2, dtype=complex), "X": _X, "Y": _Y, "Z": _Z}
_SWAP = np.eye(4, dtype=complex)[[0, 2, 1, 3]]


def _controlled(matrix: np.ndarray, n_controls: int = 1) -> np.ndarray:
    out = np.eye(len(matrix) * 2**n_controls, dtype=complex)
    out[-len(matrix) :, -len(matrix) :] = matrix
    return out


@functools.lru_cache(maxsize=256)
def _pauli_and_identity(word: str) -> tuple[np.ndarray, np.ndarray]:
    """Cached: building them anew for every gate took most of a simulation."""
    pauli = np.eye(1, dtype=complex)
    for letter in word:
        pauli = np.kron(pauli, _PAULI[letter])
    return pauli, np.eye(len(pauli))


def _rotation(angle: float, word: str) -> np.ndarray:
    pauli, identity = _pauli_and_identity(word)
    half = angle / 2
    return np.cos(half) * identity - 1j * np.sin(half) * pauli


def _u(theta: float, phi: float, lam: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array(
        [
            [c, -np.exp(1j * lam) * s],
            [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c],
        ]
    )


def _phase(angle: float) -> np.ndarray:
    return np.diag([1, np.exp(1j * angle)])


_FIXED = {
    "h": (_X + _Z) / np.sqrt(2),
    "x": _X,
    "y": _Y,
    "z": _Z,
    "s": _phase(np.pi / 2),
    "t": _phase(np.pi / 4),
    "cx": _controlled(_X),
    "cz": _controlled(_Z),
    "swap": _SWAP,
    "ccx": _controlled(_X, 2),
}
_WORDS = {"rx": "X", "ry": "Y", "rz": "Z", "rxx": "XX", "ryy": "YY", "rzz": "ZZ"}


def gate_matrix(name: str, n_qubits: int, values) -> np.ndarray:
    """The matrix of one gate; its first qubit is the most significant bit.

    Args:
        name: Gate name, see :data:`qcml.circuits.GATES`.
        n_qubits: How many qubits it acts on.
        values: Its values, already numbers (no parameters, no batches).
    """
    if name in ("delay", "barrier"):
        return np.eye(2**n_qubits, dtype=complex)
    if name in _FIXED:
        return _FIXED[name]
    if name in _WORDS:
        return _rotation(float(values[0]), _WORDS[name])
    if name == "p":
        return _phase(float(values[0]))
    if name == "u":
        return _u(*(float(v) for v in values))
    if name == "crz":
        return _controlled(_rotation(float(values[0]), "Z"))
    if name == "cp":
        return _controlled(_phase(float(values[0])))
    if name == "cu":
        return _controlled(_u(*(float(v) for v in values)))
    if name == "gphase":
        return np.array([[np.exp(1j * float(values[0]))]])
    if name == "pauli_rot":
        return _rotation(float(values[0]), values[1])
    if name == "unitary":
        return np.asarray(values[0], dtype=complex)
    if name == "controlled":
        n_controls, inner, *rest = values
        matrix = gate_matrix(inner, n_qubits - n_controls, rest)
        return _controlled(matrix, n_controls)
    raise ValueError(f"{name!r} has no matrix")
