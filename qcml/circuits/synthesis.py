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

"""Turn a unitary matrix into a circuit: quantum Shannon decomposition.

Shende, Bullock and Markov (2006). A matrix on ``n`` qubits is split with the
cosine-sine decomposition into four matrices on ``n - 1`` qubits and three
multiplexed rotations. It needs about ``4**n`` gates, which is the best possible
order for a general matrix.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cossin, schur

from qcml.circuits.decompose import multiplexed
from qcml.circuits.ir import Circuit

_MAX_QUBITS = 10


def _one_qubit(matrix: np.ndarray, q: int) -> list:
    """``exp(i gamma) Rz(phi) Ry(theta) Rz(lam)``."""
    gamma = np.angle(np.linalg.det(matrix)) / 2
    special = matrix * np.exp(-1j * gamma)
    a, b = special[0, 0], special[1, 0]
    theta = 2 * np.arctan2(abs(b), abs(a))
    total = -2 * np.angle(a) if abs(a) > 1e-12 else 0.0
    difference = 2 * np.angle(b) if abs(b) > 1e-12 else 0.0
    phi, lam = (total + difference) / 2, (total - difference) / 2
    gates = [
        (name, (q,), float(angle))
        for name, angle in (("rz", lam), ("ry", theta), ("rz", phi))
        if abs(angle) > 1e-12
    ]
    if abs(gamma) > 1e-12:
        gates.append(("gphase", (), float(gamma)))
    return gates


def _demultiplex(first: np.ndarray, second: np.ndarray, qubits: list) -> list:
    """``first`` if ``qubits[0]`` is 0, else ``second``, on the other qubits."""
    # first second^dagger = W D^2 W^dagger. The matrix is normal, so its Schur
    # form is diagonal and W is unitary even with repeated eigenvalues.
    triangle, w = schur(first @ second.conj().T, output="complex")
    d = np.exp(0.5j * np.angle(np.diag(triangle)))
    right = (d[:, None] * w.conj().T) @ second
    rest = qubits[1:]
    return [
        *_synthesize(right, rest),
        *multiplexed("rz", -2 * np.angle(d), rest, qubits[0]),
        *_synthesize(w, rest),
    ]


def _synthesize(matrix: np.ndarray, qubits: list) -> list:
    if len(qubits) == 1:
        return _one_qubit(matrix, qubits[0])
    half = len(matrix) // 2
    (u1, u2), theta, (v1, v2) = cossin(matrix, p=half, q=half, separate=True)
    return [
        *_demultiplex(v1, v2, qubits),
        *multiplexed("ry", 2 * theta, qubits[1:], qubits[0]),
        *_demultiplex(u1, u2, qubits),
    ]


def synthesize(matrix) -> Circuit:
    """A circuit of ``rz``, ``ry``, ``cx`` and ``gphase`` with this matrix.

    Args:
        matrix: A unitary matrix of size ``2**n`` with ``1 <= n <= 10``; qubit 0
            is the most significant bit.

    Returns:
        A circuit whose matrix is ``matrix``, global phase included.

    Raises:
        ValueError: If the matrix is not unitary or has a wrong size.
    """
    matrix = np.asarray(matrix, dtype=complex)
    n = len(matrix).bit_length() - 1
    if (
        matrix.shape != (2**n, 2**n)
        or not 1 <= n <= _MAX_QUBITS
        or not np.allclose(matrix @ matrix.conj().T, np.eye(2**n), atol=1e-8)
    ):
        raise ValueError(
            f"need a unitary matrix on 1 to {_MAX_QUBITS} qubits, got shape "
            f"{matrix.shape}"
        )
    return Circuit(n, _synthesize(matrix, list(range(n))))
