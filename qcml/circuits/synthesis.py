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
order for a general matrix. The recursion stops at two qubits, where
:mod:`qcml.circuits.two_qubit` uses as few CNOT gates as possible.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cossin, schur

from qcml.circuits.decompose import multiplexed
from qcml.circuits.ir import Circuit
from qcml.circuits.two_qubit import one_qubit, two_qubit_gates

_MAX_QUBITS = 10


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
        return one_qubit(matrix, qubits[0])
    if len(qubits) == 2:
        return two_qubit_gates(matrix, *qubits)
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
