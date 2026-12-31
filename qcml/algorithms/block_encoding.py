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

"""Block encoding: a circuit that has a matrix in one corner.

A circuit is always unitary; most matrices are not. A block encoding uses extra
qubits so that the top-left corner of the circuit's matrix is ``A / alpha``:
when the extra qubits start as 0 and are measured as 0, the system has been
multiplied by ``A / alpha``.

Sources: the linear combination of unitaries of Childs and Wiebe, arXiv:1202.5822v1.
The one-qubit dilation of a matrix and the reflection that prepares the amplitudes are
standard linear algebra; no paper was read for them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qcml.algorithms._controlled import controlled
from qcml.circuits import Circuit
from qcml.operators import PauliSum


@dataclass
class BlockEncoding:
    """A matrix inside a circuit, see :func:`block_encode`.

    Attributes:
        circuit: Qubits ``0 .. n_ancillas - 1`` are the extra ones, the rest
            hold the system.
        alpha: The corner of the circuit's matrix is ``A / alpha``.
        n_ancillas: Number of extra qubits.
        n_system: Number of qubits ``A`` acts on.
        self_inverse: Whether running the circuit twice does nothing.
    """

    circuit: Circuit
    alpha: float
    n_ancillas: int
    n_system: int
    self_inverse: bool


def preparation_matrix(amplitudes) -> np.ndarray:
    """A real unitary that maps ``|0>`` to ``amplitudes``, and is its own inverse.

    A reflection (Householder). ``amplitudes`` is a real vector of length 1.
    """
    target = np.asarray(amplitudes, dtype=float)
    mirror = -target
    # 1 - target[0] loses digits when target[0] is close to 1.
    others = target[1:] @ target[1:]
    mirror[0] = others / (1 + target[0]) if target[0] > 0 else 1 - target[0]
    length = mirror @ mirror
    identity = np.eye(len(target))
    if length < 1e-30:
        return identity
    return identity - 2 * np.outer(mirror, mirror) / length


def _check_alpha(alpha: float | None, smallest: float) -> float:
    if smallest == 0:
        raise ValueError("the operator is zero")
    if alpha is None:
        return smallest
    if alpha < smallest * (1 - 1e-12):
        raise ValueError(f"alpha must be at least {smallest}, got {alpha}")
    return float(alpha)


def _pauli_sum(operator: PauliSum, alpha: float | None) -> BlockEncoding:
    """``PREPARE, SELECT, PREPARE`` (Childs and Wiebe, 2012)."""
    terms = list(operator.terms)
    smallest = float(sum(abs(c) for _, c in terms))
    alpha = _check_alpha(alpha, smallest)
    if alpha > smallest * (1 + 1e-12):  # two terms that cancel fill the rest
        identity = "I" * operator.n_qubits
        rest = (alpha - smallest) / 2
        terms += [(identity, rest), (identity, -rest)]
    m = max((len(terms) - 1).bit_length(), 1)
    amplitudes = np.zeros(2**m)
    amplitudes[: len(terms)] = np.sqrt([abs(c) / alpha for _, c in terms])
    amplitudes /= np.linalg.norm(amplitudes)
    prepare = ("unitary", tuple(range(m)), preparation_matrix(amplitudes))

    select: list[tuple] = []
    for index, (word, coefficient) in enumerate(terms):
        chosen = [(letter.lower(), (m + q,)) for q, letter in enumerate(word)]
        chosen = [gate for gate in chosen if gate[0] != "i"]
        if coefficient < 0:
            chosen.append(("gphase", (), np.pi))
        if not chosen:
            continue
        zeros = [("x", (q,)) for q in range(m) if not index >> (m - 1 - q) & 1]
        select += [*zeros, *controlled(chosen, range(m)), *zeros]

    n = operator.n_qubits
    circuit = Circuit(m + n, [prepare, *select, prepare])
    return BlockEncoding(circuit, alpha, m, n, True)


def _dilation(matrix: np.ndarray, alpha: float | None) -> BlockEncoding:
    """``[[B, sqrt(I - B B+)], [sqrt(I - B+ B), -B+]]`` with ``B = A / alpha``."""
    matrix = np.asarray(matrix, dtype=complex)
    dim = len(matrix)
    if matrix.shape != (dim, dim) or dim < 2 or dim & (dim - 1):
        raise ValueError(
            f"the matrix must be square with size 2, 4, 8, ..., got {matrix.shape}"
        )
    alpha = _check_alpha(alpha, float(np.linalg.norm(matrix, 2)))
    small = matrix / alpha
    left, values, right = np.linalg.svd(small)
    rest = np.sqrt(np.clip(1 - values**2, 0, None))
    unitary = np.block(
        [
            [small, (left * rest) @ left.conj().T],
            [(right.conj().T * rest) @ right, -small.conj().T],
        ]
    )
    n = dim.bit_length() - 1
    circuit = Circuit(n + 1, [("unitary", tuple(range(n + 1)), unitary)])
    hermitian = bool(np.allclose(small, small.conj().T, atol=1e-12))
    return BlockEncoding(circuit, alpha, 1, n, hermitian)


def block_encode(operator, alpha: float | None = None) -> BlockEncoding:
    """Put a matrix inside a circuit.

    A :class:`~qcml.operators.PauliSum` ``sum_k c_k P_k`` becomes a linear
    combination of unitaries with ``alpha = sum_k |c_k|`` and about
    ``log2(number of terms)`` extra qubits. A matrix gets one extra qubit and
    ``alpha`` equal to its largest singular value.

    Args:
        operator: A ``PauliSum``, or a square matrix of size 2, 4, 8, ...
        alpha: A larger scale than the default, if wanted.

    Raises:
        ValueError: For a zero operator, a wrong shape or a too small ``alpha``.

    Example:
        >>> from qcml.algorithms import block_encode
        >>> from qcml.operators import PauliSum
        >>> encoding = block_encode(PauliSum([("Z", 0.5), ("X", 0.25)]))
        >>> encoding.alpha, encoding.n_ancillas
        (0.75, 1)
    """
    if isinstance(operator, PauliSum):
        return _pauli_sum(operator, alpha)
    return _dilation(operator, alpha)
