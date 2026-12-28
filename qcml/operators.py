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

"""Weighted sums of Pauli words: how qcml writes a Hamiltonian or a cost."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np

from qcml._validation import check_finite

__all__ = ["PauliSum"]

_MATRIX_LIMIT = 14  # a full matrix above this no longer fits in memory
_DIAGONAL_LIMIT = 24


class PauliSum:
    """``sum_k c_k P_k``, where each ``P_k`` is a word such as ``"ZIX"``.

    The leftmost letter belongs to qubit 0. Coefficients are real, so the sum is
    a measurable quantity. Equal words are added up and zeros dropped. It can be
    given to ``Backend.expectation`` as the observable.

    Args:
        terms: Pairs ``(word, coefficient)``.
        n_qubits: Length of the words; needed only if ``terms`` is empty.

    Raises:
        ValueError: For unknown letters, words of different lengths or complex
            coefficients.

    Example:
        >>> from qcml.operators import PauliSum
        >>> energy = PauliSum([("ZZ", 1.0), ("XI", 0.5)])
        >>> round(float(energy.ground_energy()), 6)
        -1.118034
    """

    def __init__(
        self, terms: Iterable[tuple[str, float]], n_qubits: int | None = None
    ) -> None:
        total: dict[str, float] = {}
        for word, coefficient in terms:
            if set(word) - set("IXYZ"):
                raise ValueError(f"Pauli word {word!r} has letters outside I, X, Y, Z")
            n_qubits = len(word) if n_qubits is None else n_qubits
            if len(word) != n_qubits:
                raise ValueError(
                    f"Pauli word {word!r} must have length {n_qubits}, got {len(word)}"
                )
            if np.imag(coefficient) != 0:
                raise ValueError(f"coefficients must be real, got {coefficient!r}")
            check_finite(f"the coefficient of {word!r}", coefficient)
            total[word] = total.get(word, 0.0) + float(np.real(coefficient))
        if not n_qubits:
            raise ValueError("an empty PauliSum needs n_qubits")
        self.n_qubits = n_qubits
        self.terms = tuple((w, c) for w, c in total.items() if c != 0.0)

    def __iter__(self) -> Iterator[tuple[str, float]]:
        return iter(self.terms)

    def __len__(self) -> int:
        return len(self.terms)

    def __repr__(self) -> str:
        return f"PauliSum({list(self.terms)}, n_qubits={self.n_qubits})"

    def __add__(self, other: PauliSum) -> PauliSum:
        if not isinstance(other, PauliSum):
            return NotImplemented
        return PauliSum([*self.terms, *other.terms], self.n_qubits)

    def __mul__(self, factor: float) -> PauliSum:
        if not np.isscalar(factor):
            return NotImplemented
        return PauliSum([(w, c * factor) for w, c in self.terms], self.n_qubits)

    __rmul__ = __mul__

    def __neg__(self) -> PauliSum:
        return self * -1.0

    def __sub__(self, other: PauliSum) -> PauliSum:
        return self + (-other)

    def _check_size(self, limit: int) -> None:
        if self.n_qubits > limit:
            raise ValueError(
                f"{self.n_qubits} qubits are too many for this exact answer "
                f"(limit {limit})"
            )

    def diagonal(self) -> np.ndarray:
        """The values on the basis states, if only ``I`` and ``Z`` appear.

        Raises:
            ValueError: If a word has ``X`` or ``Y``, or there are too many qubits.
        """
        self._check_size(_DIAGONAL_LIMIT)
        if any(set(word) - set("IZ") for word, _ in self.terms):
            raise ValueError("a diagonal cost may use only I and Z")
        index = np.arange(2**self.n_qubits)
        values = np.zeros(2**self.n_qubits)
        for word, coefficient in self.terms:
            sign = np.ones(len(index))
            for qubit, letter in enumerate(word):
                if letter == "Z":
                    sign *= 1 - 2 * ((index >> (self.n_qubits - 1 - qubit)) & 1)
            values += coefficient * sign
        return values

    def matrix(self) -> np.ndarray:
        """The full ``2**n x 2**n`` matrix (small systems only)."""
        self._check_size(_MATRIX_LIMIT)
        single = {
            "I": np.eye(2),
            "X": np.array([[0, 1], [1, 0]]),
            "Y": np.array([[0, -1j], [1j, 0]]),
            "Z": np.diag([1, -1]),
        }
        out = np.zeros((2**self.n_qubits,) * 2, dtype=complex)
        for word, coefficient in self.terms:
            product = np.eye(1)
            for letter in word:
                product = np.kron(product, single[letter])
            out += coefficient * product
        return out

    def eigenvalues(self) -> np.ndarray:
        """All energy levels, lowest first, from the full matrix."""
        return np.linalg.eigvalsh(self.matrix())

    def ground_energy(self) -> float:
        """The lowest energy level."""
        return float(self.eigenvalues()[0])
