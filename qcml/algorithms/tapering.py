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
r"""Qubit tapering: remove qubits that a symmetry has already decided.

If a product of ``Z`` operators commutes with every term of a Hamiltonian, its
value (+1 or -1) is fixed for every energy level. A change of basis then leaves
one qubit that only ever sees ``I`` or ``X``; it can be replaced by that value
(Bravyi, Gambetta, Mezzacapo and Temme, arXiv:1701.08213). Molecules usually
lose 2 to 4 qubits, with exactly the same energies.

Only symmetries made of ``Z`` (and ``I``) are searched for, which covers
particle number parities and the point group symmetries of molecules in the
Jordan-Wigner, parity and Bravyi-Kitaev mappings.

Example:
    >>> from qcml.algorithms.chemistry import hydrogen_integrals, molecular_hamiltonian
    >>> from qcml.algorithms.tapering import taper
    >>> h2 = hydrogen_integrals([(0, 0, 0), (0, 0, 1.4)])
    >>> full = molecular_hamiltonian(h2.one_body, h2.two_body, h2.nuclear_repulsion)
    >>> small = taper(full, occupied=[0, 1])
    >>> full.n_qubits, small.hamiltonian.n_qubits
    (4, 1)
    >>> round(float(small.hamiltonian.ground_energy()), 6)
    -1.137276

Version read: arXiv:1701.08213v1. Differs: only symmetries made of Z are searched for.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from qcml.operators import PauliSum

__all__ = ["Tapered", "symmetries", "taper"]


def symmetries(hamiltonian: PauliSum) -> list[str]:
    """Independent words of ``Z`` and ``I`` that commute with every term.

    Each word has one qubit, its *pivot*, where no other word has a ``Z``.
    """
    n = hamiltonian.n_qubits
    # a Z word commutes with a term if they share an even number of X/Y places
    rows = np.array(
        [[letter in "XY" for letter in word] for word, _ in hamiltonian], dtype=bool
    ).reshape(-1, n)
    pivots: list[int] = []
    rank = 0
    for column in range(n):  # reduced row echelon form over bits
        found = np.flatnonzero(rows[rank:, column])
        if not len(found):
            continue
        top = rank + found[0]
        rows[[rank, top]] = rows[[top, rank]]
        for other in np.flatnonzero(rows[:, column]):
            if other != rank:
                rows[other] ^= rows[rank]
        pivots.append(column)
        rank += 1
    words = []
    for free in range(n):
        if free in pivots:
            continue
        z = np.zeros(n, dtype=bool)
        z[free] = True
        for row, pivot in enumerate(pivots):
            z[pivot] = rows[row, free]
        words.append("".join("Z" if bit else "I" for bit in z))
    return words


# letter times letter: (phase, letter)
_PRODUCT = {
    ("I", "I"): (1, "I"), ("I", "X"): (1, "X"), ("I", "Z"): (1, "Z"),
    ("X", "I"): (1, "X"), ("X", "X"): (1, "I"), ("X", "Z"): (-1j, "Y"),
    ("Y", "I"): (1, "Y"), ("Y", "X"): (-1j, "Z"), ("Y", "Z"): (1j, "X"),
    ("Z", "I"): (1, "Z"), ("Z", "X"): (1j, "Y"), ("Z", "Z"): (1, "I"),
}  # fmt: skip


def _times(first: str, second: str) -> tuple[complex, str]:
    phase, letters = 1, []
    for a, b in zip(first, second, strict=True):
        factor, letter = _PRODUCT[a, b]
        phase *= factor
        letters.append(letter)
    return phase, "".join(letters)


@dataclass(frozen=True)
class Tapered:
    """What :func:`taper` returns.

    Attributes:
        hamiltonian: The smaller Hamiltonian.
        symmetries: The ``Z`` words used.
        removed: The qubit each word removed.
        sector: The value (+1 or -1) taken for each word.
    """

    hamiltonian: PauliSum
    symmetries: tuple[str, ...]
    removed: tuple[int, ...]
    sector: tuple[int, ...]

    def operator(self, operator: PauliSum) -> PauliSum:
        """Another observable on the small qubits, such as a particle number.

        Raises:
            ValueError: If it does not commute with the symmetries.
        """
        return _reduce(operator, self.symmetries, self.removed, self.sector)

    def bits(self, bits: str) -> str:
        """A basis state of the full problem as one of the small problem.

        Raises:
            ValueError: If ``bits`` has the wrong length or is not in the
                sector.
        """
        n = len(self.symmetries[0]) if self.symmetries else len(bits)
        if len(bits) != n or set(bits) - set("01"):
            raise ValueError(f"need {n} characters 0 or 1, got {bits!r}")
        if _sector(self.symmetries, bits) != self.sector:
            raise ValueError(f"the state {bits} belongs to another sector")
        return "".join(b for q, b in enumerate(bits) if q not in self.removed)


def _sector(words, bits: str) -> tuple[int, ...]:
    return tuple(
        (-1) ** sum(z == "Z" and b == "1" for z, b in zip(word, bits, strict=True))
        for word in words
    )


def _reduce(operator: PauliSum, words, removed, sector) -> PauliSum:
    n = operator.n_qubits
    terms = list(operator)
    for word, qubit in zip(words, removed, strict=True):
        flip = "I" * qubit + "X" + "I" * (n - qubit - 1)
        rotated = []
        for pauli, coefficient in terms:
            if (
                sum(a in "XY" and z == "Z" for a, z in zip(pauli, word, strict=True))
                % 2
            ):
                raise ValueError(f"the term {pauli} does not commute with {word}")
            # U = (X_q + S) / sqrt(2). U P U is P if P commutes with X_q,
            # and P S X_q if it does not.
            if pauli[qubit] in "YZ":
                first, pauli = _times(pauli, word)
                second, pauli = _times(pauli, flip)
                coefficient = coefficient * first * second
            rotated.append((pauli, coefficient))
        terms = rotated
    keep = [q for q in range(n) if q not in removed]
    out = []
    for pauli, coefficient in terms:
        for qubit, value in zip(removed, sector, strict=True):
            if pauli[qubit] == "X":
                coefficient = coefficient * value
        if abs(np.imag(coefficient)) > 1e-10:
            raise ValueError("the operator is not Hermitian")
        out.append(("".join(pauli[q] for q in keep), float(np.real(coefficient))))
    return PauliSum(out, len(keep))


def taper(
    hamiltonian: PauliSum,
    occupied: Sequence[int] | None = None,
    sector: Sequence[int] | None = None,
) -> Tapered:
    """A smaller Hamiltonian with the same energies in one sector.

    Args:
        hamiltonian: The full Hamiltonian.
        occupied: Qubits that are 1 in a reference state, such as the
            Hartree-Fock state (``[0, 1, ...]`` in Jordan-Wigner). Its sector is
            taken.
        sector: Or the value (+1 or -1) of each word of :func:`symmetries`.
            With neither, every sector is solved exactly and the lowest is
            taken (up to 10 symmetries).

    Returns:
        :class:`Tapered`. Its energies are those of the full Hamiltonian in
        that sector; the lowest level of the whole problem may sit in another
        one, for example with a different number of electrons.

    Raises:
        ValueError: If there is no symmetry, no qubit would be left, or the
            arguments do not fit.
    """
    words = symmetries(hamiltonian)
    n = hamiltonian.n_qubits
    if not words:
        raise ValueError("no Z symmetry: nothing to remove")
    if len(words) >= n:
        raise ValueError("the Hamiltonian is diagonal: no qubit would be left")
    removed = []
    for word in words:
        own = [
            q
            for q in range(n)
            if word[q] == "Z" and sum(other[q] == "Z" for other in words) == 1
        ]
        removed.append(own[-1])
    if occupied is not None and sector is not None:
        raise ValueError("give occupied or sector, not both")
    if occupied is not None:
        if any(not 0 <= q < n for q in occupied):
            raise ValueError(f"occupied qubits must be below {n}")
        sector = _sector(
            words, "".join("1" if q in occupied else "0" for q in range(n))
        )
    elif sector is not None:
        sector = tuple(int(s) for s in sector)
        if len(sector) != len(words) or set(sector) - {1, -1}:
            raise ValueError(f"sector must be {len(words)} values of +1 or -1")
    else:
        if len(words) > 10:
            raise ValueError("too many symmetries to try all: give occupied or sector")
        options = [
            tuple(1 - 2 * ((number >> k) & 1) for k in range(len(words)))
            for number in range(2 ** len(words))
        ]
        sector = min(
            options,
            key=lambda s: _reduce(hamiltonian, words, removed, s).ground_energy(),
        )
    return Tapered(
        _reduce(hamiltonian, words, removed, sector),
        tuple(words),
        tuple(removed),
        sector,
    )
