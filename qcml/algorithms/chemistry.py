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

r"""Molecule energies: fermion-to-qubit mappings, Hamiltonians and UCCSD.

Electrons sit in *spin orbitals*. Orbital ``p`` of a molecule gives two of them,
numbered ``2p`` (spin up) and ``2p + 1`` (spin down). A *mapping* says what the
qubits store:

* ``"jordan_wigner"``: qubit ``j`` is 1 if spin orbital ``j`` is occupied,
* ``"parity"``: qubit ``j`` is the parity of orbitals ``0`` to ``j``,
* ``"bravyi_kitaev"``: a mix of the two, with shorter Pauli words for large
  molecules (Seeley, Richard and Love, 2012, arXiv:1208.5986).

Integrals use *chemists' notation*, ``(pq|rs)``, as PySCF returns them.
Energies are in hartree and lengths in bohr. :func:`hydrogen_integrals` covers
hydrogen atoms in the STO-3G basis; :func:`qcml.algorithms.integrals.
molecule_integrals` other molecules. Integrals from a chemistry program can be
passed to :func:`molecular_hamiltonian` too.

Versions read: arXiv:1208.5986v1 (mappings) and arXiv:1701.02691v2 (UCCSD, Eqs. 20-26).
Differs: the mappings are built from one matrix of bits for the qubit states, and the
STO-3G hydrogen integrals are computed here.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.special import erf
from sklearn.exceptions import ConvergenceWarning

from qcml.circuits import Circuit, Parameter
from qcml.operators import PauliSum

__all__ = [
    "MolecularIntegrals",
    "excitations",
    "hartree_fock_circuit",
    "hydrogen_integrals",
    "molecular_hamiltonian",
    "qubit_operator",
    "uccsd_circuit",
]

_MAPPINGS = ("jordan_wigner", "parity", "bravyi_kitaev")


def _encoding(n: int, mapping: str) -> np.ndarray:
    """The matrix ``beta``: qubit bits = ``beta @ occupations`` mod 2."""
    if mapping == "jordan_wigner":
        return np.eye(n, dtype=int)
    if mapping == "parity":
        return np.tril(np.ones((n, n), dtype=int))
    if mapping != "bravyi_kitaev":
        raise ValueError(f"unknown mapping {mapping!r}: choose from {_MAPPINGS}")
    beta = np.ones((1, 1), dtype=int)
    while len(beta) < n:
        half = len(beta)
        beta = np.kron(np.eye(2, dtype=int), beta)
        beta[-1, :half] = 1  # the last qubit of the block stores the whole parity
    return beta[:n, :n]


def _inverse_mod_2(matrix: np.ndarray) -> np.ndarray:
    """Inverse of a lower triangular matrix of bits with ones on the diagonal."""
    n = len(matrix)
    out = np.eye(n, dtype=int)
    for row in range(n):
        for col in range(row):
            if matrix[row, col]:
                out[row] ^= out[col]
    return out


def _mask(bits) -> int:
    return sum(1 << int(j) for j in np.flatnonzero(bits))


def _ladders(n: int, mapping: str) -> list:
    """For every orbital ``(a_j, a_j^dagger)`` as ``{(x, z): coefficient}``.

    A key stands for ``X^x Z^z``, with bit ``j`` of ``x`` and ``z`` for qubit
    ``j``.
    """
    beta = _encoding(n, mapping)
    inverse = _inverse_mod_2(beta)
    out = []
    for j in range(n):
        flip = _mask(beta[:, j])  # qubits that change with orbital j
        before = _mask(inverse[:j].sum(axis=0) % 2)  # parity of orbitals < j
        own = _mask(inverse[j])  # occupation of orbital j
        pair = []
        for sign in (1, -1):  # a_j needs orbital j occupied, a_j^dagger empty
            # X^flip Z^before (1 - sign Z^own) / 2
            pair.append({(flip, before): 0.5, (flip, before ^ own): -0.5 * sign})
        out.append((pair[0], pair[1]))
    return out


def _multiply(first: dict, second: dict) -> dict:
    out: dict = {}
    for (x1, z1), a in first.items():
        for (x2, z2), b in second.items():
            key = (x1 ^ x2, z1 ^ z2)
            sign = -1 if (z1 & x2).bit_count() % 2 else 1
            out[key] = out.get(key, 0) + sign * a * b
    return out


def _words(operator: dict, n: int) -> dict:
    """The same operator as ``{Pauli word: coefficient}``."""
    out = {}
    for (x, z), value in operator.items():
        word = "".join("IXZY"[(x >> j & 1) + 2 * (z >> j & 1)] for j in range(n))
        out[word] = value * (-1j) ** (x & z).bit_count()  # XZ = -iY
    return out


def _product(ladders: list, factors) -> dict:
    result = {(0, 0): 1}
    for orbital, dagger in factors:
        result = _multiply(result, ladders[orbital][int(bool(dagger))])
    return result


def qubit_operator(terms, n_orbitals: int, mapping: str = "jordan_wigner"):
    r"""A sum of products of fermion operators as a :class:`PauliSum`.

    Args:
        terms: Pairs ``(coefficient, factors)``; ``factors`` is a list of
            ``(orbital, dagger)``, applied right to left like the written
            product. ``(2.0, [(0, True), (1, False)])`` is ``2 a_0^+ a_1``.
        n_orbitals: Number of spin orbitals, which is the number of qubits.
        mapping: See the module description.

    Raises:
        ValueError: If the sum is not Hermitian (its energy would not be real).

    Examples:
        >>> from qcml.algorithms.chemistry import qubit_operator
        >>> number = qubit_operator([(1.0, [(1, True), (1, False)])], 2)
        >>> sorted(number)
        [('II', 0.5), ('IZ', -0.5)]
    """
    ladders = _ladders(n_orbitals, mapping)
    total: dict = {}
    for coefficient, factors in terms:
        for orbital, _ in factors:
            if not 0 <= orbital < n_orbitals:
                raise ValueError(f"orbital {orbital} is not in 0..{n_orbitals - 1}")
        for key, value in _product(ladders, factors).items():
            total[key] = total.get(key, 0) + coefficient * value
    words = _words(total, n_orbitals)
    if any(abs(v.imag) > 1e-8 for v in words.values()):
        raise ValueError("the sum of fermion operators is not Hermitian")
    return PauliSum(
        [(w, v.real) for w, v in words.items() if abs(v) > 1e-12], n_orbitals
    )


def molecular_hamiltonian(
    one_body, two_body, constant: float = 0.0, mapping: str = "jordan_wigner"
) -> PauliSum:
    r"""The energy operator of a molecule on qubits.

    ``H = sum h_pq a+_ps a_qs + 1/2 sum (pq|rs) a+_ps a+_rt a_st a_qs + const``
    with spins ``s, t``.

    Args:
        one_body: ``h_pq``, shape ``(n, n)``, over molecular orbitals.
        two_body: ``(pq|rs)``, shape ``(n, n, n, n)``, chemists' notation.
        constant: Added to every energy, usually the repulsion of the nuclei.
        mapping: See the module description.

    Returns:
        A sum on ``2 n`` qubits (spin orbital ``2p + s`` for spin ``s``).
    """
    h = np.asarray(one_body, dtype=float)
    g = np.asarray(two_body, dtype=float)
    n = len(h)
    if h.shape != (n, n) or g.shape != (n, n, n, n):
        raise ValueError(
            f"need shapes (n, n) and (n, n, n, n), got {h.shape} {g.shape}"
        )
    terms = [(constant, [])]
    for p, q in np.argwhere(np.abs(h) > 1e-12):
        for s in (0, 1):
            terms.append((h[p, q], [(2 * p + s, True), (2 * q + s, False)]))
    for p, q, r, t in np.argwhere(np.abs(g) > 1e-12):
        for s in (0, 1):
            for u in (0, 1):
                first, second = 2 * p + s, 2 * r + u
                third, last = 2 * t + u, 2 * q + s
                if first == second or third == last:
                    continue  # no orbital holds two electrons
                terms.append(
                    (
                        0.5 * g[p, q, r, t],
                        [(first, True), (second, True), (third, False), (last, False)],
                    )
                )
    return qubit_operator(terms, 2 * n, mapping)


# Hydrogen in STO-3G (Hehre, Stewart and Pople, 1969): three Gaussians per atom,
# for the Slater exponent 1.24.
_EXPONENTS = np.array([3.425250914, 0.6239137298, 0.1688554040])
_CONTRACTION = np.array([0.1543289673, 0.5353281423, 0.4446345422])


def _boys(t):
    """``F_0(t) = integral_0^1 exp(-t x^2) dx``."""
    t = np.asarray(t, dtype=float)
    safe = np.maximum(t, 1e-12)
    return np.where(t < 1e-12, 1 - t / 3, 0.5 * np.sqrt(np.pi / safe) * erf(safe**0.5))


@dataclass
class MolecularIntegrals:
    """What :func:`hydrogen_integrals` returns.

    Attributes:
        one_body: ``h_pq`` over the Hartree-Fock orbitals, lowest first.
        two_body: ``(pq|rs)`` over the same orbitals.
        nuclear_repulsion: Energy of the nuclei pushing each other away.
        hartree_fock_energy: Total Hartree-Fock energy, nuclei included.
        n_electrons: Number of electrons.
    """

    one_body: np.ndarray
    two_body: np.ndarray
    nuclear_repulsion: float
    hartree_fock_energy: float
    n_electrons: int


def _atomic_integrals(centres: np.ndarray):
    """Overlap, core Hamiltonian and ``(ij|kl)`` over one s function per atom."""
    n = len(centres)
    a = _EXPONENTS
    weights = _CONTRACTION * (2 * a / np.pi) ** 0.75
    # All pairs of Gaussians: total exponent p, centre and prefactor.
    owners = np.repeat(np.arange(n), 3)
    exponents, factors = np.tile(a, n), np.tile(weights, n)
    points = centres[owners]
    p = exponents[:, None] + exponents[None, :]
    mu = exponents[:, None] * exponents[None, :] / p
    distance = ((points[:, None] - points[None, :]) ** 2).sum(axis=2)
    pre = factors[:, None] * factors[None, :] * np.exp(-mu * distance)
    centre = (
        exponents[:, None, None] * points[:, None]
        + exponents[None, :, None] * points[None, :]
    ) / p[..., None]

    overlap = pre * (np.pi / p) ** 1.5
    kinetic = overlap * mu * (3 - 2 * mu * distance)
    nuclear = sum(
        -2 * np.pi / p * pre * _boys(p * ((centre - c) ** 2).sum(axis=2))
        for c in centres
    )
    q = p[None, None]
    s = p[:, :, None, None]
    between = ((centre[:, :, None, None] - centre[None, None]) ** 2).sum(axis=4)
    repulsion = (
        2
        * np.pi**2.5
        / (s * q * np.sqrt(s + q))
        * pre[:, :, None, None]
        * pre[None, None]
        * _boys(s * q / (s + q) * between)
    )

    def contract(tensor):
        shape = [size for _ in range(tensor.ndim) for size in (n, 3)]
        return tensor.reshape(shape).sum(axis=tuple(range(1, 2 * tensor.ndim, 2)))

    return contract(overlap), contract(kinetic + nuclear), contract(repulsion)


def hydrogen_integrals(positions, charge: int = 0, max_iterations: int = 100):
    """Integrals and Hartree-Fock orbitals of hydrogen atoms (STO-3G).

    Args:
        positions: One ``(x, y, z)`` per atom, in bohr; at most 8 atoms.
        charge: Total charge; the number of electrons must come out even.
        max_iterations: Limit of the Hartree-Fock iteration.

    Returns:
        :class:`MolecularIntegrals`.

    Raises:
        ValueError: For wrong shapes, atoms on top of each other or an odd
            number of electrons.

    Examples:
        >>> from qcml.algorithms.chemistry import hydrogen_integrals
        >>> h2 = hydrogen_integrals([(0, 0, 0), (0, 0, 1.4)])
        >>> round(float(h2.hartree_fock_energy), 4)
        -1.1167
    """
    centres = np.asarray(positions, dtype=float)
    if centres.ndim != 2 or centres.shape[1] != 3 or not 1 <= len(centres) <= 8:
        raise ValueError("positions must be 1 to 8 points (x, y, z)")
    n_electrons = len(centres) - charge
    if n_electrons % 2 or not 0 <= n_electrons <= 2 * len(centres):
        raise ValueError(f"need an even number of electrons, got {n_electrons}")
    repulsion = 0.0
    for first, second in combinations(centres, 2):
        length = np.linalg.norm(first - second)
        if length < 0.1:
            raise ValueError("two atoms are on top of each other")
        repulsion += 1 / length

    overlap, core, eri = _atomic_integrals(centres)
    values, vectors = np.linalg.eigh(overlap)
    orthogonal = vectors / np.sqrt(values) @ vectors.T
    occupied = n_electrons // 2

    def fock(density):
        coulomb = np.einsum("ijkl,kl->ij", eri, density)
        exchange = np.einsum("ikjl,kl->ij", eri, density)
        return core + coulomb - 0.5 * exchange

    def orbitals(matrix):
        _, c = np.linalg.eigh(orthogonal.T @ matrix @ orthogonal)
        return orthogonal @ c

    coefficients = orbitals(core)
    energy = np.inf
    for _ in range(max_iterations):
        density = 2 * coefficients[:, :occupied] @ coefficients[:, :occupied].T
        matrix = fock(density)
        previous, energy = energy, 0.5 * np.sum(density * (core + matrix))
        error = matrix @ density @ overlap - overlap @ density @ matrix
        if abs(energy - previous) < 1e-10 and np.abs(error).max() < 1e-8:
            break
        coefficients = orbitals(matrix)
    else:
        warnings.warn(
            f"Hartree-Fock did not converge in {max_iterations} iterations",
            ConvergenceWarning,
            stacklevel=2,
        )
    one = coefficients.T @ core @ coefficients
    two = np.einsum("ijkl,ip,jq,kr,ls->pqrs", eri, *[coefficients] * 4, optimize=True)
    return MolecularIntegrals(one, two, repulsion, energy + repulsion, n_electrons)


def hartree_fock_circuit(
    n_electrons: int, n_orbitals: int, mapping: str = "jordan_wigner"
) -> Circuit:
    """X gates that fill the first ``n_electrons`` spin orbitals."""
    if not 0 <= n_electrons <= n_orbitals:
        raise ValueError(f"cannot put {n_electrons} electrons in {n_orbitals} places")
    bits = _encoding(n_orbitals, mapping)[:, :n_electrons].sum(axis=1) % 2
    return Circuit(n_orbitals, [("x", (int(q),)) for q in np.flatnonzero(bits)])


def excitations(n_electrons: int, n_orbitals: int) -> list:
    """Single and double jumps from filled to empty spin orbitals.

    Only jumps that keep the total spin along z are listed.

    Returns:
        Pairs ``(from_orbitals, to_orbitals)``, singles first.
    """
    out = []
    for size in (1, 2):
        for old in combinations(range(n_electrons), size):
            for new in combinations(range(n_electrons, n_orbitals), size):
                if sum(j % 2 for j in old) == sum(j % 2 for j in new):
                    out.append((old, new))
    return out


def uccsd_circuit(
    n_electrons: int, n_orbitals: int, mapping: str = "jordan_wigner"
) -> Circuit:
    r"""The UCCSD ansatz, one parameter per excitation, one Trotter step.

    ``prod_k exp(t_k (tau_k - tau_k^+)) |Hartree-Fock>``, where ``tau_k`` moves
    one or two electrons (Romero et al., 2018, arXiv:1701.02691, Eqs. 20-26).
    All parameters zero give the Hartree-Fock state.

    Args:
        n_electrons: Number of electrons.
        n_orbitals: Number of spin orbitals (qubits).
        mapping: See the module description.

    Returns:
        A circuit with ``len(excitations(n_electrons, n_orbitals))``
        parameters, in that order.
    """
    start = hartree_fock_circuit(n_electrons, n_orbitals, mapping)
    ladders = _ladders(n_orbitals, mapping)
    gates = list(start.gates)
    for index, (old, new) in enumerate(excitations(n_electrons, n_orbitals)):
        up = [(j, True) for j in new] + [(j, False) for j in old]
        down = [(j, True) for j in old[::-1]] + [(j, False) for j in new[::-1]]
        total = _product(ladders, up)
        for key, value in _product(ladders, down).items():
            total[key] = total.get(key, 0) - value
        # tau - tau^+ = i sum c P, and pauli_rot(angle) = exp(-i angle P / 2).
        for word, value in sorted(_words(total, n_orbitals).items()):
            if abs(value) < 1e-12:
                continue
            qubits = tuple(q for q, letter in enumerate(word) if letter != "I")
            angle = Parameter(index, scale=float(-2 * value.imag))
            gates.append(("pauli_rot", qubits, angle, word.replace("I", "")))
    return Circuit(n_orbitals, gates)
