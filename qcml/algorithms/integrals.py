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
r"""Integrals and Hartree-Fock orbitals of any molecule.

:func:`molecule_integrals` computes what :func:`~qcml.algorithms.chemistry.
molecular_hamiltonian` needs: the integrals over Gaussian basis functions
(McMurchie and Davidson, J. Comput. Phys. 26, 218, 1978), a restricted
Hartree-Fock calculation, and optionally an *active space*, which keeps only
some electrons and orbitals so that the molecule fits on few qubits.

The STO-3G basis (Hehre, Stewart and Pople, 1969) is built in for hydrogen to
neon. Other basis sets and elements come from the optional package
``basis_set_exchange`` (``pip install "qcml[chemistry]"``). This is meant for
small molecules: it is plain Python, not a replacement for a chemistry program.

Lengths are in bohr and energies in hartree.

The scheme of McMurchie and Davidson (1978), STO-3G (1969) and DIIS (1980) are named
from the literature; those papers were not read. The integrals are tested against
reference values, not against equation numbers.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from itertools import product

import numpy as np
from scipy.special import hyp1f1
from sklearn.exceptions import ConvergenceWarning

from qcml.algorithms.chemistry import MolecularIntegrals

__all__ = ["molecule_integrals"]

_SYMBOLS = [
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
]

# STO-3G exponents of the 1s and the 2s/2p shell, hydrogen to neon.
_STO3G = (
    ((3.425250914, 0.6239137298, 0.168855404),),
    ((6.362421394, 1.158922999, 0.3136497915),),
    ((16.11957475, 2.936200663, 0.794650487),
     (0.6362897469, 0.1478600533, 0.0480886784)),
    ((30.16787069, 5.495115306, 1.487192653),
     (1.31483311, 0.3055389383, 0.0993707456)),
    ((48.79111318, 8.887362172, 2.40526704),
     (2.236956142, 0.5198204999, 0.16906176)),
    ((71.61683735, 13.04509632, 3.53051216),
     (2.941249355, 0.6834830964, 0.2222899159)),
    ((99.10616896, 18.05231239, 4.885660238),
     (3.780455879, 0.8784966449, 0.2857143744)),
    ((130.7093214, 23.80886605, 6.443608313),
     (5.033151319, 1.169596125, 0.38038896)),
    ((166.679134, 30.36081233, 8.216820672),
     (6.464803249, 1.502281245, 0.4885884864)),
    ((207.015607, 37.70815124, 10.20529731),
     (8.24631512, 1.916266291, 0.6232292721)),
)  # fmt: skip
_S1 = (0.1543289673, 0.5353281423, 0.4446345422)
_S2 = (-0.09996722919, 0.3995128261, 0.7001154689)
_P2 = (0.155916275, 0.6076837186, 0.3919573931)


def _sto3g(number: int) -> list:
    """``(angular momentum, exponents, coefficients)`` of each shell."""
    shells = _STO3G[number - 1]
    out = [(0, shells[0], _S1)]
    if len(shells) > 1:
        out += [(0, shells[1], _S2), (1, shells[1], _P2)]
    return out


def _basis(number: int, name: str) -> list:
    if name.lower() == "sto-3g" and number <= len(_STO3G):
        return _sto3g(number)
    try:
        import basis_set_exchange
    except ImportError as error:
        raise ImportError(
            f"the basis {name!r} for {_SYMBOLS[number - 1]} needs "
            "pip install 'qcml[chemistry]'"
        ) from error
    try:
        data = basis_set_exchange.get_basis(name, elements=[number])
    except KeyError as error:
        raise ValueError(
            f"no basis {name!r} for {_SYMBOLS[number - 1]}: {error.args[0]}"
        ) from error
    element = data["elements"][str(number)]
    if "ecp_potentials" in element:
        raise ValueError(f"{name} replaces core electrons (ECP): not supported")
    out = []
    for shell in element["electron_shells"]:
        momenta = shell["angular_momentum"]
        exponents = tuple(float(v) for v in shell["exponents"])
        for i, column in enumerate(shell["coefficients"]):
            momentum = momenta[i] if len(momenta) > 1 else momenta[0]
            out.append((momentum, exponents, tuple(float(v) for v in column)))
    return out


def _double_factorial(n: int) -> int:
    return int(np.prod(np.arange(n, 0, -2))) if n > 0 else 1


def _hermite(i_max: int, j_max: int, p, pa, pb, gauss):
    """``E[i][j][t]``: one direction of a product of Gaussians in Hermite form.

    All of ``p``, ``pa``, ``pb`` and ``gauss`` have one value per primitive pair.
    """
    zero = np.zeros_like(p)
    table: dict = {(0, 0): [gauss]}

    def step(lower: list, shift) -> list:
        size = len(lower) + 1
        out = []
        for t in range(size):
            value = zero
            if t > 0:
                value = value + lower[t - 1] / (2 * p)
            if t < len(lower):
                value = value + shift * lower[t]
            if t + 1 < len(lower):
                value = value + (t + 1) * lower[t + 1]
            out.append(value)
        return out

    for i in range(i_max):
        table[i + 1, 0] = step(table[i, 0], pa)
    for i in range(i_max + 1):
        for j in range(j_max):
            table[i, j + 1] = step(table[i, j], pb)
    return table


def _hermite_indices(total: int) -> list:
    return [h for h in product(range(total + 1), repeat=3) if sum(h) <= total]


def _coulomb(total: int, alpha, difference) -> dict:
    """The Hermite Coulomb integrals ``R[t, u, v]`` with ``t + u + v <= total``.

    ``alpha`` has any shape; ``difference`` has that shape plus ``(3,)``.
    """
    argument = alpha * (difference**2).sum(axis=-1)
    boys = [hyp1f1(n + 0.5, n + 1.5, -argument) / (2 * n + 1) for n in range(total + 1)]
    cache: dict = {}

    def r(t: int, u: int, v: int, n: int):
        key = (t, u, v, n)
        if key not in cache:
            if t == u == v == 0:
                cache[key] = (-2 * alpha) ** n * boys[n]
            else:
                axis = 0 if t else (1 if u else 2)
                lower = [t, u, v]
                lower[axis] -= 1
                value = difference[..., axis] * r(*lower, n + 1)
                if lower[axis] > 0:
                    count = lower[axis]
                    lower[axis] -= 1
                    value = value + count * r(*lower, n + 1)
                cache[key] = value
        return cache[key]

    return {h: r(*h, 0) for h in _hermite_indices(total)}


class _Pair:
    """Two shells: the primitive products and their Hermite expansions."""

    def __init__(self, first, second):
        (la, a, ca, centre_a, start_a) = first
        (lb, b, cb, centre_b, start_b) = second
        alpha = np.repeat(a, len(b))
        beta = np.tile(b, len(a))
        self.p = alpha + beta
        self.centre = (alpha[:, None] * centre_a + beta[:, None] * centre_b) / self.p[
            :, None
        ]
        mu = alpha * beta / self.p
        tables = []
        for axis in range(3):
            distance = centre_a[axis] - centre_b[axis]
            tables.append(
                _hermite(
                    la,
                    lb + 2,  # the kinetic energy needs two more
                    self.p,
                    self.centre[:, axis] - centre_a[axis],
                    self.centre[:, axis] - centre_b[axis],
                    np.exp(-mu * distance**2),
                )
            )
        self.indices = _hermite_indices(la + lb)
        self.total = la + lb
        powers_a, powers_b = _cartesian(la), _cartesian(lb)
        shape = (len(powers_a), len(powers_b))
        self.where = (slice(start_a, start_a + shape[0]),
                      slice(start_b, start_b + shape[1]))  # fmt: skip
        self.expansion = np.zeros((shape[0] * shape[1], len(self.p), len(self.indices)))
        self.overlap = np.zeros(shape)
        self.kinetic = np.zeros(shape)
        for (m, i), (n, j) in product(enumerate(powers_a), enumerate(powers_b)):
            weight = np.repeat(ca[m], len(b)) * np.tile(cb[n], len(a))
            for h, (t, u, v) in enumerate(self.indices):
                x, y, z = (tables[d][i[d], j[d]] for d in range(3))
                if t < len(x) and u < len(y) and v < len(z):
                    self.expansion[m * shape[1] + n, :, h] = weight * x[t] * y[u] * z[v]
            volume = (np.pi / self.p) ** 1.5
            line = [tables[d][i[d], j[d]][0] for d in range(3)]
            self.overlap[m, n] = np.sum(weight * line[0] * line[1] * line[2] * volume)
            kinetic = 0.0
            for d in range(3):
                k = j[d]
                term = (
                    beta * (2 * k + 1) * tables[d][i[d], k][0]
                    - 2 * beta**2 * tables[d][i[d], k + 2][0]
                )
                if k >= 2:
                    term = term - 0.5 * k * (k - 1) * tables[d][i[d], k - 2][0]
                others = np.prod([line[e] for e in range(3) if e != d], axis=0)
                kinetic = kinetic + term * others
            self.kinetic[m, n] = np.sum(weight * kinetic * volume)
        self.shape = shape


def _cartesian(momentum: int) -> list:
    """The powers ``(i, j, k)`` of one shell."""
    return [
        (i, j, momentum - i - j)
        for i in range(momentum, -1, -1)
        for j in range(momentum - i, -1, -1)
    ]


def _shells(numbers, positions, basis: str) -> tuple[list, int]:
    """``(momentum, exponents, weights per function, centre, first index)``."""
    out, start = [], 0
    for number, centre in zip(numbers, positions, strict=True):
        for momentum, exponents, coefficients in _basis(number, basis):
            a = np.asarray(exponents)
            weights = []
            for i, j, k in _cartesian(momentum):
                norm = (2 * a / np.pi) ** 0.75 * (4 * a) ** (momentum / 2)
                norm = norm / np.sqrt(
                    np.prod([_double_factorial(2 * n - 1) for n in (i, j, k)])
                )
                c = np.asarray(coefficients) * norm
                # make the contracted function itself have length 1
                p = a[:, None] + a[None, :]
                self_overlap = (
                    (np.pi / p) ** 1.5
                    / (2 * p) ** momentum
                    * np.prod([_double_factorial(2 * n - 1) for n in (i, j, k)])
                )
                weights.append(c / np.sqrt(c @ self_overlap @ c))
            out.append((momentum, a, weights, centre, start))
            start += len(weights)
    return out, start


def _atomic_integrals(numbers, positions, basis: str):
    """Overlap, core Hamiltonian and ``(ij|kl)`` over the basis functions."""
    shells, size = _shells(numbers, positions, basis)
    if size > 60:
        raise ValueError(f"{size} basis functions are too many for this code (max 60)")
    pairs = [
        _Pair(shells[i], shells[j]) for i in range(len(shells)) for j in range(i + 1)
    ]
    overlap = np.zeros((size, size))
    core = np.zeros((size, size))
    eri = np.zeros((size,) * 4)
    for pair in pairs:
        i, j = pair.where
        overlap[i, j] = pair.overlap
        overlap[j, i] = pair.overlap.T
        attraction = np.zeros(pair.shape[0] * pair.shape[1])
        for number, centre in zip(numbers, positions, strict=True):
            r = _coulomb(pair.total, pair.p, pair.centre - centre)
            stacked = np.stack([r[h] for h in pair.indices], axis=1)
            attraction -= number * np.einsum(
                "ckh,kh,k->c", pair.expansion, stacked, 2 * np.pi / pair.p
            )
        block = pair.kinetic + attraction.reshape(pair.shape)
        core[i, j] = block
        core[j, i] = block.T

    for first, bra in enumerate(pairs):
        for ket in pairs[: first + 1]:
            p, q = bra.p[:, None], ket.p[None, :]
            r = _coulomb(
                bra.total + ket.total,
                p * q / (p + q),
                bra.centre[:, None] - ket.centre[None],
            )
            signs = [(-1) ** sum(h) for h in ket.indices]
            table = np.stack(
                [
                    np.stack(
                        [
                            s * r[tuple(a + b for a, b in zip(h, g, strict=True))]
                            for g, s in zip(ket.indices, signs, strict=True)
                        ]
                    )
                    for h in bra.indices
                ]
            )
            table *= 2 * np.pi**2.5 / (p * q * np.sqrt(p + q))
            block = np.einsum(
                "ckh,dmg,hgkm->cd",
                bra.expansion,
                ket.expansion,
                table,
                optimize=True,
            ).reshape(bra.shape + ket.shape)
            (i, j), (k, m) = bra.where, ket.where
            eri[i, j, k, m] = block
            eri[j, i, k, m] = block.transpose(1, 0, 2, 3)
            eri[i, j, m, k] = block.transpose(0, 1, 3, 2)
            eri[j, i, m, k] = block.transpose(1, 0, 3, 2)
            eri[k, m, i, j] = block.transpose(2, 3, 0, 1)
            eri[m, k, i, j] = block.transpose(3, 2, 0, 1)
            eri[k, m, j, i] = block.transpose(2, 3, 1, 0)
            eri[m, k, j, i] = block.transpose(3, 2, 1, 0)
    return overlap, core, eri


def _hartree_fock(overlap, core, eri, occupied: int, max_iterations: int):
    """The lowest Hartree-Fock solution found from two start guesses.

    The iteration can settle on a higher solution (N2 does from the core
    Hamiltonian), so it also starts from the Wolfsberg-Helmholz guess
    ``0.875 S_ij (H_ii + H_jj)`` (J. Chem. Phys. 20, 837, 1952).
    """
    diagonal = np.diag(core)
    mixed = 0.875 * overlap * (diagonal[:, None] + diagonal[None, :])
    np.fill_diagonal(mixed, diagonal)
    runs = [
        _iterate(overlap, core, eri, occupied, max_iterations, guess)
        for guess in (core, mixed)
    ]
    done = [run for run in runs if run[2]] or runs
    coefficients, energy, converged = min(done, key=lambda run: run[1])
    if not converged:
        warnings.warn(
            f"Hartree-Fock did not converge in {max_iterations} iterations",
            ConvergenceWarning,
            stacklevel=3,
        )
    return coefficients, energy


def _iterate(overlap, core, eri, occupied, max_iterations, guess):
    """Restricted Hartree-Fock with DIIS (Pulay, 1980) from one guess."""
    values, vectors = np.linalg.eigh(overlap)
    keep = values > 1e-8
    orthogonal = vectors[:, keep] / np.sqrt(values[keep])

    def orbitals(matrix):
        _, c = np.linalg.eigh(orthogonal.T @ matrix @ orthogonal)
        return orthogonal @ c

    coefficients = orbitals(guess)
    history: list = []
    energy = np.inf
    for _ in range(max_iterations):
        density = 2 * coefficients[:, :occupied] @ coefficients[:, :occupied].T
        coulomb = np.einsum("ijkl,kl->ij", eri, density)
        exchange = np.einsum("ikjl,kl->ij", eri, density)
        matrix = core + coulomb - 0.5 * exchange
        previous, energy = energy, 0.5 * np.sum(density * (core + matrix))
        error = matrix @ density @ overlap - overlap @ density @ matrix
        error = orthogonal.T @ error @ orthogonal
        if abs(energy - previous) < 1e-10 and np.abs(error).max() < 1e-7:
            return coefficients, energy, True
        history = [*history[-7:], (matrix, error)]
        size = len(history)
        system = -np.ones((size + 1, size + 1))
        system[size, size] = 0
        for a, b in product(range(size), repeat=2):
            system[a, b] = np.sum(history[a][1] * history[b][1])
        target = np.zeros(size + 1)
        target[size] = -1
        weights = np.linalg.lstsq(system, target, rcond=None)[0][:size]
        matrix = sum(w * f for w, (f, _) in zip(weights, history, strict=True))
        coefficients = orbitals(matrix)
    return coefficients, energy, False


def molecule_integrals(
    atoms: Sequence[tuple[str, Sequence[float]]],
    charge: int = 0,
    basis: str = "sto-3g",
    active_electrons: int | None = None,
    active_orbitals: int | None = None,
    max_iterations: int = 100,
) -> MolecularIntegrals:
    """Integrals and Hartree-Fock orbitals of a molecule.

    Args:
        atoms: ``(symbol, (x, y, z))`` per atom, positions in bohr
            (1 bohr is 0.529 ångström).
        charge: Total charge. The number of electrons must come out even
            (restricted, closed-shell Hartree-Fock).
        basis: ``"sto-3g"``, or a name known to ``basis_set_exchange``. All shells
            are Cartesian (6 d functions, not 5 spherical ones), also for sets
            such as cc-pVDZ that are defined with spherical functions. With d or
            higher functions there are therefore more orbitals and lower energies
            than the usual published ones; they match PySCF with ``cart=True``.
        active_electrons: Keep only this many electrons; the deeper ones stay
            in their orbitals and are added to the constant.
        active_orbitals: Keep only this many orbitals (above the frozen ones).
        max_iterations: Limit of the Hartree-Fock iteration.

    Returns:
        :class:`~qcml.algorithms.chemistry.MolecularIntegrals`. With an active
        space, ``nuclear_repulsion`` also holds the energy of the frozen
        electrons, ``n_electrons`` counts the active ones, and
        ``hartree_fock_energy`` is still that of the whole molecule. Each active
        orbital takes two qubits.

    Raises:
        ValueError: For unknown elements, atoms on top of each other, an odd
            number of electrons or an active space that does not fit.

    Example:
        >>> from qcml.algorithms.chemistry import molecular_hamiltonian
        >>> from qcml.algorithms.integrals import molecule_integrals
        >>> lih = molecule_integrals(
        ...     [("Li", (0, 0, 0)), ("H", (0, 0, 3.015))],
        ...     active_electrons=2,
        ...     active_orbitals=3,
        ... )
        >>> round(float(lih.hartree_fock_energy), 4)
        -7.862
        >>> h = molecular_hamiltonian(
        ...     lih.one_body, lih.two_body, lih.nuclear_repulsion
        ... )
        >>> h.n_qubits
        6
    """
    symbols = [symbol for symbol, _ in atoms]
    unknown = [s for s in symbols if s not in _SYMBOLS]
    if unknown or not symbols:
        raise ValueError(f"unknown elements {unknown}: use symbols such as 'Li'")
    numbers = [_SYMBOLS.index(s) + 1 for s in symbols]
    positions = np.asarray([p for _, p in atoms], dtype=float)
    if positions.shape != (len(numbers), 3):
        raise ValueError("each atom needs a position (x, y, z)")
    if not np.isfinite(positions).all():
        raise ValueError(f"positions must be finite numbers, got {positions.tolist()}")
    repulsion = 0.0
    for i in range(len(numbers)):
        for j in range(i):
            length = np.linalg.norm(positions[i] - positions[j])
            if length < 0.1:
                raise ValueError("two atoms are on top of each other")
            repulsion += numbers[i] * numbers[j] / length
    electrons = sum(numbers) - charge
    if electrons < 0 or electrons % 2:
        raise ValueError(f"need an even number of electrons, got {electrons}")

    overlap, core, eri = _atomic_integrals(numbers, positions, basis)
    occupied = electrons // 2
    if occupied > len(overlap):
        raise ValueError("more electrons than the basis has places")
    c, energy = _hartree_fock(overlap, core, eri, occupied, max_iterations)
    one = c.T @ core @ c
    two = np.einsum("ijkl,ip,jq,kr,ls->pqrs", eri, c, c, c, c, optimize=True)

    size = len(one)
    inside = electrons if active_electrons is None else active_electrons
    if inside < 0 or inside > electrons or (electrons - inside) % 2:
        raise ValueError(f"cannot keep {inside} of {electrons} electrons")
    frozen = (electrons - inside) // 2
    count = size - frozen if active_orbitals is None else active_orbitals
    if count < 1 or count > size - frozen or inside > 2 * count:
        raise ValueError(f"{count} orbitals do not fit {inside} electrons here")
    active = slice(frozen, frozen + count)
    core_energy = 2 * np.trace(one[:frozen, :frozen])
    core_energy += 2 * np.einsum("iijj->", two[:frozen, :frozen, :frozen, :frozen])
    core_energy -= np.einsum("ijji->", two[:frozen, :frozen, :frozen, :frozen])
    effective = (
        one[active, active]
        + 2 * np.einsum("pqii->pq", two[active, active, :frozen, :frozen])
        - np.einsum("piiq->pq", two[active, :frozen, :frozen, active])
    )
    return MolecularIntegrals(
        effective,
        two[active, active, active, active],
        float(repulsion + core_energy),
        float(energy + repulsion),
        inside,
    )
