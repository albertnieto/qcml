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


r"""Sample-based quantum diagonalization (SQD).

A quantum computer prepares a rough guess of a molecule's lowest state and
measures it many times. Each result says which orbitals (places for electrons)
are filled. An ordinary computer then solves the energy problem exactly, but only
among the fillings that were seen. Noise breaks some results: they have too many
or too few electrons. SQD repairs those instead of throwing them away.

Robledo-Moreno et al. (2024), "Chemistry Beyond the Scale of Exact
Diagonalization on a Quantum-Centric Supercomputer", arXiv:2405.05068. It builds
on QSCI (:func:`~qcml.algorithms.qsci`; Kanno et al., 2023, arXiv:2302.11320).

Each round does the following. ``N_s`` is the number of electrons of spin ``s``.

1. **Repair** (round 2 on). A result with ``N`` electrons of spin ``s`` gets
   ``|N - N_s|`` of its filled (too many) or empty (too few) orbitals changed,
   picked without replacement with weight ``w(|x_ps - n_ps|)`` (Eq. 18). ``x`` is
   the bit and ``n_ps`` the average filling from the round before.
2. **Batches.** Draw results, more frequent ones more often, and keep the
   distinct patterns of each spin. If both spins have the same number of
   electrons, the two sets are joined (Eq. 11).
3. **Solve** ``H`` among all pairs of patterns (Eqs. 3 and 13).
4. **Average** the filling of every orbital over the batches (Eq. 4).

The matrix elements follow the Slater-Condon rules, so nothing of size ``4^n`` is
stored: the cost depends on the number of patterns, not on the number of qubits.

Version read: arXiv:2405.05068v3. Differs: the optimisation of the orbitals that the
paper describes is not done.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, eigsh

from qcml._validation import check_count, check_finite, check_number

__all__ = ["SQDResult", "recover_configurations", "sqd"]

_DELTA = 0.01  # Eq. 18
_DENSE = 200  # below this size, all eigenvalues are computed


@dataclass
class SQDResult:
    """What :func:`sqd` found.

    Attributes:
        energy: Lowest energy found, never below the true one.
        coefficients: Amplitude of each pair, shape ``(n_up_patterns,
            n_down_patterns)``.
        up: Filled orbitals of each spin-up pattern, shape
            ``(n_up_patterns, n_orbitals)``.
        down: The same for spin down.
        occupancies: Average filling of each orbital at the end, averaged over
            the batches; row 0 is spin up, row 1 spin down.
        spin_squared: Average of the total spin squared, ``s (s + 1)``: 0 for a
            singlet, 2 for a triplet.
        variance: ``<H^2> - <H>^2``, if asked for; 0 for an exact state.
        history: Lowest energy of the batches in each round.
    """

    energy: float
    coefficients: np.ndarray
    up: np.ndarray
    down: np.ndarray
    occupancies: np.ndarray
    spin_squared: float
    variance: float | None = None
    history: list[float] = field(default_factory=list)


def _flip_weight(distance: np.ndarray, filling: float) -> np.ndarray:
    """``w(y)`` of Eq. 18: small up to ``y = filling``, then rising to 1."""
    if filling <= 0:
        return _DELTA + (1 - _DELTA) * distance
    if filling >= 1:
        return _DELTA * distance
    return np.where(
        distance <= filling,
        _DELTA * distance / filling,
        _DELTA + (1 - _DELTA) * (distance - filling) / (1 - filling),
    )


def _recover_spin(bits, occupancy, n_electrons: int, rng) -> np.ndarray:
    """Give every row ``n_electrons`` ones (one spin)."""
    counts = bits.sum(axis=1)
    distance = np.clip(np.abs(bits - occupancy), 0, 1)
    weight = _flip_weight(distance, n_electrons / bits.shape[1])
    # Adding Gumbel noise to log-weights and taking the largest is the same as
    # drawing one by one without replacement.
    keys = np.log(np.maximum(weight, 1e-300)) + rng.gumbel(size=bits.shape)
    candidate = np.where((counts > n_electrons)[:, None], bits == 1, bits == 0)
    keys = np.where(candidate, keys, -np.inf)
    rank = np.argsort(np.argsort(-keys, axis=1, kind="stable"), axis=1)
    return np.where(rank < np.abs(counts - n_electrons)[:, None], 1 - bits, bits)


def _as_bits(samples) -> np.ndarray:
    bits = np.asarray(samples)
    if bits.ndim != 2 or bits.shape[1] % 2 or not np.isin(bits, (0, 1)).all():
        raise ValueError(
            "samples must be bits of shape (shots, 2 * n_orbitals), as "
            "backend.sample returns them"
        )
    return bits.astype(np.int64)


def _check_electrons(n_up: int, n_down: int, n_orbitals: int) -> None:
    check_count("n_up", n_up, 0)
    check_count("n_down", n_down, 0)
    if not (0 <= n_up <= n_orbitals and 0 <= n_down <= n_orbitals):
        raise ValueError(
            f"cannot put {n_up} and {n_down} electrons in {n_orbitals} orbitals"
        )


def _check_occupancies(occupancies, n_orbitals: int) -> np.ndarray:
    out = np.asarray(occupancies, dtype=float)
    if out.shape != (2, n_orbitals):
        raise ValueError(f"occupancies must have shape (2, {n_orbitals})")
    check_finite("occupancies", out)
    return out


def _check_integrals(h: np.ndarray, g: np.ndarray, constant) -> None:
    """Finite, and with the symmetries of integrals over real orbitals."""
    for name, values in (("one_body", h), ("two_body", g), ("constant", constant)):
        check_finite(name, values)

    def same(a, b):
        return np.allclose(a, b, rtol=0, atol=1e-8 * max(1.0, np.abs(a).max()))

    if not same(h, h.T):
        raise ValueError("one_body must be symmetric, h_pq = h_qp")
    swaps = ((1, 0, 2, 3), (0, 1, 3, 2), (2, 3, 0, 1))
    if not all(same(g, g.transpose(order)) for order in swaps):
        raise ValueError(
            "two_body must be (pq|rs) over real orbitals, unchanged by swapping "
            "p with q, r with s, or pq with rs"
        )


def recover_configurations(
    samples, occupancies, n_up: int, n_down: int, seed: int = 0
) -> np.ndarray:
    r"""Repair measured results that have the wrong number of electrons.

    Results with the right numbers are returned as they are. In the others, bits
    that disagree with the average filling are changed most often, with weight

    .. math::
        w(y) = \begin{cases} \delta\, y / h & y \le h \\
        \delta + (1 - \delta) \frac{y - h}{1 - h} & y > h \end{cases}

    where ``y = |x - n|``, ``h`` is the number of electrons per orbital (of that
    spin) and ``delta = 0.01`` (arXiv:2405.05068, Eq. 18). IBM's own package
    (qiskit-addon-sqd 0.15) uses ``1 - h`` instead of ``h`` for filled bits; this
    function follows the paper. Both are the same when half the orbitals are full.

    Args:
        samples: Bits of shape ``(shots, 2 * n_orbitals)``. Qubit ``2p`` is
            orbital ``p`` with spin up, qubit ``2p + 1`` with spin down.
        occupancies: Average filling, shape ``(2, n_orbitals)``: up, then down.
        n_up: Electrons with spin up.
        n_down: Electrons with spin down.
        seed: Seed of the random choices.

    Returns:
        Bits of the same shape, every row with the right numbers.

    Example:
        >>> filling = [[1.0, 0.9, 0.0], [1.0, 0.9, 0.0]]
        >>> recover_configurations([[1, 1, 0, 1, 0, 0]], filling, 2, 2)
        array([[1, 1, 1, 1, 0, 0]])
    """
    bits = _as_bits(samples)
    n = bits.shape[1] // 2
    _check_electrons(n_up, n_down, n)
    occupancies = _check_occupancies(occupancies, n)
    rng = np.random.default_rng(seed)
    out = np.empty_like(bits)
    out[:, ::2] = _recover_spin(bits[:, ::2], occupancies[0], n_up, rng)
    out[:, 1::2] = _recover_spin(bits[:, 1::2], occupancies[1], n_down, rng)
    return out


# --- the projected Hamiltonian -------------------------------------------------


def _moves(rows: np.ndarray, columns: np.ndarray, jumps: int):
    """Pairs of patterns that differ by ``jumps`` electrons.

    Returns the row, the column, the orbitals filled and emptied going from the
    column to the row (shape ``(pairs, jumps)``, lowest first) and the sign of
    ``prod_k a+_{p_k} a_{q_k}``.
    """
    n = rows.shape[1]
    electrons = int(columns[0].sum())
    i, j = np.nonzero(rows @ columns.T == electrons - jumps)
    source = columns[j].copy()
    filled = np.nonzero((rows[i] == 1) & (source == 0))[1].reshape(len(i), jumps)
    emptied = np.nonzero((rows[i] == 0) & (source == 1))[1].reshape(len(i), jumps)
    sign = np.ones(len(i))
    line, orbital = np.arange(len(i)), np.arange(n)
    for k in range(jumps):
        p, q = filled[:, k], emptied[:, k]
        low, high = np.minimum(p, q)[:, None], np.maximum(p, q)[:, None]
        between = (source * ((orbital > low) & (orbital < high))).sum(axis=1)
        sign *= 1 - 2 * (between % 2)
        source[line, q], source[line, p] = 0, 1
    return i, j, filled, emptied, sign


def _same_spin(h, g, rows, columns) -> csr_matrix:
    """Energy of the electrons of one spin, by the Slater-Condon rules."""
    shape = (len(rows), len(columns))
    coulomb = np.einsum("pqrr->pqr", g)
    exchange = np.einsum("prrq->pqr", g)
    parts = []
    i, j, _, _, _ = _moves(rows, columns, 0)
    x = columns[j].astype(float)
    pair = np.einsum("ppr->pr", coulomb - exchange)
    parts.append((x @ np.diag(h) + 0.5 * ((x @ pair) * x).sum(axis=1), i, j))
    if columns[0].sum() >= 1:
        i, j, p, q, sign = _moves(rows, columns, 1)
        p, q = p[:, 0], q[:, 0]
        common = (rows[i] * columns[j]).astype(float)
        mean_field = ((coulomb - exchange)[p, q] * common).sum(axis=1)
        parts.append((sign * (h[p, q] + mean_field), i, j))
    if columns[0].sum() >= 2:
        i, j, p, q, sign = _moves(rows, columns, 2)
        (p1, p2), (q1, q2) = p.T, q.T
        parts.append((sign * (g[p1, q1, p2, q2] - g[p1, q2, p2, q1]), i, j))
    values, i, j = (np.concatenate(x) for x in zip(*parts, strict=True))
    return csr_matrix((values, (i, j)), shape=shape)


def _one_electron(rows, columns):
    """``<row| a+_p a_q |column>`` as entries ``(value, p * n + q, row, column)``."""
    n = rows.shape[1]
    i, j, _, _, _ = _moves(rows, columns, 0)
    line, p = np.nonzero(columns[j])
    parts = [(np.ones(len(p)), p * n + p, i[line], j[line])]
    if columns[0].sum() >= 1:
        i, j, p, q, sign = _moves(rows, columns, 1)
        parts.append((sign, p[:, 0] * n + q[:, 0], i, j))
    return tuple(np.concatenate(x) for x in zip(*parts, strict=True))


class _Projected:
    """``H`` from pairs ``columns`` to pairs ``rows`` of up and down patterns."""

    def __init__(self, h, g, up, down, up_rows=None, down_rows=None):
        self.n = n = len(h)
        up_rows = up if up_rows is None else up_rows
        down_rows = down if down_rows is None else down_rows
        self.g = g.reshape(n * n, n * n)
        self.shape_in = (len(up), len(down))
        self.shape_out = (len(up_rows), len(down_rows))
        self.up = _same_spin(h, g, up_rows, up)
        self.down = _same_spin(h, g, down_rows, down)
        self.up_same = csr_matrix((up_rows @ up.T == up[0].sum()).astype(float))
        self.down_same = csr_matrix((down_rows @ down.T == down[0].sum()).astype(float))
        value, pq, i, j = _one_electron(up_rows, up)
        self.up_moves = csr_matrix(
            (value, (pq * len(up_rows) + i, j)), shape=(n * n * len(up_rows), len(up))
        )
        value, pq, i, j = _one_electron(down_rows, down)
        self.down_moves = csr_matrix(
            (value, (i, pq * len(down) + j)),
            shape=(len(down_rows), n * n * len(down)),
        )

    def _mixed(self, c, coupling=None):
        """``sum_{pq,rs} coupling[pq, rs] E^up_pq c (E^down_rs)^T``.

        Without ``coupling``: the exchange pattern ``rs = qp``, used for the spin.
        """
        n2, rows, columns = self.n**2, self.shape_out[0], self.shape_in[1]
        moved = (self.up_moves @ c).reshape(n2, rows * columns)
        if coupling is None:
            swap = np.arange(n2).reshape(self.n, self.n).T.ravel()
            moved = moved[swap]
        else:
            moved = coupling.T @ moved
        moved = moved.reshape(n2, rows, columns).transpose(0, 2, 1)
        return (self.down_moves @ moved.reshape(n2 * columns, rows)).T

    def energy(self, c: np.ndarray) -> np.ndarray:
        """``H c`` for amplitudes ``c`` of shape ``(up, down)``."""
        same = (self.down_same @ (self.up @ c).T).T
        same = same + (self.down @ (self.up_same @ c).T).T
        return same + self._mixed(c, self.g)

    def spin(self, c: np.ndarray, n_up: int, n_down: int) -> np.ndarray:
        """``S^2 c``, with ``S^2 = S_- S_+ + S_z (S_z + 1)``."""
        z = (n_up - n_down) / 2
        return (z * (z + 1) + n_down) * c - self._mixed(c)


def _ground(apply, shape) -> np.ndarray:
    """Eigenvector of the lowest eigenvalue, as a matrix of ``shape``."""
    size = shape[0] * shape[1]
    if size <= _DENSE:
        matrix = np.stack([apply(e.reshape(shape)).ravel() for e in np.eye(size)])
        return np.linalg.eigh((matrix + matrix.T) / 2)[1][:, 0].reshape(shape)
    operator = LinearOperator(
        (size, size), matvec=lambda v: apply(v.reshape(shape)).ravel(), dtype=float
    )
    start = np.random.default_rng(0).normal(size=size)
    return eigsh(operator, k=1, which="SA", v0=start)[1][:, 0].reshape(shape)


def _solve(h, g, constant, up, down, spin, penalty) -> SQDResult:
    problem = _Projected(h, g, up, down)
    n_up, n_down = int(up[0].sum()), int(down[0].sum())

    def shifted_spin(c):
        return problem.spin(c, n_up, n_down) - spin * (spin + 1) * c

    def apply(c):
        out = problem.energy(c)
        if spin is not None:
            out = out + penalty * shifted_spin(shifted_spin(c))
        return out

    c = _ground(apply, problem.shape_in)
    weight = c**2
    return SQDResult(
        energy=float((c * problem.energy(c)).sum() + constant),
        coefficients=c,
        up=up,
        down=down,
        occupancies=np.stack([weight.sum(axis=1) @ up, weight.sum(axis=0) @ down]),
        spin_squared=float((c * problem.spin(c, n_up, n_down)).sum()),
    )


def _reachable(patterns: np.ndarray) -> np.ndarray:
    """All patterns at most two electrons away from one of ``patterns``."""
    n, electrons = patterns.shape[1], int(patterns[0].sum())
    filled = np.array(list(combinations(range(n), electrons)), dtype=int)
    everything = np.zeros((len(filled), n), dtype=np.int64)
    np.put_along_axis(everything, filled.reshape(-1, electrons), 1, axis=1)
    near = (everything @ patterns.T).max(axis=1) >= electrons - 2
    return everything[near]


def _variance(h, g, result: SQDResult) -> float:
    """``<H^2> - <H>^2``: the squared length of ``H psi - <H> psi``."""
    up, down = _reachable(result.up), _reachable(result.down)
    problem = _Projected(h, g, result.up, result.down, up, down)
    c = result.coefficients
    embedded = (problem.down_same @ (problem.up_same @ c).T).T
    image = problem.energy(c)
    rest = image - (embedded * image).sum() * embedded
    return float((rest**2).sum())


def _batches(bits, size, count, join, rng):
    """Distinct up and down patterns of ``count`` random draws (Eq. 11)."""
    distinct, counts = np.unique(bits, axis=0, return_counts=True)
    if size is None or size >= len(distinct):
        draws = [distinct]  # every batch would be the same
    else:
        p = counts / counts.sum()
        draws = [
            distinct[rng.choice(len(distinct), size, replace=False, p=p)]
            for _ in range(count)
        ]
    for draw in draws:
        up = np.unique(draw[:, ::2], axis=0)
        down = np.unique(draw[:, 1::2], axis=0)
        if join:
            up = down = np.unique(np.concatenate([up, down]), axis=0)
        yield up, down


def sqd(
    one_body,
    two_body,
    samples,
    n_up: int,
    n_down: int,
    constant: float = 0.0,
    *,
    samples_per_batch: int | None = None,
    n_batches: int = 1,
    iterations: int = 5,
    occupancies=None,
    spin: float | None = None,
    spin_penalty: float = 0.2,
    variance: bool = False,
    seed: int = 0,
) -> SQDResult:
    r"""Lowest energy of a molecule from measured bit strings.

    See the module description for the steps. The energy is that of a real state,
    so it is never below the true lowest energy, however noisy the samples are.
    ``samples`` can come from ``backend.sample`` or from a real quantum computer.

    Args:
        one_body: ``h_pq`` over the molecule's orbitals, shape ``(n, n)``, real.
        two_body: ``(pq|rs)`` in chemists' notation, shape ``(n, n, n, n)``.
        samples: Bits of shape ``(shots, 2 n)``, Jordan-Wigner: qubit ``2p`` is
            orbital ``p`` with spin up, qubit ``2p + 1`` with spin down.
        n_up: Electrons with spin up.
        n_down: Electrons with spin down.
        constant: Added to every energy, usually the repulsion of the nuclei.
        samples_per_batch: Distinct results per batch. ``m`` results give at most
            ``4 m^2`` pairs of patterns to solve among. ``None`` uses all of them,
            in one batch.
        n_batches: Batches per round.
        iterations: Rounds. The first uses only results with the right numbers of
            electrons, so ``1`` means no repair.
        occupancies: First guess of the filling, shape ``(2, n)``. With it, the
            first round repairs too; needed if no result has the right numbers.
        spin: Prefer states of this total spin ``s`` (0 is a singlet) by adding
            ``spin_penalty * (S^2 - s (s + 1))^2`` when solving (Eq. 12). The
            returned energy does not contain the penalty.
        spin_penalty: Its strength; the paper uses 0.2.
        variance: Also compute ``<H^2> - <H>^2``. The error of the energy falls
            about in line with ``variance / energy^2`` (Eqs. 19 and 20), so runs of
            different sizes can be extended to zero variance. Slow for many
            orbitals.
        seed: Seed of the repairs and batches.

    Returns:
        :class:`SQDResult`: the best state of all rounds.

    Raises:
        ValueError: For wrong shapes, values that are not finite, integrals
            without the symmetries of real orbitals, a ``spin`` that is not 0,
            1/2, 1, ..., or if no result has the right numbers of electrons and
            there are no ``occupancies``.

    Example:
        >>> import numpy as np
        >>> from qcml.algorithms import hydrogen_integrals
        >>> h2 = hydrogen_integrals([(0, 0, 0), (0, 0, 1.4)])
        >>> samples = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 0, 0]])
        >>> result = sqd(
        ...     h2.one_body, h2.two_body, samples, 1, 1, h2.nuclear_repulsion
        ... )
        >>> round(result.energy, 5)
        -1.13728
    """
    h = np.asarray(one_body, dtype=float)
    g = np.asarray(two_body, dtype=float)
    bits = _as_bits(samples)
    n = bits.shape[1] // 2
    if h.shape != (n, n) or g.shape != (n, n, n, n):
        raise ValueError(
            f"samples of {2 * n} qubits need integrals of shapes ({n}, {n}) and "
            f"({n}, {n}, {n}, {n}), got {h.shape} and {g.shape}"
        )
    _check_integrals(h, g, constant)
    _check_electrons(n_up, n_down, n)
    check_count("iterations", iterations)
    check_count("n_batches", n_batches)
    if samples_per_batch is not None:
        check_count("samples_per_batch", samples_per_batch)
    if spin is not None:
        check_number("spin", spin, zero=True)
        if (2 * spin) % 1:
            raise ValueError(f"spin must be a multiple of 1/2, got {spin!r}")
    check_number("spin_penalty", spin_penalty, zero=True)
    if occupancies is not None:
        occupancies = _check_occupancies(occupancies, n)
    right = (bits[:, ::2].sum(axis=1) == n_up) & (bits[:, 1::2].sum(axis=1) == n_down)
    if occupancies is None and not right.any():
        raise ValueError(
            f"no sample has {n_up} electrons with spin up and {n_down} with spin "
            "down; give more samples or a first guess of the occupancies"
        )
    rng = np.random.default_rng(seed)
    best, history = None, []
    for _ in range(iterations):
        if occupancies is None:
            usable = bits[right]
        else:
            usable = recover_configurations(
                bits, occupancies, n_up, n_down, seed=int(rng.integers(2**32))
            )
        solved = [
            _solve(h, g, constant, up, down, spin, spin_penalty)
            for up, down in _batches(
                usable, samples_per_batch, n_batches, n_up == n_down, rng
            )
        ]
        occupancies = np.mean([r.occupancies for r in solved], axis=0)
        lowest = min(solved, key=lambda r: r.energy)
        history.append(lowest.energy)
        if best is None or lowest.energy < best.energy:
            best = lowest
    best.occupancies, best.history = occupancies, history
    if variance:
        best.variance = _variance(h, g, best)
    return best
