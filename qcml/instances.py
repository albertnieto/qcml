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

"""Generators of optimization instances whose difficulty has a published reason.

No theorem makes one finite instance hard. What exists, and what each family
here records in :attr:`Family.evidence`, is one of:

* ``"barrier"``: a proof that a named class of algorithms fails on the random
  ensemble as the size grows.
* ``"empirical"``: measured exponential running time, or a measured peak of
  difficulty, for the solvers of a study.
* ``"worst-case"``: only the problem class is NP-hard; nothing is known about
  these random instances.
* ``"control"``: instances that are expected to be easy for some good
  classical method, to compare the others with.

The sources are reviewed in the guide "How hard is an instance?". Each generator
says where it follows its source and where it differs. Costs are
:class:`~qcml.operators.PauliSum` objects to *minimize*, with one qubit per
variable and no slack qubits. Measures of one instance are in
:mod:`qcml.hardness`.

Example:
    >>> from qcml.instances import generate
    >>> instance = generate("labs", 6)
    >>> instance.optimum
    7.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from qcml.operators import PauliSum
from qcml.problems import independent_set, ising, maxcut, qubo

__all__ = [
    "knapsack",
    "traveling_salesman",
    "FAMILIES",
    "Family",
    "Instance",
    "generate",
    "labs",
    "list_families",
    "market_split",
    "maxcut_regular",
    "maximum_independent_set",
    "number_partitioning",
    "portfolio",
    "random_ksat",
    "sherrington_kirkpatrick",
    "wishart",
    "xorsat_3regular",
]

_TRIES = 10_000


@dataclass
class Instance:
    """One problem instance.

    Attributes:
        family: Name of the generator.
        cost: The :class:`~qcml.operators.PauliSum` to minimize (only I and Z).
        seed: Seed of the random draw; ``None`` if there is nothing random.
        data: The problem itself (graph edges, numbers, matrices, ...).
        planted: An optimal answer known by construction, one bit per qubit, or
            ``None``.
    """

    family: str
    cost: PauliSum
    seed: int | None = None
    data: dict[str, Any] = field(default_factory=dict)
    planted: np.ndarray | None = None

    @property
    def n_qubits(self) -> int:
        """Number of qubits (and of binary variables)."""
        return self.cost.n_qubits

    @cached_property
    def optimum(self) -> float:
        """The lowest cost, by trying every answer (at most 24 qubits)."""
        return float(self.cost.diagonal().min())

    def value(self, bits) -> float:
        """The cost of one answer.

        Args:
            bits: One 0 or 1 per qubit, qubit 0 first.

        Raises:
            ValueError: If there is not one bit per qubit.
        """
        bits = np.asarray(bits)
        if bits.shape != (self.n_qubits,) or not np.isin(bits, (0, 1)).all():
            raise ValueError(f"expected {self.n_qubits} bits, got {bits!r}")
        total = 0.0
        for word, coefficient in self.cost:
            ones = sum(int(b) for b, letter in zip(bits, word) if letter == "Z")
            total += coefficient if ones % 2 == 0 else -coefficient
        return float(total)

    def normalized(self) -> PauliSum:
        """The cost divided by its largest coefficient (identity left out).

        Some families have coefficients in the thousands, which makes the QAOA
        angles tiny. Dividing changes no answer, only the unit of energy.
        """
        largest = max((abs(c) for w, c in self.cost if set(w) != {"I"}), default=1.0)
        return self.cost * (1.0 / largest)


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _check_size(n_qubits: int, at_least: int) -> None:
    if n_qubits < at_least:
        raise ValueError(f"n_qubits must be at least {at_least}, got {n_qubits}")


def _from_factors(n: int, terms: list[tuple[tuple[int, ...], float]]) -> PauliSum:
    """A diagonal cost from ``(qubits, coefficient)``; a repeated qubit cancels."""
    words = []
    for qubits, coefficient in terms:
        letters = ["I"] * n
        for q in qubits:
            letters[q] = "I" if letters[q] == "Z" else "Z"
        words.append(("".join(letters), coefficient))
    return PauliSum(words, n)


def _regular_graph(n: int, degree: int, rng) -> list[tuple[int, int]]:
    """A uniformly random simple regular graph: pair the edge ends, reject bad ones."""
    if not 0 < degree < n or (n * degree) % 2:
        raise ValueError(
            f"no graph of degree {degree} on {n} nodes: need 0 < degree < n_qubits "
            "and n_qubits * degree even"
        )
    ends = np.repeat(np.arange(n), degree)
    for _ in range(_TRIES):
        pairs = np.sort(rng.permutation(ends).reshape(-1, 2), axis=1)
        edges = {(int(i), int(j)) for i, j in pairs}
        if len(edges) == len(pairs) and all(i != j for i, j in edges):
            return sorted(edges)
    raise ValueError(f"no simple graph found for degree {degree}; use a lower degree")


def maxcut_regular(
    n_qubits: int, *, degree: int = 3, weighted: bool = False, seed: int = 0
) -> Instance:
    """MaxCut on a random regular graph.

    Follows Zhou et al., arXiv:1812.01041v2: unweighted (``u3R``) or weights
    drawn uniformly from ``[0, 1]`` (``w3R``). They call an instance hard for
    adiabatic annealing when its minimum spectral gap is small, which happens
    more often with weights; measure it with
    :func:`qcml.hardness.annealing_gap`. The graph is drawn by pairing edge ends
    and rejecting loops and double edges (own implementation).

    Args:
        n_qubits: Number of nodes; ``n_qubits * degree`` must be even.
        degree: Edges per node.
        weighted: Random weights in ``[0, 1]`` instead of 1.
        seed: Seed of the graph and the weights.

    Raises:
        ValueError: If no such graph exists.
    """
    rng = _rng(seed)
    edges = _regular_graph(n_qubits, degree, rng)
    weights = rng.uniform(size=len(edges)) if weighted else np.ones(len(edges))
    edges = [(i, j, float(w)) for (i, j), w in zip(edges, weights)]
    return Instance("maxcut_regular", maxcut(edges, n_qubits), seed, {"edges": edges})


def sherrington_kirkpatrick(
    n_qubits: int, *, couplings: str = "gaussian", seed: int = 0
) -> Instance:
    """The Sherrington-Kirkpatrick spin glass: ``sum J_ij Z_i Z_j / sqrt(n)``.

    Follows Farhi et al., arXiv:1910.08187v4, Eq. (8), for every pair ``i < j``.
    A control: Montanari, arXiv:1812.10897v2, gives a polynomial-time algorithm
    for near-optimal answers, assuming a conjecture about the model.

    Args:
        n_qubits: Number of spins.
        couplings: ``"gaussian"`` (standard normal) or ``"signs"`` (+1 or -1).
        seed: Seed of the couplings.

    Raises:
        ValueError: For an unknown kind of couplings or fewer than 2 spins.
    """
    _check_size(n_qubits, 2)
    pairs = list(combinations(range(n_qubits), 2))
    rng = _rng(seed)
    if couplings == "gaussian":
        values = rng.standard_normal(len(pairs))
    elif couplings == "signs":
        values = rng.choice([-1.0, 1.0], len(pairs))
    else:
        raise ValueError(f"couplings must be 'gaussian' or 'signs', got {couplings!r}")
    j = {pair: float(v) / np.sqrt(n_qubits) for pair, v in zip(pairs, values)}
    cost = ising(np.zeros(n_qubits), j)
    return Instance("sherrington_kirkpatrick", cost, seed, {"couplings": j})


def maximum_independent_set(
    n_qubits: int, *, degree: float = 4.0, penalty: float = 2.0, seed: int = 0
) -> Instance:
    """Largest independent set of a sparse random graph ``G(n, m)``.

    The ensemble of Coja-Oghlan and Efthymiou, arXiv:1007.1378v3, with
    ``m = degree * n / 2`` edges: for large average degree, no efficient
    algorithm is known to go beyond half of the largest set, and Metropolis
    sampling needs exponential time above that. The proofs are asymptotic, in
    ``n`` and in the degree, so they say little about 20 nodes. The penalty form
    is :func:`qcml.problems.independent_set`.

    Args:
        n_qubits: Number of nodes.
        degree: Average number of edges per node.
        penalty: Cost of an edge inside the set; above 1.
        seed: Seed of the graph.

    Raises:
        ValueError: If the graph cannot have that many edges.
    """
    _check_size(n_qubits, 2)
    pairs = list(combinations(range(n_qubits), 2))
    n_edges = round(degree * n_qubits / 2)
    if not 0 <= n_edges <= len(pairs):
        raise ValueError(f"degree {degree} does not fit {n_qubits} nodes")
    chosen = _rng(seed).choice(len(pairs), n_edges, replace=False)
    edges = [pairs[k] for k in sorted(chosen)]
    cost = independent_set(edges, n_qubits, penalty)
    return Instance("maximum_independent_set", cost, seed, {"edges": edges})


def random_ksat(
    n_qubits: int,
    *,
    k: int = 3,
    ratio: float = 4.26,
    satisfiable: bool = False,
    seed: int = 0,
) -> Instance:
    """Random k-SAT: the cost is the number of clauses that are not satisfied.

    The default is 3-SAT at the clause-to-variable ratio 4.26, about where
    random formulas turn from satisfiable to unsatisfiable and solvers are
    slowest (Gamarnik, arXiv:2109.14409v1; he also explains why this peak is not
    a proof of hardness). Differs from Boulebnane and Montanaro,
    arXiv:2208.06909v1, Definition 1: there the number of clauses is Poisson
    distributed; here it is ``round(ratio * n_qubits)`` and the variables of a
    clause are different from each other. Use ``ratio=176.54`` with ``k=8`` for
    their Table 1.

    Args:
        n_qubits: Number of variables.
        k: Variables per clause.
        ratio: Clauses per variable.
        satisfiable: Draw again until every clause can be satisfied (checked
            exactly, so at most 24 variables). This changes the ensemble.
        seed: Seed of the clauses.

    Raises:
        ValueError: If ``k`` does not fit, or no satisfiable formula was drawn.
    """
    if not 1 <= k <= n_qubits:
        raise ValueError(f"need 1 <= k <= n_qubits, got k={k}, n_qubits={n_qubits}")
    rng = _rng(seed)
    n_clauses = round(ratio * n_qubits)
    for _ in range(_TRIES if satisfiable else 1):
        clauses = [
            [
                (int(v), bool(rng.integers(2)))
                for v in rng.choice(n_qubits, k, replace=False)
            ]
            for _ in range(n_clauses)
        ]
        terms: dict[tuple[int, ...], float] = {}
        for clause in clauses:
            # A literal x is false when Z = +1, "not x" when Z = -1.
            for size in range(k + 1):
                for part in combinations(clause, size):
                    key = tuple(sorted(v for v, _ in part))
                    sign = (-1.0) ** sum(negated for _, negated in part)
                    terms[key] = terms.get(key, 0.0) + sign / 2**k
        cost = _from_factors(n_qubits, list(terms.items()))
        instance = Instance("random_ksat", cost, seed, {"clauses": clauses})
        if not satisfiable or instance.optimum == 0:
            return instance
    raise ValueError(f"no satisfiable formula in {_TRIES} draws; lower the ratio")


def number_partitioning(
    n_qubits: int, *, kappa: float = 1.0, seed: int = 0
) -> Instance:
    """Split numbers into two groups with sums as equal as possible.

    Follows Mertens, arXiv:cond-mat/9807077v3: ``n`` integers drawn uniformly
    from ``1 .. 2**b`` with ``b = round(kappa * n)`` bits. Above the critical
    ``kappa_c = 1 - ln(pi n / 6) / (2 n ln 2)`` (his Eq. (14); about 0.9 at 12
    numbers) there is typically no perfect split and search takes exponential
    time; below it perfect splits are plentiful. The cost is the *square* of the
    difference of the two sums, as in Lucas, arXiv:1302.5843v3.

    Args:
        n_qubits: How many numbers.
        kappa: Bits per number divided by ``n_qubits``.
        seed: Seed of the numbers.

    Raises:
        ValueError: If the numbers are too large for exact double precision.
    """
    _check_size(n_qubits, 2)
    n = n_qubits
    bits = max(1, round(kappa * n))
    if 2 * bits + 2 * np.log2(n) > 52:
        raise ValueError(
            f"{bits}-bit numbers squared lose precision in a double; lower kappa"
        )
    numbers = [int(a) for a in _rng(seed).integers(1, 2**bits + 1, n)]
    terms = [((), float(sum(a * a for a in numbers)))]
    terms += [
        ((i, j), 2.0 * numbers[i] * numbers[j]) for i, j in combinations(range(n), 2)
    ]
    critical = 1 - np.log(np.pi * n / 6) / (2 * n * np.log(2))
    data = {"numbers": numbers, "bits": bits, "critical_kappa": float(critical)}
    return Instance("number_partitioning", _from_factors(n, terms), seed, data)


def _market_split_cost(a: np.ndarray, b: np.ndarray) -> PauliSum:
    """``sum (b - A x)**2`` with ``x = (1 - Z) / 2``."""
    n = a.shape[1]
    offset = a.sum(axis=1) / 2 - b
    terms = [((), float(np.sum(offset**2) + np.sum(a.astype(float) ** 2) / 4))]
    terms += [((j,), float(-np.sum(offset * a[:, j]))) for j in range(n)]
    terms += [
        ((i, j), float(np.sum(a[:, i] * a[:, j]) / 2))
        for i, j in combinations(range(n), 2)
    ]
    return _from_factors(n, terms)


def market_split(
    n_qubits: int = 10,
    *,
    constraints: int | None = None,
    bound: int = 100,
    seed: int = 0,
) -> Instance:
    """Market split: solve ``A x = b`` with bits ``x``, hard already when small.

    The instances of Cornuejols and Dawande as described and built in QOBLIB
    (Koch et al., arXiv:2504.03832v2, Sec. 4.1): ``n = 10 (m - 1)`` variables,
    ``m`` equations, entries uniform in ``0 .. bound - 1`` and
    ``b = floor(row sum / 2)``. As QOBLIB does for ``m <= 7``, only instances
    with a solution are kept (here checked by trying every ``x``). The cost is
    ``sum (b - A x)**2``, their QUBO form; it is 0 exactly on the solutions.

    Args:
        n_qubits: Number of variables; 10 gives ``m = 2``, 20 gives ``m = 3``.
        constraints: Number of equations; default ``n_qubits / 10 + 1``, rounded.
            Another value leaves the published hard family.
        bound: Entries are below this; QOBLIB uses 50, 100 and 200.
        seed: Seed of the matrix.

    Raises:
        ValueError: If no solvable instance was found.
    """
    _check_size(n_qubits, 2)
    m = round(n_qubits / 10) + 1 if constraints is None else constraints
    if m < 1 or bound < 2:
        raise ValueError(f"need constraints >= 1 and bound >= 2, got {m}, {bound}")
    rng = _rng(seed)
    for _ in range(_TRIES):
        a = rng.integers(0, bound, (m, n_qubits))
        b = a.sum(axis=1) // 2
        # A x for every x, one bit at a time: much faster than building the cost
        # of each draw only to see that nothing solves it.
        sums = np.zeros((1, m), dtype=np.int64)
        for column in a.T:
            sums = np.concatenate([sums, sums + column])
        if not (sums == b).all(axis=1).any():
            continue
        cost = _market_split_cost(a, b)
        return Instance("market_split", cost, seed, {"A": a, "b": b})
    raise ValueError(f"no solvable instance in {_TRIES} draws; use fewer constraints")


def labs(n_qubits: int) -> Instance:
    """Low autocorrelation binary sequences: one hard instance per length.

    Minimizes ``E = sum_{k=1}^{n-1} (sum_i s_i s_{i+k})**2`` over signs
    ``s_i`` (Packebusch and Mertens, arXiv:1512.02475v2, Eqs. (1) and (2),
    followed exactly). Their branch and bound takes time ``1.73**n``, and QOBLIB
    lists it among the problems that are hard at the smallest sizes. It has
    4-qubit terms. Nothing is random.

    Args:
        n_qubits: Length of the sequence, at least 3.
    """
    _check_size(n_qubits, 3)
    n = n_qubits
    terms = [
        ((i, i + k, j, j + k), 1.0)
        for k in range(1, n)
        for i in range(n - k)
        for j in range(n - k)
    ]
    return Instance("labs", _from_factors(n, terms))


def _full_rank_gf2(rows: list[int]) -> bool:
    """Whether bit masks are linearly independent modulo 2."""
    basis: list[int] = []
    for row in rows:
        for other in basis:
            row = min(row, row ^ other)
        if not row:
            return False
        basis.append(row)
    return True


def xorsat_3regular(n_qubits: int, *, seed: int = 0) -> Instance:
    """Planted 3-regular 3-XORSAT: a "golf course" landscape for local search.

    Follows the problem of Kowalsky et al., arXiv:2103.08464v2: ``n`` parity
    equations on ``n`` bits, three bits per equation, every bit in three
    equations, with one solution. The cost is the number of broken equations.
    Differs: they reduce it to a QUBO with one extra bit per equation; here the
    3-qubit terms are kept, so no extra qubits are needed. Gaussian elimination
    solves it at once, so it is hard for local search, not a hard problem.

    Args:
        n_qubits: Number of bits, at least 4.
        seed: Seed of the equations and the solution.

    Raises:
        ValueError: If no system with one solution was found.
    """
    _check_size(n_qubits, 4)
    n = n_qubits
    rng = _rng(seed)
    ends = np.repeat(np.arange(n), 3)
    for _ in range(_TRIES):
        triples = np.sort(rng.permutation(ends).reshape(n, 3), axis=1)
        if np.any(triples[:, 1:] == triples[:, :-1]):
            continue
        if _full_rank_gf2([sum(1 << int(q) for q in row) for row in triples]):
            break
    else:
        raise ValueError(f"no system with one solution on {n} bits; change the size")
    planted = rng.integers(0, 2, n)
    parity = planted[triples].sum(axis=1) % 2
    terms = [((), n / 2)]
    terms += [
        (tuple(int(q) for q in row), -0.5 * (-1.0) ** int(p))
        for row, p in zip(triples, parity)
    ]
    data = {"equations": triples, "parity": parity}
    return Instance("xorsat_3regular", _from_factors(n, terms), seed, data, planted)


def wishart(n_qubits: int, *, equations: int | None = None, seed: int = 0) -> Instance:
    """The Wishart planted ensemble: a dense spin glass with a known answer.

    Follows Hamze et al., arXiv:1906.00275v2, Algorithm 1 and Eqs. (3) to (8):
    ``M`` Gaussian columns orthogonal to a planted sign vector ``t``, couplings
    ``-W W^T / n`` without the diagonal. The planted answer is the ground state.
    ``M`` tunes the difficulty; the default ``1.63 + 0.073 n``, rounded, is their
    fit for the hardest ``M`` when an answer counts within ``1e-7``, fitted on
    larger systems than qcml can simulate.

    Args:
        n_qubits: Number of spins.
        equations: ``M``, the number of columns.
        seed: Seed of the columns and of the planted answer.

    Raises:
        ValueError: If ``equations`` is below 1.
    """
    _check_size(n_qubits, 2)
    n = n_qubits
    m = round(1.63 + 0.073 * n) if equations is None else equations
    if m < 1:
        raise ValueError(f"equations must be at least 1, got {m}")
    rng = _rng(seed)
    planted = rng.integers(0, 2, n)
    t = 1.0 - 2.0 * planted
    z = rng.standard_normal((n, m))
    w = np.sqrt(n / (n - 1)) * (z - np.outer(t, t @ z) / n)
    gram = w @ w.T / n
    j = {(a, b): float(gram[a, b]) for a, b in combinations(range(n), 2)}
    cost = ising(np.zeros(n), j)
    return Instance("wishart", cost, seed, {"W": w}, planted)


def portfolio(
    n_qubits: int,
    *,
    budget: int | None = None,
    risk_aversion: float = 1.0,
    factors: int = 3,
    seed: int = 0,
) -> Instance:
    """Choose ``budget`` assets: low risk, high expected return.

    Minimizes ``risk_aversion * x^T C x - mu^T x`` with ``sum x = budget``, the
    constraint added as a penalty. The data are synthetic (own design): returns
    ``mu`` uniform in ``[0, 0.2]`` and a covariance from a few common factors
    plus own noise. Choosing a set of fixed size is NP-hard in general, but
    nothing says these small random instances are hard: use them as a use case,
    not as a hardness claim.

    Args:
        n_qubits: Number of assets.
        budget: How many to choose; default half.
        risk_aversion: Weight of the risk; at least 0.
        factors: Common factors of the returns.
        seed: Seed of the data.

    Raises:
        ValueError: If the budget or the settings do not fit.
    """
    _check_size(n_qubits, 2)
    n = n_qubits
    budget = n // 2 if budget is None else budget
    if not 0 < budget < n:
        raise ValueError(f"budget must be between 1 and {n - 1}, got {budget}")
    if risk_aversion < 0 or factors < 1:
        raise ValueError("need risk_aversion >= 0 and factors >= 1")
    rng = _rng(seed)
    mu = rng.uniform(0.0, 0.2, n)
    loadings = rng.normal(0.0, 0.2 / np.sqrt(factors), (n, factors))
    covariance = loadings @ loadings.T + np.diag(rng.uniform(0.01, 0.05, n))
    cost, penalty = _portfolio_cost(mu, covariance, budget, risk_aversion)
    data = {
        "returns": mu,
        "covariance": covariance,
        "budget": budget,
        "penalty": penalty,
    }
    return Instance("portfolio", cost, seed, data)


def _portfolio_cost(mu, covariance, budget: int, risk_aversion: float):
    """``risk_aversion x^T C x - mu^T x`` with ``sum x = budget`` as a penalty."""
    n = len(mu)
    # Larger than the whole range of the objective, so breaking the budget never pays.
    penalty = float(risk_aversion * np.abs(covariance).sum() + 2 * np.abs(mu).sum())
    q = risk_aversion * covariance - np.diag(mu)
    q += penalty * (np.ones((n, n)) - 2 * budget * np.eye(n))
    return qubo(q) + PauliSum([("I" * n, penalty * budget**2)], n), penalty


def knapsack(n_qubits: int, *, largest_weight: int = 10, seed: int = 0) -> Instance:
    """Pack items of most value into a knapsack that carries at most ``capacity``.

    The formulation is that of Lucas, arXiv:1302.5843v3, Sec. 5.2, with the
    "log trick": slack bits, not one bit per possible weight, hold the weight of
    the packed items. It minimizes ``A (sum w x + slack - capacity)**2 - sum v x``
    with ``A = max v + 1`` (Lucas asks for ``A > max v``). The first qubits are
    the items, the last ones the slack, so ``n_qubits`` counts both.

    The data are own design: weights uniform in ``1 .. largest_weight``, values
    ``weight + largest_weight / 10``, the "strongly correlated" kind that the
    literature reports as harder (Pisinger 2005; not read), and a capacity of
    about half the total weight. Instances this small are not the hard ones of
    that literature.

    Args:
        n_qubits: Items plus slack bits, at least 6.
        largest_weight: Largest weight, at least 2.
        seed: Seed of the weights.

    Raises:
        ValueError: If the size and the weights leave no valid instance.
    """
    _check_size(n_qubits, 6)
    if largest_weight < 2:
        raise ValueError(f"largest_weight must be at least 2, got {largest_weight}")
    slack = max(2, int(np.floor(np.log2(n_qubits * largest_weight / 4))))
    n = n_qubits - slack
    if n < 2:
        raise ValueError(f"{n_qubits} qubits leave fewer than 2 items")
    rng = _rng(seed)
    for _ in range(_TRIES):
        weights = rng.integers(1, largest_weight + 1, n)
        total = int(weights.sum())
        # ``slack`` bits hold exactly the numbers 0 .. capacity.
        capacity = min(max(total // 2, 2 ** (slack - 1)), 2**slack - 1)
        if capacity < total:
            break
    else:
        raise ValueError("the items always fit; use smaller weights")
    values = weights + largest_weight / 10
    steps = [2**k for k in range(slack - 1)]
    steps.append(capacity - sum(steps))
    row = np.concatenate([weights, steps]).astype(float)
    penalty = float(values.max() + 1)
    linear = np.concatenate([values, np.zeros(slack)])
    q = penalty * (np.outer(row, row) - 2 * capacity * np.diag(row)) - np.diag(linear)
    cost = qubo(q) + PauliSum([("I" * n_qubits, penalty * capacity**2)], n_qubits)
    data = {
        "weights": weights,
        "values": values,
        "capacity": capacity,
        "penalty": penalty,
    }
    return Instance("knapsack", cost, seed, data)


def traveling_salesman(n_qubits: int, *, seed: int = 0) -> Instance:
    """The shortest round trip through ``m`` cities, with ``(m - 1)**2`` qubits.

    The formulation of Lucas, arXiv:1302.5843v3, Sec. 7.1 and 7.2: the trip
    starts at city 0, and the bit ``(v - 1)(m - 1) + j - 1`` says that city ``v``
    is the ``j``-th stop. The cost is the length of the trip plus ``A`` times
    ``(1 - visits)**2`` for every city and every stop, with ``B = 1`` and
    ``A = 2 max distance`` (Lucas asks for ``A > max distance``). The cities are
    random points in the unit square (own design).

    Args:
        n_qubits: ``(m - 1)**2`` for ``m`` of at least 3 cities: 4, 9, 16, ...
        seed: Seed of the cities.

    Raises:
        ValueError: If ``n_qubits`` is not such a square.
    """
    _check_size(n_qubits, 4)
    side = round(np.sqrt(n_qubits))
    if side**2 != n_qubits:
        raise ValueError(f"n_qubits must be a square (4, 9, 16), got {n_qubits}")
    cities = side + 1
    points = _rng(seed).random((cities, 2))
    distance = np.linalg.norm(points[:, None] - points[None], axis=-1)
    penalty = float(2 * distance.max())
    q = np.zeros((n_qubits, n_qubits))

    def bit(city: int, stop: int) -> int:
        return (city - 1) * side + stop - 1

    groups = [[bit(v, j) for j in range(1, cities)] for v in range(1, cities)]
    groups += [[bit(v, j) for v in range(1, cities)] for j in range(1, cities)]
    for group in groups:  # (1 - sum x)**2 = 1 - sum x + 2 sum of pairs
        for i in group:
            q[i, i] -= penalty
        for i, k in combinations(group, 2):
            q[i, k] += 2 * penalty
    for v in range(1, cities):
        q[bit(v, 1), bit(v, 1)] += distance[0, v]
        q[bit(v, side), bit(v, side)] += distance[v, 0]
        for u in range(1, cities):
            if u != v:
                for j in range(1, side):
                    q[bit(u, j), bit(v, j + 1)] += distance[u, v]
    cost = qubo(q) + PauliSum([("I" * n_qubits, penalty * len(groups))], n_qubits)
    data = {"points": points, "distance": distance, "penalty": penalty}
    return Instance("traveling_salesman", cost, seed, data)


@dataclass(frozen=True)
class Family:
    """A family of instances and why it might be hard.

    Attributes:
        generator: ``generator(n_qubits, seed=..., **options)``; :func:`labs`
            takes no seed.
        use_case: What the problem models.
        evidence: ``"barrier"``, ``"empirical"``, ``"worst-case"`` or
            ``"control"``, see the module.
        reason: What exactly is known, in one sentence.
        source: Where it comes from.
    """

    generator: Callable[..., Instance]
    use_case: str
    evidence: str
    reason: str
    source: str


FAMILIES: dict[str, Family] = {
    "maximum_independent_set": Family(
        maximum_independent_set,
        "scheduling without conflicts, wireless channels",
        "barrier",
        "large sparse random graphs: clustering stops local search and shallow QAOA",
        "arXiv:1007.1378, arXiv:2004.09002",
    ),
    "number_partitioning": Family(
        number_partitioning,
        "balancing loads, splitting trial groups",
        "barrier",
        "overlap gap property rules out stable algorithms; easy-hard transition",
        "arXiv:2103.01369, arXiv:cond-mat/9807077",
    ),
    "market_split": Family(
        market_split,
        "sharing retailers between divisions, equality constraints",
        "empirical",
        "branch and bound already struggles at tens of variables",
        "arXiv:2504.03832",
    ),
    "labs": Family(
        labs,
        "radar and communication signals",
        "empirical",
        "best known exact method takes time 1.73**n",
        "arXiv:1512.02475, arXiv:2308.02342",
    ),
    "xorsat_3regular": Family(
        xorsat_3regular,
        "parity checks; a test of heuristic solvers",
        "empirical",
        "exponential time for local search, although Gaussian elimination solves it",
        "arXiv:2103.08464",
    ),
    "wishart": Family(
        wishart,
        "solver benchmarking with a known answer",
        "empirical",
        "tunable peak of parallel tempering time",
        "arXiv:1906.00275",
    ),
    "random_ksat": Family(
        random_ksat,
        "logic, verification, planning",
        "empirical",
        "solvers are slowest near the satisfiability threshold",
        "arXiv:2109.14409, arXiv:2208.06909",
    ),
    "maxcut_regular": Family(
        maxcut_regular,
        "clustering, circuit layout, the usual QAOA test",
        "worst-case",
        "NP-hard to approximate in the worst case; some weighted graphs have tiny "
        "annealing gaps",
        "doi:10.1145/502090.502098, arXiv:1812.01041",
    ),
    "portfolio": Family(
        portfolio,
        "choosing investments",
        "worst-case",
        "nothing is known about small random instances",
        "own design",
    ),
    "knapsack": Family(
        knapsack,
        "loading, budgets with an upper limit",
        "worst-case",
        "NP-hard; small strongly correlated instances are not known to be hard",
        "arXiv:1302.5843",
    ),
    "traveling_salesman": Family(
        traveling_salesman,
        "routing; sizes 4, 9, 16",
        "worst-case",
        "NP-hard; nothing is known about tiny random instances",
        "arXiv:1302.5843",
    ),
    "sherrington_kirkpatrick": Family(
        sherrington_kirkpatrick,
        "spin glasses, dense couplings",
        "control",
        "near-optimal answers in polynomial time, under a conjecture",
        "arXiv:1812.10897, arXiv:1910.08187",
    ),
}


def list_families() -> pd.DataFrame:
    """All families with their use case and the kind of hardness evidence."""
    return pd.DataFrame(
        [
            {
                "family": name,
                "use_case": f.use_case,
                "evidence": f.evidence,
                "reason": f.reason,
                "source": f.source,
            }
            for name, f in FAMILIES.items()
        ]
    ).set_index("family")


def generate(family: str, n_qubits: int, *, seed: int = 0, **options) -> Instance:
    """One instance of a family.

    Args:
        family: A name in :data:`FAMILIES`.
        n_qubits: Size of the instance.
        seed: Seed of the random draw (ignored by ``"labs"``).
        **options: Passed to the generator of the family.

    Raises:
        ValueError: For an unknown family or a size that does not fit it.
    """
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; choose one of {list(FAMILIES)}")
    if family == "labs":
        return labs(n_qubits, **options)
    return FAMILIES[family].generator(n_qubits, seed=seed, **options)
