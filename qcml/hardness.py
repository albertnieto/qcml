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

"""How hard one small instance is, measured by trying every answer.

These numbers compare instances of the *same size*. They say nothing about how
the difficulty grows, which is what hardness means in theory; for that, measure
several sizes. Every answer is visited, so at most 24 qubits.

Example:
    >>> from qcml.hardness import measure
    >>> from qcml.instances import generate
    >>> result = measure(generate("labs", 6).cost)
    >>> result["optimum"], result["optimal_answers"]
    (7.0, 28)
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

from qcml.instances import Instance, generate
from qcml.operators import PauliSum

__all__ = ["annealing_gap", "hardest", "measure", "simulated_annealing"]

_GAP_LIMIT = 14
# Families where these keys did not rank instances as QAOA did: mean rank
# correlation below 0.3 (docs/research/instance-hardness.md).
_WEAK_FAMILIES = ("number_partitioning", "portfolio", "wishart", "xorsat_3regular")
_WEAK_KEYS = ("tts99", "descent_probability", "local_minima", "annealing_gap")
# The same for simulated annealing, which did rank 3-XORSAT.
_WEAK_FOR_ANNEALING = ("number_partitioning", "portfolio", "wishart")


def _rounding(cost: PauliSum) -> float:
    """The largest rounding error of a value: closer values are the same level.

    Based on the sum of the coefficients, not on a fixed share of the cost, so
    that integer costs of size 1e12 keep their levels apart.
    """
    return 8 * np.finfo(float).eps * sum(abs(c) for _, c in cost)


def measure(cost: PauliSum) -> dict[str, float]:
    """Exact features of the landscape of a diagonal cost.

    Greedy descent means: from an answer, flip the one bit that lowers the cost
    most, until no flip lowers it. ``tts99`` is the number of descents from
    random starts needed to see an optimal answer with probability 0.99, the
    time-to-solution of Kowalsky et al., arXiv:2103.08464v2, Eq. (2), with one
    descent as one run. The other features are own design.

    Args:
        cost: A :class:`~qcml.operators.PauliSum` with only ``I`` and ``Z``.

    Returns:
        ``optimum``; ``optimal_answers`` (how many answers reach it);
        ``random_probability`` (chance that a random answer is optimal);
        ``gap`` (second best cost minus the best, 0 for a constant cost);
        ``local_minima`` (answers that no single flip improves and that are not
        optimal); ``descent_probability`` (chance that greedy descent from a
        random start ends at an optimum); ``tts99``.

    Raises:
        ValueError: If the cost is not diagonal or has more than 24 qubits.
    """
    values = cost.diagonal()
    tolerance = _rounding(cost)
    optimum = values.min()
    optimal = values <= optimum + tolerance
    above = values[~optimal]
    index = np.arange(len(values))
    best_value, best = values.copy(), index.copy()
    for qubit in range(cost.n_qubits):
        neighbour = index ^ (1 << qubit)
        better = values[neighbour] < best_value - tolerance
        best_value = np.where(better, values[neighbour], best_value)
        best = np.where(better, neighbour, best)
    stuck = best == index
    end = best
    while not np.array_equal(end, end[end]):
        end = end[end]
    probability = float(optimal[end].mean())
    if probability >= 1:
        tts = 1.0
    elif probability > 0:
        tts = max(1.0, float(np.log(0.01) / np.log1p(-probability)))
    else:  # cannot happen: an optimal answer is its own descent
        tts = np.inf
    return {
        "optimum": float(optimum),
        "optimal_answers": int(optimal.sum()),
        "random_probability": float(optimal.mean()),
        "gap": float(above.min() - optimum) if above.size else 0.0,
        "local_minima": int((stuck & ~optimal).sum()),
        "descent_probability": probability,
        "tts99": tts,
    }


def annealing_gap(cost: PauliSum, points: int = 51) -> float:
    """Smallest energy gap on the way from the mixer to the cost.

    For ``H(s) = -(1 - s) sum X + s C`` with ``s`` from 0 to 1, a small gap means
    that quantum annealing has to be slow (time about ``1 / gap**2``); Zhou et
    al., arXiv:1812.01041v2, Sec. V, call such instances hard. If the cost does
    not change when all bits are flipped (MaxCut), only states that keep this
    symmetry are counted, as they do. Own design where the optimum is reached by
    several answers: the gap is from the lowest level to the first level that
    does not end among the optimal answers.

    ``C`` is the cost divided by its largest coefficient, so the number does not
    depend on the unit of the cost. It is the smallest value over ``points``
    values of ``s``, so it can be a little above the true minimum.

    Args:
        cost: A :class:`~qcml.operators.PauliSum` with only ``I`` and ``Z``.
        points: Values of ``s`` to look at, at least 2.

    Returns:
        The smallest gap.

    Raises:
        ValueError: If there are more than 14 qubits, the cost is not diagonal
            or constant, or ``points`` is below 2.
    """
    n = cost.n_qubits
    if n > _GAP_LIMIT:
        raise ValueError(
            f"the gap is computed for at most {_GAP_LIMIT} qubits, not {n}"
        )
    if points < 2:
        raise ValueError(f"points must be at least 2, got {points}")
    largest = max((abs(c) for w, c in cost if set(w) != {"I"}), default=0.0)
    if not largest:
        raise ValueError("a constant cost has no gap")
    values = cost.diagonal() / largest
    all_ones = 2**n - 1
    index = np.arange(2**n)
    flips = [1 << q for q in range(n)]
    tolerance = _rounding(cost) / largest
    if np.abs(values - values[index ^ all_ones]).max() <= tolerance:
        # Basis |x> + |not x> with the first bit of x equal to 0.
        half = 2 ** (n - 1)
        index, values = index[:half], values[:half]
        flips = [1 << q for q in range(n - 1)] + [half - 1]
    size = len(index)
    mixer = sparse.csr_array((size, size))
    for flip in flips:
        mixer = mixer - sparse.csr_array(
            (np.ones(size), (index, index ^ flip)), shape=(size, size)
        )
    ground = int((values <= values.min() + tolerance).sum())
    if ground >= size:
        raise ValueError("a constant cost has no gap")
    dense = size <= 512 or ground + 1 > size // 4
    smallest = np.inf
    start = np.random.default_rng(0).standard_normal(size)
    for s in np.linspace(0.0, 1.0, points):
        if s == 1.0:
            levels = np.sort(values)
        else:
            h = (1 - s) * mixer + sparse.diags_array(s * values)
            if dense:
                levels = np.linalg.eigvalsh(h.toarray())
            else:
                levels = np.sort(
                    eigsh(
                        h,
                        k=ground + 1,
                        which="SA",
                        v0=start,
                        # SciPy's 20 vectors do not converge on crowded levels
                        ncv=max(64, 2 * ground + 3),
                        return_eigenvectors=False,
                    )
                )
        smallest = min(smallest, float(levels[ground] - levels[0]))
    return smallest


def simulated_annealing(
    cost: PauliSum, *, sweeps: int = 20, runs: int = 1000, seed: int = 0
) -> dict[str, float]:
    """How hard the instance is for simulated annealing, a classical baseline.

    Each run starts at a random answer and, ``sweeps`` times, proposes to flip
    every bit in turn: a flip that changes the cost by ``d`` is taken with
    probability ``min(1, exp(-beta d))`` (Metropolis). ``beta`` rises
    geometrically from ``ln 2 / d_max`` to ``ln 100 / d_min``, the largest and
    the smallest change a single flip can make. The method is that of
    Kirkpatrick, Gelatt and Vecchi (1983; not read); this schedule is own design.
    The time to solution follows Kowalsky et al., arXiv:2103.08464v2, Eq. (2),
    counted in sweeps.

    Args:
        cost: A :class:`~qcml.operators.PauliSum` with only ``I`` and ``Z``.
        sweeps: Sweeps of one run.
        runs: Independent runs used to estimate the chance of success.
        seed: Seed of the random numbers.

    Returns:
        ``success_probability`` (share of runs that visited an optimum) and
        ``tts99``, the sweeps needed in total to see an optimum with probability
        0.99 (at least ``sweeps``; infinite if no run succeeded).

    Raises:
        ValueError: If ``sweeps`` or ``runs`` is below 1, or the cost is not
            diagonal or has more than 24 qubits.
    """
    if sweeps < 1 or runs < 1:
        raise ValueError(f"sweeps and runs must be at least 1, got {sweeps}, {runs}")
    values = cost.diagonal()
    tolerance = _rounding(cost)
    index = np.arange(len(values))
    largest, smallest = 0.0, np.inf
    for qubit in range(cost.n_qubits):
        step = np.abs(values[index ^ (1 << qubit)] - values)
        step = step[step > tolerance]
        if step.size:
            largest = max(largest, step.max())
            smallest = min(smallest, step.min())
    optimal = values <= values.min() + tolerance
    rng = np.random.default_rng(seed)
    state = rng.integers(len(values), size=runs)
    found = optimal[state]
    if largest:
        betas = np.geomspace(np.log(2) / largest, np.log(100) / smallest, sweeps)
        for beta in betas:
            for qubit in range(cost.n_qubits):
                proposal = state ^ (1 << qubit)
                change = values[proposal] - values[state]
                accept = rng.random(runs) < np.exp(-beta * np.maximum(change, 0.0))
                state = np.where(accept, proposal, state)
                found |= optimal[state]
    probability = float(found.mean())
    if probability >= 1:
        tts = float(sweeps)
    elif probability > 0:
        tts = sweeps * max(1.0, float(np.log(0.01) / np.log1p(-probability)))
    else:
        tts = np.inf
    return {"success_probability": probability, "tts99": tts}


def hardest(
    family: str,
    n_qubits: int,
    *,
    trials: int = 100,
    keep: int = 1,
    key: str = "tts99",
    seed: int = 0,
    **options,
) -> list[Instance]:
    """Draw many instances and keep the hardest by one measure (own design).

    This picks the unusual tail of an ensemble: report it as such, because what
    is proven or measured about typical instances does not carry over.

    Args:
        family: A name in :data:`qcml.instances.FAMILIES`.
        n_qubits: Size of the instances.
        trials: How many to draw, with seeds ``seed .. seed + trials - 1``.
        keep: How many to return, hardest first.
        key: ``"tts99"``, ``"local_minima"`` (higher is harder) or
            ``"descent_probability"``, ``"random_probability"``,
            ``"annealing_gap"`` (lower is harder), or ``"simulated_annealing"``
            (more sweeps, as :func:`simulated_annealing` counts them, is harder).
        seed: First seed.
        **options: Passed to the generator.

    Raises:
        ValueError: For an unknown key or fewer trials than ``keep``.

    Warns:
        UserWarning: If the key did not predict QAOA for this family in the
            research page, or gives every instance the same score.
    """
    higher = ("tts99", "local_minima", "simulated_annealing")
    lower = ("descent_probability", "random_probability", "annealing_gap")
    if key not in higher + lower:
        raise ValueError(f"key must be one of {higher + lower}, got {key!r}")
    if not 1 <= keep <= trials:
        raise ValueError(f"need 1 <= keep <= trials, got keep={keep}, trials={trials}")
    instances = [
        generate(family, n_qubits, seed=seed + k, **options) for k in range(trials)
    ]
    if key == "annealing_gap":
        scores = [annealing_gap(i.cost) for i in instances]
    elif key == "simulated_annealing":
        scores = [simulated_annealing(i.cost)["tts99"] for i in instances]
    else:
        scores = [measure(i.cost)[key] for i in instances]
    if trials > 1 and np.ptp(scores) == 0:
        warnings.warn(
            f"{key} is the same for all {trials} instances: they are not ranked",
            stacklevel=2,
        )
    elif (family in _WEAK_FAMILIES and key in _WEAK_KEYS) or (
        family in _WEAK_FOR_ANNEALING and key == "simulated_annealing"
    ):
        warnings.warn(
            f"{key} did not predict which {family} instances are hard for QAOA",
            stacklevel=2,
        )
    order = np.argsort(np.asarray(scores) * (-1 if key in higher else 1), kind="stable")
    return [instances[k] for k in order[:keep]]
