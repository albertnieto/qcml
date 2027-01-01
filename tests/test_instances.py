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

"""The instance generators against the definitions, tried answer by answer."""

from __future__ import annotations

from itertools import permutations, product

import numpy as np
import pytest

from qcml.hardness import annealing_gap, hardest, measure, simulated_annealing
from qcml.instances import FAMILIES, generate, list_families
from qcml.operators import PauliSum
from qcml.problems import maxcut

SIZES = dict.fromkeys(FAMILIES, 8) | {"market_split": 10, "traveling_salesman": 9}


def answers(n):
    return np.array(list(product((0, 1), repeat=n)))


def check(instance, direct):
    """The cost equals ``direct(bits)`` on every answer."""
    expected = [direct(x) for x in answers(instance.n_qubits)]
    np.testing.assert_allclose(instance.cost.diagonal(), expected, atol=1e-9)


@pytest.mark.parametrize("family", FAMILIES)
def test_same_seed_same_instance(family):
    first, second = (generate(family, SIZES[family], seed=3) for _ in range(2))
    assert first.cost.terms == second.cost.terms
    assert first.n_qubits == SIZES[family]
    if family != "labs":
        assert generate(family, SIZES[family], seed=4).cost.terms != first.cost.terms


@pytest.mark.parametrize("family", FAMILIES)
def test_value_matches_diagonal(family):
    instance = generate(family, SIZES[family])
    bits = answers(instance.n_qubits)[::37]
    values = instance.cost.diagonal()[::37]
    np.testing.assert_allclose([instance.value(x) for x in bits], values, atol=1e-9)
    assert instance.value(bits[0]) >= instance.optimum - 1e-9


def test_maxcut_regular():
    instance = generate("maxcut_regular", 8, weighted=True, seed=1)
    edges = instance.data["edges"]
    degrees = np.bincount([q for i, j, _ in edges for q in (i, j)], minlength=8)
    assert list(degrees) == [3] * 8
    check(instance, lambda x: -sum(w for i, j, w in edges if x[i] != x[j]))


def test_sherrington_kirkpatrick():
    instance = generate("sherrington_kirkpatrick", 6, couplings="signs")
    j = instance.data["couplings"]
    assert {round(abs(v) * np.sqrt(6), 12) for v in j.values()} == {1.0}
    check(
        instance,
        lambda x: sum(v * (1 - 2 * x[a]) * (1 - 2 * x[b]) for (a, b), v in j.items()),
    )


def test_maximum_independent_set():
    instance = generate("maximum_independent_set", 8, seed=2)
    edges = instance.data["edges"]
    assert len(edges) == 16
    check(instance, lambda x: -x.sum() + 2 * sum(x[i] & x[j] for i, j in edges))


@pytest.mark.parametrize("k", [2, 3])
def test_random_ksat(k):
    instance = generate("random_ksat", 6, k=k, seed=5)
    clauses = instance.data["clauses"]
    assert len(clauses) == 26
    # A literal (v, negated) is true when x[v] differs from negated.
    check(instance, lambda x: sum(all(x[v] == neg for v, neg in c) for c in clauses))


def test_random_ksat_satisfiable():
    assert generate("random_ksat", 8, satisfiable=True).optimum == 0


def test_number_partitioning():
    instance = generate("number_partitioning", 9, seed=1)
    a = np.array(instance.data["numbers"])
    assert instance.data["bits"] == 9
    assert a.min() >= 1
    assert a.max() <= 2**9
    check(instance, lambda x: float(np.sum(a * (1 - 2 * x))) ** 2)
    # Eq. (14) of Mertens
    assert instance.data["critical_kappa"] == pytest.approx(
        1 - np.log(np.pi * 9 / 6) / (18 * np.log(2))
    )


def test_number_partitioning_refuses_inexact_numbers():
    with pytest.raises(ValueError, match="precision"):
        generate("number_partitioning", 24, kappa=1.2)


def test_market_split():
    instance = generate("market_split", 10, seed=2)
    a, b = instance.data["A"], instance.data["b"]
    assert a.shape == (2, 10)
    assert a.min() >= 0
    assert a.max() < 100
    np.testing.assert_array_equal(b, a.sum(axis=1) // 2)
    check(instance, lambda x: float(np.sum((b - a @ x) ** 2)))
    assert instance.optimum == 0


# Optimal energies from Packebusch and Mertens, arXiv:1512.02475v2, Table 1.
@pytest.mark.parametrize(
    ("n", "energy"),
    [(3, 1), (4, 2), (5, 2), (6, 7), (7, 3), (8, 8), (9, 12), (10, 13), (11, 5)]
    + [(12, 10), (13, 6), (14, 19)],
)
def test_labs_published_optima(n, energy):
    assert generate("labs", n).optimum == energy


def test_labs_definition():
    def energy(x):
        s = 1 - 2 * x
        return sum(int(s[:-k] @ s[k:]) ** 2 for k in range(1, len(s)))

    check(generate("labs", 8), energy)


def test_xorsat_has_one_solution():
    instance = generate("xorsat_3regular", 10, seed=1)
    equations, parity = instance.data["equations"], instance.data["parity"]
    assert list(np.bincount(equations.ravel())) == [3] * 10
    check(instance, lambda x: float(np.sum(x[equations].sum(axis=1) % 2 != parity)))
    assert instance.optimum == 0
    assert np.sum(instance.cost.diagonal() == 0) == 1
    assert instance.value(instance.planted) == 0


def test_wishart_planted_answer_is_optimal():
    instance = generate("wishart", 12, seed=7)
    w = instance.data["W"]
    assert w.shape == (12, round(1.63 + 0.073 * 12))
    np.testing.assert_allclose(w.T @ (1 - 2 * instance.planted), 0, atol=1e-12)
    ground = -np.trace(w @ w.T) / 24
    assert instance.value(instance.planted) == pytest.approx(ground)
    assert instance.optimum == pytest.approx(ground)


def test_portfolio_optimum_keeps_budget():
    for seed in range(5):
        instance = generate("portfolio", 8, budget=3, seed=seed)
        x = answers(8)[np.argmin(instance.cost.diagonal())]
        assert x.sum() == 3
        mu, cov = instance.data["returns"], instance.data["covariance"]
        best = min(y @ cov @ y - mu @ y for y in answers(8) if y.sum() == 3)
        assert instance.optimum == pytest.approx(best)


@pytest.mark.parametrize(
    ("family", "n", "options"),
    [
        ("maxcut_regular", 7, {}),
        ("sherrington_kirkpatrick", 4, {"couplings": "other"}),
        ("maximum_independent_set", 4, {"degree": 9}),
        ("random_ksat", 2, {}),
        ("portfolio", 4, {"budget": 4}),
        ("labs", 2, {}),
        ("unknown", 4, {}),
    ],
)
def test_bad_settings(family, n, options):
    with pytest.raises(ValueError, match=r"."):
        generate(family, n, **options)


def test_list_families():
    table = list_families()
    assert list(table.index) == list(FAMILIES)
    assert set(table.evidence) <= {"barrier", "empirical", "worst-case", "control"}


def test_measure_against_slow_version():
    cost = generate("maxcut_regular", 8, weighted=True, seed=3).cost
    values = cost.diagonal()

    def descend(x):
        while True:
            best = min((x ^ (1 << q) for q in range(8)), key=lambda y: values[y])
            if values[best] >= values[x] - 1e-12:
                return x
            x = best

    ends = [descend(x) for x in range(256)]
    result = measure(cost)
    optimum = values.min()
    levels = np.unique(np.round(values, 9))
    assert result["optimum"] == optimum
    assert result["optimal_answers"] == np.sum(np.isclose(values, optimum))
    assert result["gap"] == pytest.approx(levels[1] - levels[0])
    p = np.mean([np.isclose(values[e], optimum) for e in ends])
    assert result["descent_probability"] == pytest.approx(p)
    assert result["tts99"] == pytest.approx(max(1, np.log(0.01) / np.log(1 - p)))
    stuck = {e for e in ends if not np.isclose(values[e], optimum)}
    assert result["local_minima"] == len(stuck)


@pytest.mark.parametrize("family", ["maxcut_regular", "wishart", "portfolio"])
def test_annealing_gap_against_full_matrix(family):
    """The gap equals the one from the full matrix, restricted by hand."""
    cost = generate(family, 6, seed=1).normalized()
    n = 6
    mixer = -PauliSum([("I" * q + "X" + "I" * (n - q - 1), 1.0) for q in range(n)])
    basis = np.eye(2**n)
    values = cost.diagonal()
    if np.allclose(values, values[::-1]):
        basis = (basis + basis[::-1])[:, : 2 ** (n - 1)] / np.sqrt(2)
    ground = np.sum(np.isclose((values[: basis.shape[1]]), values.min()))
    gaps = []
    for s in np.linspace(0, 1, 11):
        h = (1 - s) * mixer.matrix().real + s * np.diag(values)
        levels = np.linalg.eigvalsh(basis.T @ h @ basis)
        gaps.append(levels[ground] - levels[0])
    assert annealing_gap(cost, points=11) == pytest.approx(min(gaps))


def test_annealing_gap_sparse_solver():
    """Above 512 states a sparse solver is used; compare it with the dense one."""
    cost = generate("wishart", 11, seed=0).cost
    largest = max(abs(c) for _, c in cost)
    values = cost.diagonal()[:1024] / largest
    index = np.arange(1024)
    mixer = np.zeros((1024, 1024))
    for flip in [1 << q for q in range(10)] + [1023]:
        mixer[index, index ^ flip] -= 1
    ground = np.sum(np.isclose(values, values.min()))
    gaps = []
    for s in (0.0, 0.5, 1.0):
        levels = np.linalg.eigvalsh((1 - s) * mixer + s * np.diag(values))
        gaps.append(levels[ground] - levels[0])
    assert annealing_gap(cost, points=3) == pytest.approx(min(gaps))


def test_annealing_gap_refuses_large_and_constant():
    with pytest.raises(ValueError, match="at most"):
        annealing_gap(maxcut([(0, 15)]))
    with pytest.raises(ValueError, match="constant"):
        annealing_gap(PauliSum([("II", 1.0)]))


def test_hardest_keeps_the_hardest():
    kept = hardest("maxcut_regular", 8, trials=10, keep=2, weighted=True)
    all_scores = sorted(
        measure(generate("maxcut_regular", 8, weighted=True, seed=k).cost)["tts99"]
        for k in range(10)
    )
    assert [measure(i.cost)["tts99"] for i in kept] == all_scores[::-1][:2]
    with pytest.raises(ValueError, match="key"):
        hardest("labs", 6, key="size")


def test_instances_load_without_jax():
    import subprocess
    import sys

    code = (
        "import sys, qcml.instances, qcml.hardness;"
        "assert not {'jax', 'pennylane', 'torch'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_measure_keeps_close_levels_of_large_costs():
    """Squared differences reach 1e12 here, and levels 0 and 4 must stay apart."""
    instance = generate("number_partitioning", 18, seed=0)
    a = instance.data["numbers"]
    sums = np.zeros(1, dtype=np.int64)
    for number in a:
        sums = np.concatenate([sums + number, sums - number])
    squares = sums**2
    result = measure(instance.cost)
    assert result["optimum"] == squares.min()
    assert result["optimal_answers"] == np.sum(squares == squares.min())
    levels = np.unique(squares)
    assert result["gap"] == levels[1] - levels[0]


def test_annealing_gap_converges_on_crowded_levels():
    # With SciPy's default Lanczos basis this raised ArpackNoConvergence.
    gap = annealing_gap(generate("labs", 12).normalized())
    assert gap == pytest.approx(0.31001022, abs=1e-6)


def test_simulated_annealing_finds_optima_and_is_reproducible():
    cost = generate("maxcut_regular", 10).cost
    result = simulated_annealing(cost, sweeps=50, runs=200)
    assert result == simulated_annealing(cost, sweeps=50, runs=200)
    assert result["success_probability"] > 0.9
    assert result["tts99"] >= 50


def test_simulated_annealing_without_sweeps_to_help():
    # one optimum among 2**10 answers: one short run rarely sees it
    cost = generate("xorsat_3regular", 10).cost
    short = simulated_annealing(cost, sweeps=1, runs=2000)
    long = simulated_annealing(cost, sweeps=200, runs=2000)
    assert short["success_probability"] < long["success_probability"]
    constant = simulated_annealing(PauliSum([("III", 2.0)], 3), sweeps=4)
    assert constant == {"success_probability": 1.0, "tts99": 4.0}
    with pytest.raises(ValueError, match="at least 1"):
        simulated_annealing(cost, sweeps=0)


@pytest.mark.parametrize(
    ("family", "key", "message"),
    [
        ("number_partitioning", "tts99", "did not predict"),
        ("xorsat_3regular", "random_probability", "not ranked"),
    ],
)
def test_hardest_warns_when_the_score_says_little(family, key, message):
    with pytest.warns(UserWarning, match=message):
        hardest(family, 8, trials=4, key=key)


def test_knapsack_optimum_is_the_best_packing():
    instance = generate("knapsack", 9, seed=3)
    weights, values = instance.data["weights"], instance.data["values"]
    best = max(
        values @ x
        for x in product((0, 1), repeat=len(weights))
        if weights @ x <= instance.data["capacity"]
    )
    assert instance.optimum == pytest.approx(-best)


@pytest.mark.parametrize("n_qubits", [4, 9, 16])
def test_traveling_salesman_optimum_is_the_shortest_trip(n_qubits):
    instance = generate("traveling_salesman", n_qubits, seed=1)
    distance = instance.data["distance"]
    shortest = min(
        sum(distance[a, b] for a, b in zip((0, *order), (*order, 0), strict=True))
        for order in permutations(range(1, len(distance)))
    )
    assert instance.optimum == pytest.approx(shortest)


@pytest.mark.parametrize(
    ("family", "n_qubits"), [("knapsack", 5), ("traveling_salesman", 8)]
)
def test_extra_qubit_families_refuse_sizes(family, n_qubits):
    with pytest.raises(ValueError, match="n_qubits"):
        generate(family, n_qubits)


def test_hardest_by_simulated_annealing():
    chosen = hardest(
        "maximum_independent_set", 12, trials=6, keep=6, key="simulated_annealing"
    )
    sweeps = [simulated_annealing(i.cost)["tts99"] for i in chosen]
    assert sweeps == sorted(sweeps, reverse=True)
    assert sweeps[0] > sweeps[-1]
