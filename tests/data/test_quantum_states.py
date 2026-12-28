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


"""Datasets from quantum papers, against independent calculations."""

from itertools import product

import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components

import qcml.data
from qcml.backends import get_backend
from qcml.circuits import Circuit
from qcml.data import (
    concentratable_entanglement,
    generate_cluster_phases,
    generate_forrelation,
    generate_graph_connectivity,
    generate_heisenberg_correlation,
    generate_ntangled,
    generate_xxz_phases,
)
from qcml.data.quantum_states import (
    _entangler,
    _exchange,
    _forrelation,
    _hardware_efficient,
    _heisenberg_ground_state,
    _product_states,
)
from qcml.operators import PauliSum


def word(n, letters):
    return "".join(letters.get(q, "I") for q in range(n))


def ground_state(terms):
    return np.linalg.eigh(PauliSum(terms).matrix())[1][:, 0]


def average(state, letters):
    n = int(np.log2(len(state)))
    operator = PauliSum([(word(n, letters), 1.0)]).matrix()
    return (state.conj() @ operator @ state).real


def cluster_terms(J, h):
    n = len(h)
    terms = [(word(n, {i: "X"}), -h[i]) for i in range(n)]
    return terms + [
        (word(n, {i - 1: "Z", i: "X", i + 1: "Z"}), -J[i]) for i in range(1, n - 1)
    ]


def test_cluster_features_are_those_of_equation_2():
    """Without disorder there is one unknown, the field, found again from <X>."""
    X, y = generate_cluster_phases(6, 6, disorder=0, random_state=1)
    rng = np.random.RandomState(1)
    for features, label in zip(X, y, strict=True):
        while True:
            rng.normal(size=6), rng.normal(size=6)
            field = 2 * (1 - rng.uniform())
            if abs(np.log(field)) > 0.2:
                break
        state = ground_state(cluster_terms(np.ones(6), np.full(6, field)))
        expected = [average(state, {i: "X"}) for i in range(6)]
        expected += [
            average(state, {i - 1: "Z", i: "X", i + 1: "Z"}) for i in range(1, 5)
        ]
        np.testing.assert_allclose(features, expected, atol=1e-8)
        assert label == (1 if field < 1 else -1)


def test_cluster_chain_is_two_ising_chains():
    """The rule for the label rests on this split; checked on the energy.

    In Majorana form ``H = i sum a_i M_ij b_j``, whose lowest energy is minus the
    sum of the singular values. ``M`` never joins an even with an odd spin.
    """
    rng = np.random.default_rng(0)
    n = 7
    J, h = rng.uniform(0.2, 2, size=(2, n))
    M = np.diag(h)
    for i in range(1, n - 1):
        M[i + 1, i - 1] = J[i]
    energy = np.linalg.eigvalsh(PauliSum(cluster_terms(J, h)).matrix())[0]
    parts = [np.linalg.svd(M[s::2, s::2], compute_uv=False).sum() for s in (0, 1)]
    assert energy == pytest.approx(-sum(parts), abs=1e-10)


def test_hidden_order_shows_in_the_string():
    """Eq. 3: ``Z X X ... X Z`` is large in the topological phase only."""
    n = 10
    string = {0: "Z", 1: "X", 3: "X", 5: "X", 7: "X", 8: "Z"}
    for field, low, high in ((0.3, 0.8, 1.0), (1.8, -0.05, 0.05)):
        state = ground_state(cluster_terms(np.ones(n), np.full(n, field)))
        assert low <= average(state, string) <= high
        assert abs(average(state, {1: "Z"})) < 1e-6  # no order in single spins


def partial_reflection(state, n, size):
    """Huang et al., Eqs. D12 and D13, around the middle of the chain."""
    left = (n - 2 * size) // 2
    tensor = state.reshape(2**left, 4**size, -1)
    rho = np.einsum("aib,ajb->ij", tensor, tensor.conj())
    mirror = [int(format(k, f"0{2 * size}b")[::-1], 2) for k in range(4**size)]
    halves = rho.reshape((2**size,) * 4)
    first, second = np.einsum("ikjk->ij", halves), np.einsum("kikj->ij", halves)
    norm = (np.trace(first @ first) + np.trace(second @ second)) / 2
    return np.trace(rho[:, mirror]).real / np.sqrt(norm.real)


@pytest.mark.parametrize("anisotropy", [0.0, 0.5, 1.0])
def test_xxz_labels_agree_with_the_invariant_of_the_paper(anisotropy):
    """+1 in the trivial and -1 in the topological phase, far from the border."""
    both, zz = _exchange(8, [(i, i + 1) for i in range(7)])
    for ratio, sign in ((0.2, 1), (5.0, -1)):
        couplings = np.where(np.arange(7) % 2 == 0, 1.0, ratio)
        state = _heisenberg_ground_state(couplings, anisotropy, both, zz)
        assert partial_reflection(state, 8, 2) * sign > 0.8


def test_heisenberg_ground_state_matches_the_pauli_sum():
    rng = np.random.default_rng(2)
    bonds = [(0, 1), (1, 2), (0, 3), (2, 3)]
    couplings, anisotropy = rng.uniform(0, 2, size=4), 0.6
    terms = [
        (word(4, {a: p, b: p}), J * (anisotropy if p == "Z" else 1))
        for J, (a, b) in zip(couplings, bonds, strict=True)
        for p in "XYZ"
    ]
    state = _heisenberg_ground_state(couplings, anisotropy, *_exchange(4, bonds))
    assert abs(state @ ground_state(terms)) == pytest.approx(1, abs=1e-10)


def test_xxz_features_are_those_of_equation_d11():
    X, y = generate_xxz_phases(5, 6, margin=0.1, random_state=4)
    rng = np.random.RandomState(4)
    labels = np.where(rng.uniform(size=5) < 0.5, -1, 1)
    np.testing.assert_array_equal(y, labels)
    for features, label in zip(X, y, strict=True):
        ratio = np.exp(label * rng.uniform(0.1, np.log(3)))
        anisotropy = rng.uniform()
        terms = [
            (
                word(6, {i: p, i + 1: p}),
                (ratio if i % 2 else 1) * (anisotropy if p == "Z" else 1),
            )
            for i in range(5)
            for p in "XYZ"
        ]
        state = ground_state(terms)
        expected = [average(state, {i: p, i + 1: p}) for p in "XZ" for i in range(5)]
        np.testing.assert_allclose(features, expected, atol=1e-8)


def test_heisenberg_correlation_matches_the_pauli_sum():
    X, y = generate_heisenberg_correlation(3, 2, 3, pair=(0, 5), random_state=0)
    bonds = [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)]
    for couplings, target in zip(X, y, strict=True):
        terms = [
            (word(6, {a: p, b: p}), J)
            for J, (a, b) in zip(couplings, bonds, strict=True)
            for p in "XYZ"
        ]
        state = ground_state(terms)
        expected = np.mean([average(state, {0: p, 5: p}) for p in "XYZ"])
        assert target == pytest.approx(expected, abs=1e-8)
    assert X.min() >= 0
    assert X.max() <= 2
    pair_only = generate_heisenberg_correlation(2, 1, 2, random_state=0)[1]
    np.testing.assert_allclose(pair_only, -1)  # two spins form a singlet


def test_graph_labels():
    X, y = generate_graph_connectivity(100, 6, random_state=0)
    for edges, label in zip(X, y, strict=True):
        adjacency = np.zeros((6, 6))
        adjacency[np.triu_indices(6, 1)] = edges
        pieces = connected_components(adjacency, directed=False)[0]
        assert (pieces == 1) == (label == 1)
    assert y.sum() == 0


def test_forrelation_is_equation_1():
    X, y = generate_forrelation(12, 3, 3, random_state=0)
    points = np.array(list(product((0, 1), repeat=3)))
    fourier = (-1.0) ** (points @ points.T)
    for sample, label in zip(X, y, strict=True):
        rows = sample.reshape(3, 3).astype(int)
        f1, f2, f3 = (
            np.where(points[:, r == 1].all(axis=1) & r.any(), -1.0, 1.0) for r in rows
        )
        phi = np.einsum("a,ab,b,bc,c->", f1, fourier, f2, fourier, f3) / 2**6
        assert _forrelation(rows) == pytest.approx(phi, abs=1e-12)
        assert phi >= 0.6 if label == 1 else abs(phi) <= 0.01
        assert 3 in rows.sum(axis=1)
    assert y.sum() == 0


def test_concentratable_entanglement_of_known_states():
    ghz = np.zeros(16)
    ghz[[0, -1]] = np.sqrt(0.5)
    w = np.zeros(8)
    w[[1, 2, 4]] = np.sqrt(1 / 3)
    assert concentratable_entanglement(ghz) == pytest.approx(1 / 2 - 1 / 16)
    # Each qubit of a W state has purity 5/9: 1 - (2 + 6 * 5/9) / 8.
    assert concentratable_entanglement(w) == pytest.approx(1 / 3)
    products = _product_states(20, 4, np.random.RandomState(0))
    np.testing.assert_allclose(np.linalg.norm(products, axis=1), 1)
    np.testing.assert_allclose(concentratable_entanglement(products), 0, atol=1e-12)


def test_generator_circuit_matches_a_backend():
    angles = np.random.default_rng(0).uniform(-3, 3, size=(2, 3, 3))
    gates = []
    for layer in angles:
        for q, (a, b, c) in enumerate(layer):
            gates += [("rz", (q,), a), ("ry", (q,), b), ("rz", (q,), c)]
        gates += [("cz", (0, 1)), ("cz", (1, 2))]
    expected = np.asarray(get_backend("pennylane").state(Circuit(3, gates)))
    start = np.eye(8, dtype=complex)[:1]
    found = _hardware_efficient(start, angles)[0]
    np.testing.assert_allclose(found, expected, atol=1e-6)


def test_ntangled_labels_follow_from_the_features():
    """For a pure state of three qubits, single qubits fix the entanglement."""
    X, y = generate_ntangled(200, random_state=0)
    purity = (1 + (X.reshape(-1, 3, 3) ** 2).sum(axis=2)) / 2
    entanglement = 1 - (2 + 2 * purity.sum(axis=1)) / 8
    target = np.where(y == 1, 0.25, 0.05)
    assert (np.abs(entanglement - target) <= 0.1 + 1e-9).all()
    assert y.sum() == 0


@pytest.mark.parametrize("target", [0.05, 0.25])
def test_trained_circuits_reach_their_target(target):
    """At least 80% of new random states; the paper reports about 90%."""
    states = _product_states(1000, 3, np.random.RandomState(7))
    values = concentratable_entanglement(
        _hardware_efficient(states, _entangler(3, target, 0.1))
    )
    assert np.mean(np.abs(values - target) <= 0.1) > 0.8


@pytest.mark.parametrize(
    "generate",
    [
        generate_cluster_phases,
        generate_xxz_phases,
        generate_ntangled,
        generate_heisenberg_correlation,
    ],
)
def test_shots_add_only_noise(generate):
    X, y = generate(8, random_state=3)
    again, _ = generate(8, random_state=3)
    np.testing.assert_array_equal(X, again)
    noisy, noisy_y = generate(1, shots=100, random_state=3)
    exact, exact_y = generate(1, random_state=3)
    assert np.abs(noisy - exact).max() < 0.6
    assert np.abs(noisy_y - exact_y).max() < 0.4
    changed = noisy_y if generate is generate_heisenberg_correlation else noisy
    reference = exact_y if generate is generate_heisenberg_correlation else exact
    assert not np.array_equal(changed, reference)


@pytest.mark.parametrize(
    ("generate", "options", "message"),
    [
        (generate_cluster_phases, {"n_spins": 3}, "n_spins"),
        (generate_cluster_phases, {"shots": 0}, "shots"),
        (generate_xxz_phases, {"n_spins": 7}, "even"),
        (generate_xxz_phases, {"max_ratio": 1.05}, "max_ratio"),
        (generate_heisenberg_correlation, {"rows": 1, "columns": 3}, "even"),
        (generate_heisenberg_correlation, {"pair": (1, 1)}, "pair"),
        (generate_graph_connectivity, {"n_nodes": 2}, "n_nodes"),
        (generate_graph_connectivity, {"edge_probability": 1}, "edge_prob"),
        (generate_forrelation, {"n_bits": 2}, "n_bits"),
        (generate_forrelation, {"n_functions": 1}, "n_functions"),
        (generate_ntangled, {"n_qubits": 5}, "n_qubits"),
        (generate_ntangled, {"targets": (0.1, 0.2)}, "targets"),
        (generate_ntangled, {"targets": (0.0, 0.9)}, "could not train"),
    ],
)
def test_wrong_input(generate, options, message):
    with pytest.raises(ValueError, match=message):
        generate(4, random_state=0, **options)


@pytest.mark.parametrize(
    "generate",
    [
        generate_cluster_phases,
        generate_xxz_phases,
        generate_heisenberg_correlation,
        generate_graph_connectivity,
        generate_ntangled,
        generate_forrelation,
    ],
)
@pytest.mark.parametrize("n_samples", [0, -1, 2.5])
def test_a_bad_number_of_samples_is_an_error(generate, n_samples):
    with pytest.raises(ValueError, match="n_samples must be a whole number"):
        generate(n_samples=n_samples, random_state=0)


@pytest.mark.parametrize(
    ("generator", "settings", "message"),
    [
        ("generate_cluster_phases", {"disorder": np.nan}, "disorder"),
        ("generate_cluster_phases", {"disorder": -1}, "disorder"),
        ("generate_cluster_phases", {"shots": 2.5}, "shots"),
        ("generate_cluster_phases", {"margin": 100}, "margin"),
        ("generate_ising_phases", {"disorder": np.nan}, "disorder"),
        ("generate_ising_phases", {"margin": 100}, "margin"),
        ("generate_xxz_phases", {"shots": 2.5}, "shots"),
        ("generate_xxz_phases", {"max_ratio": np.inf}, "max_ratio"),
        ("generate_heisenberg_correlation", {"pair": 0}, "pair"),
        ("generate_heisenberg_correlation", {"pair": (0.0, 1.0)}, "pair"),
        ("generate_heisenberg_correlation", {"rows": 2.0}, "rows"),
        ("generate_heisenberg_correlation", {"shots": 2.5}, "shots"),
        ("generate_forrelation", {"n_functions": 2.5}, "n_functions"),
        ("generate_forrelation", {"n_bits": 4.0}, "n_bits"),
        ("generate_graph_connectivity", {"n_nodes": 4.5}, "n_nodes"),
        ("generate_graph_connectivity", {"edge_probability": 1e-12}, "edge"),
        ("generate_ntangled", {"targets": (np.nan, 1)}, "targets"),
        ("generate_ntangled", {"targets": 0.2}, "targets"),
        ("generate_ntangled", {"tolerance": np.nan}, "tolerance"),
        ("generate_ntangled", {"shots": 2.5}, "shots"),
    ],
)
def test_bad_values_are_refused(generator, settings, message):
    """Issue #42: some of these never returned."""
    with pytest.raises(ValueError, match=message):
        getattr(qcml.data, generator)(4, **settings)
