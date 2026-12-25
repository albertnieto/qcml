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

"""Born machine, checked against Liu and Wang, arXiv:1804.04168."""

import numpy as np
import pytest
from sklearn.base import clone

from qcml.algorithms.born_machine import (
    QuantumCircuitBornMachine,
    born_circuit,
    chow_liu_tree,
    mmd_gradient,
    mmd_kernel,
    mmd_loss,
)
from qcml.backends import get_backend

BANDWIDTHS = (0.5, 1.0, 2.0, 4.0)


def bit_strings(n):
    return (np.arange(2**n)[:, None] >> np.arange(n - 1, -1, -1)) & 1


def bars_and_stripes(side):
    """All images of ``side x side`` pixels with only bars or only stripes."""
    rows = bit_strings(side)
    images = [np.repeat(r[:, None], side, axis=1).ravel() for r in rows]
    images += [np.repeat(r[None, :], side, axis=0).ravel() for r in rows]
    return np.unique(images, axis=0)


def test_dataset_of_the_paper_has_14_patterns():
    assert len(bars_and_stripes(3)) == 14


@pytest.mark.parametrize(("n", "depth"), [(2, 1), (4, 3), (9, 10)])
def test_circuit_has_the_parameter_count_of_the_paper(n, depth):
    pairs = [(q, q + 1) for q in range(n - 1)]
    circuit = born_circuit(n, depth, pairs)
    assert circuit.n_params == (3 * depth + 1) * n
    assert sum(gate[0] == "cx" for gate in circuit.gates) == depth * (n - 1)


def test_kernel_is_the_average_of_gaussians():
    kernel = mmd_kernel(3, BANDWIDTHS)
    bits = bit_strings(3)
    for i, x in enumerate(bits):
        for j, y in enumerate(bits):
            squared = np.sum((x - y) ** 2)
            expected = np.mean([np.exp(-squared / (2 * s)) for s in BANDWIDTHS])
            assert kernel[i, j] == pytest.approx(expected)


def test_loss_is_equation_1():
    rng = np.random.default_rng(0)
    p, q = rng.dirichlet(np.ones(8)), rng.dirichlet(np.ones(8))
    k = mmd_kernel(3, BANDWIDTHS)
    expectations = p @ k @ p - 2 * p @ k @ q + q @ k @ q
    assert mmd_loss(p, q, k) == pytest.approx(expectations)
    assert mmd_loss(p, p, k) == pytest.approx(0, abs=1e-15)


def test_gradient_of_equation_2_matches_finite_differences():
    circuit = born_circuit(3, 2, [(0, 1), (2, 1)])
    rng = np.random.default_rng(1)
    params = rng.uniform(0, 2 * np.pi, circuit.n_params)
    target = rng.dirichlet(np.ones(8))
    kernel = mmd_kernel(3, BANDWIDTHS)
    backend = get_backend("pennylane")

    def loss(values):
        return mmd_loss(backend.probabilities(circuit, values), target, kernel)

    value, gradient = mmd_gradient(backend, circuit, params, target, kernel)
    steps = np.eye(len(params)) * 1e-5
    numeric = [(loss(params + s) - loss(params - s)) / 2e-5 for s in steps]
    assert value == pytest.approx(loss(params))
    np.testing.assert_allclose(gradient, numeric, atol=1e-8)


def test_chow_liu_tree_finds_the_chain_of_a_markov_chain():
    rng = np.random.default_rng(2)
    x = np.zeros((4000, 4), dtype=int)
    x[:, 2] = rng.integers(0, 2, len(x))
    # the chain 2 - 0 - 3 - 1: each bit copies the one before, sometimes flipped
    for child, parent in [(0, 2), (3, 0), (1, 3)]:
        x[:, child] = x[:, parent] ^ (rng.random(len(x)) < 0.1)
    edges = {frozenset(pair) for pair in chow_liu_tree(x)}
    assert edges == {frozenset(p) for p in [(2, 0), (0, 3), (3, 1)]}


def test_chow_liu_tree_is_connected_without_any_correlation():
    edges = chow_liu_tree(bit_strings(4))
    reached = {0}
    for _ in range(4):
        reached |= {q for pair in edges if reached & set(pair) for q in pair}
    assert len(edges) == 3
    assert reached == {0, 1, 2, 3}


def test_learns_bars_and_stripes():
    data = bars_and_stripes(2)
    model = QuantumCircuitBornMachine(depth=4, max_iterations=300).fit(data)
    valid = {tuple(row) for row in data}
    probabilities = model.probabilities()
    inside = sum(
        p
        for p, bits in zip(probabilities, bit_strings(4), strict=True)
        if tuple(bits) in valid
    )
    assert model.loss_history_[-1] < 1e-4
    assert inside > 0.95
    assert probabilities.sum() == pytest.approx(1)


def test_samples_follow_the_probabilities():
    model = QuantumCircuitBornMachine(depth=2, max_iterations=20).fit(
        bars_and_stripes(2)
    )
    samples = model.sample(20000, random_state=3)
    assert samples.shape == (20000, 4)
    counts = np.bincount(samples @ [8, 4, 2, 1], minlength=16) / len(samples)
    np.testing.assert_allclose(counts, model.probabilities(), atol=0.015)


def test_adam_learns_from_a_finite_number_of_samples():
    model = QuantumCircuitBornMachine(
        depth=3, optimizer="adam", shots=2000, max_iterations=80
    ).fit(bars_and_stripes(2))
    assert model.loss_history_[-1] < 0.1 * model.loss_history_[0]


def test_same_seed_gives_the_same_model():
    def fit():
        model = QuantumCircuitBornMachine(
            depth=2, optimizer="adam", shots=100, max_iterations=5, random_state=4
        )
        return model.fit(bars_and_stripes(2)).params_

    np.testing.assert_array_equal(fit(), fit())


def test_follows_the_scikit_learn_rules():
    model = QuantumCircuitBornMachine(depth=2, bandwidths=(1.0,))
    assert clone(model).get_params() == model.get_params()


@pytest.mark.parametrize(
    ("settings", "data", "message"),
    [
        ({}, [[0, 2], [1, 0]], "0 or 1"),
        ({}, [0, 1, 1], "2-D"),
        ({"bandwidths": ()}, [[0, 1]], "bandwidth"),
        ({"bandwidths": (0.0,)}, [[0, 1]], "bandwidth"),
        ({"depth": -1}, [[0, 1]], "depth"),
        ({"optimizer": "sgd"}, [[0, 1]], "optimizer"),
        ({"shots": 0, "optimizer": "adam"}, [[0, 1]], "shots"),
        ({"shots": 10}, [[0, 1]], "adam"),
        ({"pairs": [(0, 0)]}, [[0, 1]], "pair"),
    ],
)
def test_refuses_wrong_input(settings, data, message):
    with pytest.raises(ValueError, match=message):
        QuantumCircuitBornMachine(**settings).fit(data)
