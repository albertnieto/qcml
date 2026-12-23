# Copyright 2024 Albert Nieto

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Tests for the synthetic dataset generators in ``qcml.data``."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from sklearn.utils import Bunch

from qcml.bench import run_benchmark
from qcml.data import (
    generate_8blobs,
    generate_bars_and_stripes,
    generate_checkerboard,
    generate_hidden_manifold_model,
    generate_hyperplanes_parity,
    generate_ising,
    generate_linearly_separable,
    generate_spin_blobs,
    generate_spirals,
    generate_two_curves,
    generate_xor,
    list_datasets,
    load_breast_cancer,
    load_fashion_mnist,
    load_iris,
    load_openml,
)
from qcml.data.registry import REGISTRY, REGRESSION_REGISTRY

GENERATORS = {
    "two_curves": (generate_two_curves, (20, 3, 3, 0.1, 0.01)),
    "hidden_manifold": (generate_hidden_manifold_model, (20, 4, 3)),
    "hyperplanes": (generate_hyperplanes_parity, (20, 4, 2, 3)),
    "linearly_separable": (generate_linearly_separable, (20, 3, 0.1)),
    "bars_and_stripes": (generate_bars_and_stripes, (20, 4, 4, 0.1)),
}


@pytest.mark.parametrize("name", GENERATORS)
def test_generators_return_arrays_with_labels_minus_one_and_one(name):
    func, args = GENERATORS[name]
    X, y = func(*args, random_state=0)
    assert isinstance(X, np.ndarray)
    assert isinstance(y, np.ndarray)
    assert len(X) == len(y) == 20
    assert set(np.unique(y).tolist()) <= {-1, 1}


@pytest.mark.parametrize("name", GENERATORS)
def test_random_state_makes_generators_reproducible(name):
    func, args = GENERATORS[name]
    X1, y1 = func(*args, random_state=1)
    X2, y2 = func(*args, random_state=1)
    X3, _ = func(*args, random_state=2)
    np.testing.assert_array_equal(X1, X2)
    np.testing.assert_array_equal(y1, y2)
    assert not np.array_equal(X1, X3)


@pytest.mark.parametrize("name", GENERATORS)
def test_without_random_state_the_global_seed_is_used(name):
    func, args = GENERATORS[name]
    np.random.seed(7)
    X1, _ = func(*args)
    np.random.seed(7)
    X2, _ = func(*args)
    np.testing.assert_array_equal(X1, X2)


@pytest.mark.parametrize("name", ["two_curves", "hidden_manifold", "hyperplanes"])
def test_balanced_generators_have_equal_classes(name):
    func, args = GENERATORS[name]
    _, y = func(*args, random_state=0)
    assert (y == 1).sum() == (y == -1).sum() == 10


def test_linearly_separable_respects_the_margin():
    X, y = generate_linearly_separable(200, 4, margin=0.3, random_state=0)
    projection = X.sum(axis=1)
    assert np.all(np.abs(projection) > 0.3)
    np.testing.assert_array_equal(y, np.where(projection > 0, -1, 1))


def test_impossible_requests_raise_value_error():
    with pytest.raises(ValueError, match="even"):
        generate_hidden_manifold_model(21, 4, 3)
    with pytest.raises(ValueError, match="margin"):
        generate_linearly_separable(50, 2, margin=1.9, random_state=0)


@pytest.mark.parametrize("name", REGISTRY)
def test_every_registered_dataset_matches_its_description(name):
    info = REGISTRY[name]
    X, y = info.generator(n_samples=400, random_state=0, **info.defaults)
    X2, y2 = info.generator(n_samples=400, random_state=0, **info.defaults)
    np.testing.assert_array_equal(X, X2)
    np.testing.assert_array_equal(y, y2)
    n = 400 if info.size is None else min(400, info.size)
    assert X.shape == (n, info.n_features)
    assert np.isfinite(X).all()
    expected = [-1, 1] if info.n_classes == 2 else list(range(info.n_classes))
    assert np.unique(y).tolist() == expected
    assert not np.array_equal(
        X, info.generator(400, random_state=1, **info.defaults)[0]
    )


def test_every_registered_dataset_runs_in_the_benchmark():
    results = run_benchmark(["SVC"], list(REGISTRY), seeds=[0], n_samples=60, cv=2)
    assert (results["error"] == "").all(), results[["dataset", "error"]]
    assert list(list_datasets()["name"]) == list(REGISTRY)


def test_labelling_rules():
    X, y = generate_xor(200, n_features=3, random_state=0)
    np.testing.assert_array_equal(y, np.sign(X.prod(axis=1)))
    X, y = generate_checkerboard(200, n_squares=4, random_state=0)
    squares = np.floor((X + 1) * 2).sum(axis=1)
    np.testing.assert_array_equal(y, np.where(squares % 2 == 0, -1, 1))
    X, y = generate_spirals(200, turns=2.0, noise=0.0, random_state=0)
    radius = np.linalg.norm(X, axis=1)
    angle = 2 * np.pi * 2.0 * radius + np.where(y == 1, np.pi, 0.0)
    np.testing.assert_allclose(X[:, 0], radius * np.cos(angle), atol=1e-12)


@pytest.mark.parametrize(("height", "width"), [(3, 6), (6, 3)])
def test_bars_and_stripes_images_need_not_be_square(height, width):
    X, y = generate_bars_and_stripes(200, height, width, 0.0, random_state=0)
    assert X.shape == (200, 1, height, width)
    for image, label in zip(X[:, 0], y, strict=True):
        axis = 1 if label == -1 else 0  # bars: rows constant; stripes: columns
        assert (image.max(axis=axis) == image.min(axis=axis)).all()


def test_spin_blobs():
    X, y = generate_8blobs(500, p=0.0, random_state=0)
    assert np.unique(X, axis=0).shape == (8, 16)
    assert np.unique(np.column_stack([X, y]), axis=0).shape == (8, 17)
    peaks = [[1, 1, 1, 1], [-1, -1, -1, -1]]
    X, y = generate_spin_blobs(4000, 4, 2, p=0.2, peak_spins=peaks, random_state=0)
    # each bit differs from its peak with probability p
    assert np.mean((y == -1)[:, None] != X) == pytest.approx(0.2, abs=0.02)
    with pytest.raises(ValueError, match="different peaks"):
        generate_spin_blobs(5, 2, 5)
    with pytest.raises(ValueError, match="shape"):
        generate_spin_blobs(5, 3, 2, peak_spins=peaks)


@pytest.mark.parametrize("T", [1.0, 1e6])
def test_ising_samples_follow_the_exact_distribution(T):
    J = np.array([[0.0, 1.0, -0.5], [0.0, 0.0, 0.3], [0.2, 0.0, 0.0]])
    b = np.array([0.4, -0.2, 0.0])
    states = np.array(list(itertools.product([-1, 1], repeat=3)))
    symmetric = (J + J.T) / 2
    energy = -0.5 * np.einsum("ni,ij,nj->n", states, symmetric, states) - states @ b
    exact = np.exp(-energy / T)
    exact /= exact.sum()
    X, y = generate_ising(20000, J, b, T, n_warmup=100, thinning=2, random_state=0)
    assert y is None
    index = X @ np.array([4, 2, 1])
    observed = np.bincount(index, minlength=8) / len(X)
    np.testing.assert_allclose(observed, exact, atol=0.01)


def test_ising_checks_its_input():
    with pytest.raises(ValueError, match="positive"):
        generate_ising(5, np.zeros((2, 2)), np.zeros(2), T=0)
    with pytest.raises(ValueError, match="J must be"):
        generate_ising(5, np.zeros((3, 3)), np.zeros(2), T=1)


@pytest.mark.parametrize("name", REGRESSION_REGISTRY)
def test_every_regression_dataset(name):
    info = REGRESSION_REGISTRY[name]
    X, y = info.generator(n_samples=200, random_state=0, **info.defaults)
    again = info.generator(n_samples=200, random_state=0, **info.defaults)
    np.testing.assert_array_equal(X, again[0])
    np.testing.assert_array_equal(y, again[1])
    assert X.shape == (200, info.n_features)
    assert y.shape == (200,)
    assert np.isfinite(y).all()
    assert len(np.unique(y)) > 20


def test_regression_datasets_run_by_name():
    results = run_benchmark(
        ["Ridge"], list(REGRESSION_REGISTRY), seeds=[0], cv=2, task="regression"
    )
    assert (results["error"] == "").all(), results[["dataset", "error"]]
    assert results.set_index("dataset").loc["linear", "test_score"] > 0.99
    names = list_datasets("regression")["name"]
    assert list(names) == list(REGRESSION_REGISTRY)
    with pytest.raises(ValueError, match="task must be"):
        list_datasets("ranking")


def test_a_sample_of_a_real_dataset_keeps_the_classes_and_the_rows():
    full_X, full_y = load_breast_cancer(random_state=0)
    X, y = load_breast_cancer(100, random_state=1)
    assert full_X.shape == (569, 30)
    assert np.sum(full_y == -1) == 212  # malignant
    assert np.sum(y == -1) in (37, 38)  # 212 / 569 of 100
    rows = {tuple(row): label for row, label in zip(full_X, full_y, strict=True)}
    assert all(rows[tuple(row)] == label for row, label in zip(X, y, strict=True))
    assert len(load_iris(1000, random_state=0)[1]) == 150


def _fake_openml(monkeypatch, data, target):
    seen = {}

    def fetch(**kwargs):
        seen.update(kwargs)
        return Bunch(data=np.asarray(data, dtype=object), target=np.asarray(target))

    monkeypatch.setattr("sklearn.datasets.fetch_openml", fetch)
    return seen


def test_load_openml(monkeypatch):
    seen = _fake_openml(monkeypatch, [[1, 2], [3, 4], [5, 6]], ["b", "a", "b"])
    X, y = load_openml("toy", random_state=0, version=3)
    assert (seen["name"], seen["version"], seen["as_frame"]) == ("toy", 3, False)
    assert X.dtype == float
    order = np.argsort(X[:, 0])
    np.testing.assert_array_equal(y[order], [1, -1, 1])  # "a" is -1, "b" is 1
    load_openml(61)
    assert seen["data_id"] == 61
    load_fashion_mnist()
    assert (seen["name"], seen["version"]) == ("Fashion-MNIST", 1)


@pytest.mark.parametrize(
    ("data", "target", "message"),
    [
        ([["red", 1], ["blue", 2]], ["a", "b"], "not numbers"),
        ([[np.nan, 1], [1, 2]], ["a", "b"], "missing"),
        ([[0, 1], [1, 2]], [None, "b"], "missing"),
    ],
)
def test_load_openml_refuses_data_it_would_get_wrong(
    monkeypatch, data, target, message
):
    _fake_openml(monkeypatch, data, target)
    with pytest.raises(ValueError, match=message):
        load_openml("toy")
