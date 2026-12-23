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
"""Sums and products of kernels, and the median heuristic."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.metrics import pairwise
from sklearn.svm import SVC

from qcml.kernels import (
    iqp_embedding_kernel,
    linear_kernel,
    median_gamma,
    product_kernel,
    rbf_kernel,
    sum_kernel,
)
from qcml.models.classical.svc import SVCCustom
from qcml.utils.kernel import compute_gram_matrix


@pytest.fixture
def data(rng):
    X = rng.normal(size=(12, 3))
    return X, np.where(X[:, 0] + X[:, 1] > 0, 1, -1)


def test_sum_and_product_of_classical_kernels(data):
    X, _ = data
    Z = X[:5] + 0.3
    A = pairwise.rbf_kernel(X, Z, gamma=0.4)
    B = pairwise.linear_kernel(X, Z)
    total = sum_kernel((rbf_kernel, {"gamma": 0.4}), linear_kernel, weights=[2.0, 0.5])
    both = product_kernel((rbf_kernel, {"gamma": 0.4}), linear_kernel)
    np.testing.assert_allclose(total.gram_matrix(X, Z), 2 * A + 0.5 * B)
    np.testing.assert_allclose(both.gram_matrix(X, Z), A * B)
    np.testing.assert_allclose(compute_gram_matrix(X, Z, total), 2 * A + 0.5 * B)
    assert total(X[1], Z[2]) == pytest.approx(2 * A[1, 2] + 0.5 * B[1, 2])


def test_a_quantum_and_a_classical_part(data):
    X, _ = data
    kernel = product_kernel((iqp_embedding_kernel, {"repeats": 1}), rbf_kernel)
    quantum = np.asarray(iqp_embedding_kernel.gram_matrix(X, X, repeats=1))
    expected = quantum * pairwise.rbf_kernel(X, X)
    K = kernel.gram_matrix(X, X)
    np.testing.assert_allclose(K, expected, atol=1e-6)
    np.testing.assert_allclose(np.diag(K), 1.0, atol=1e-6)
    assert np.linalg.eigvalsh(K).min() > -1e-6
    assert float(kernel(X[0], X[1])) == pytest.approx(K[0, 1], abs=1e-6)


@pytest.mark.parametrize(
    ("kernels", "weights", "message"),
    [
        ([], None, "at least one"),
        ([3], None, "must be a kernel"),
        ([linear_kernel], [-1.0], ">= 0"),
        ([linear_kernel], [1, 2], "one number"),
    ],
)
def test_bad_combinations_are_refused(kernels, weights, message):
    with pytest.raises(ValueError, match=message):
        sum_kernel(*kernels, weights=weights)


def test_a_combined_kernel_works_in_a_model(data):
    X, y = data
    kernel = sum_kernel((rbf_kernel, {"gamma": 0.4}), linear_kernel)
    model = clone(SVCCustom(kernel=kernel)).fit(X, y)
    again = pickle.loads(pickle.dumps(model))
    K = pairwise.rbf_kernel(X, X, gamma=0.4) + X @ X.T
    expected = SVC(kernel="precomputed").fit(K, y).decision_function(K)
    np.testing.assert_allclose(again.decision_function(X), expected)


@pytest.mark.parametrize("metric", ["sqeuclidean", "manhattan"])
def test_median_gamma_matches_a_direct_calculation(data, metric):
    X, _ = data
    power = 2 if metric == "sqeuclidean" else 1
    pairs = [(i, j) for i in range(len(X)) for j in range(i)]
    distances = [np.sum(np.abs(X[i] - X[j]) ** power) for i, j in pairs]
    assert median_gamma(X, metric) == pytest.approx(1 / np.median(distances))
    per_feature = median_gamma(X, metric, per_feature=True)
    for f in range(3):
        single = [np.abs(X[i, f] - X[j, f]) ** power for i, j in pairs]
        assert per_feature[f] == pytest.approx(1 / (3 * np.median(single)))


def test_median_gamma_with_equal_values():
    bits = np.array([[0.0, 5.0], [0.0, 5.0], [0.0, 5.0], [1.0, 5.0]])
    assert median_gamma(bits) == 2.0  # median 0, so the mean 0.5 is used
    np.testing.assert_allclose(median_gamma(bits, per_feature=True), [1.0, 0.0])
    assert median_gamma(np.ones((4, 2))) == 1.0
    assert median_gamma(np.ones((4, 2)) * np.arange(4)[:, None], max_samples=3) > 0
    with pytest.raises(ValueError, match="metric"):
        median_gamma(bits, "cosine")
    with pytest.raises(ValueError, match="finite"):
        median_gamma([[np.nan], [1.0]])


def test_svc_with_median_or_one_gamma_per_feature(data):
    X, y = data
    model = SVCCustom(kernel="rbf", gamma="median").fit(X, y)
    assert model.kernel_args_["gamma"] == median_gamma(X)
    model = SVCCustom(kernel="laplacian", gamma="median").fit(X, y)
    assert model.kernel_args_["gamma"] == median_gamma(X, "manhattan")
    gamma = np.array([0.5, 2.0, 0.0])
    model = SVCCustom(kernel="rbf", gamma=gamma).fit(X, y)
    K = pairwise.rbf_kernel(X * np.sqrt(gamma), X * np.sqrt(gamma), gamma=1.0)
    expected = SVC(kernel="precomputed").fit(K, y).decision_function(K)
    np.testing.assert_allclose(model.decision_function(X), expected)
    assert clone(model).gamma is not None
    with pytest.raises(ValueError, match="one gamma"):
        SVCCustom(kernel="sigmoid", gamma=gamma).fit(X, y)
    with pytest.raises(ValueError, match="not available"):
        SVCCustom(kernel="sigmoid", gamma="median").fit(X, y)
