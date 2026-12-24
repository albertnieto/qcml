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
"""Kernel regression, Gaussian processes, learned weights and matrix repair."""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import pairwise
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVR

from qcml.kernels import (
    KernelConcentrationWarning,
    center_gram,
    check_gram,
    iqp_embedding_kernel,
    kernel_concentration,
    learn_kernel_weights,
    linear_kernel,
    nearest_psd,
    polynomial_kernel,
    rbf_kernel,
)
from qcml.models.classical import (
    GaussianProcessCustom,
    KernelRidgeCustom,
    MultipleKernelSVC,
    SVCCustom,
    SVRCustom,
)
from qcml.utils.kernel import compute_gram_matrix


@pytest.fixture
def data(rng):
    X = rng.normal(size=(40, 3))
    y = 5.0 + np.sin(X[:, 0]) + 0.5 * X[:, 1] + 0.05 * rng.normal(size=40)
    return X[:30], y[:30], X[30:]


def test_kernel_ridge_matches_scikit_learn(data):
    X, y, Z = data
    ours = KernelRidgeCustom(alpha=0.1, gamma=0.3, fit_intercept=False).fit(X, y)
    theirs = KernelRidge(alpha=0.1, kernel="rbf", gamma=0.3).fit(X, y)
    np.testing.assert_allclose(ours.predict(Z), theirs.predict(Z))
    centred = KernelRidgeCustom(alpha=0.1, gamma=0.3).fit(X, y)
    theirs = KernelRidge(alpha=0.1, kernel="rbf", gamma=0.3).fit(X, y - y.mean())
    np.testing.assert_allclose(centred.predict(Z), theirs.predict(Z) + y.mean())


def test_svr_matches_scikit_learn(data):
    X, y, Z = data
    ours = SVRCustom(C=3.0, epsilon=0.05, gamma="scale").fit(X, y)
    theirs = SVR(C=3.0, epsilon=0.05, gamma="scale").fit(X, y)
    np.testing.assert_allclose(ours.predict(Z), theirs.predict(Z), atol=1e-2)


def test_gaussian_process_matches_scikit_learn(data):
    X, y, Z = data
    gamma, noise, signal = 0.3, 0.05, 2.0
    ours = GaussianProcessCustom(noise=noise, signal_variance=signal, gamma=gamma)
    mean, std = ours.fit(X, y).predict(Z, return_std=True)
    kernel = ConstantKernel(signal, "fixed") * RBF(np.sqrt(0.5 / gamma), "fixed")
    theirs = GaussianProcessRegressor(kernel, alpha=noise, optimizer=None)
    theirs.fit(X, y - y.mean())
    expected_mean, expected_std = theirs.predict(Z, return_std=True)
    np.testing.assert_allclose(mean, expected_mean + y.mean())
    np.testing.assert_allclose(std, expected_std, rtol=1e-6)
    np.testing.assert_allclose(ours.predict(Z), mean)
    assert ours.log_marginal_likelihood_ == pytest.approx(
        theirs.log_marginal_likelihood_value_
    )
    for settings in ({"noise": 0.0}, {"signal_variance": -1.0}):
        with pytest.raises(ValueError, match="positive"):
            GaussianProcessCustom(**settings).fit(X, y)


@pytest.mark.parametrize(
    "model",
    [KernelRidgeCustom(), SVRCustom(), GaussianProcessCustom()],
    ids=lambda m: type(m).__name__,
)
def test_regressors_with_a_quantum_kernel(data, model):
    X, y, Z = data
    model = clone(model).set_params(kernel=iqp_embedding_kernel).fit(X[:, :2], y)
    again = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(again.predict(Z[:, :2]), model.predict(Z[:, :2]))
    with pytest.raises(ValueError, match="features"):
        model.predict(Z)


def _alignment(K, y):
    H = np.eye(len(y)) - 1.0 / len(y)
    Kc, T = H @ K @ H, H @ np.outer(y, y) @ H
    return np.sum(Kc * T) / (np.linalg.norm(Kc) * np.linalg.norm(T))


def test_alignf_is_the_best_combination(rng):
    X = rng.normal(size=(40, 2))
    y = np.where(X[:, 0] * X[:, 1] > 0, 1.0, -1.0)
    kernels = [linear_kernel, (rbf_kernel, {"gamma": 1.0}), polynomial_kernel]
    matrices = [
        pairwise.linear_kernel(X),
        pairwise.rbf_kernel(X, gamma=1.0),
        pairwise.polynomial_kernel(X, degree=3, gamma=1, coef0=1),
    ]

    def of(weights):
        return _alignment(sum(w * K for w, K in zip(weights, matrices, strict=True)), y)

    combined = learn_kernel_weights(kernels, X, y)
    best = of(combined.weights)
    assert combined.weights.sum() == pytest.approx(1.0)
    assert combined.weights.min() >= 0
    others = [*np.eye(3), *rng.dirichlet(np.ones(3), size=500)]
    assert best >= max(of(w) for w in others) - 1e-9

    single = [max(of(w), 0.0) for w in np.eye(3)]
    align = learn_kernel_weights(kernels, X, y, method="align").weights
    np.testing.assert_allclose(align, np.array(single) / np.sum(single), rtol=1e-6)
    uniform = learn_kernel_weights(kernels, X, y, method="uniform").weights
    np.testing.assert_allclose(uniform, 1 / 3)


def test_kernel_weights_for_several_classes_and_regression(rng):
    X = rng.normal(size=(30, 2))
    labels = rng.integers(3, size=30)
    renamed = np.array(["c", "a", "b"])[labels]  # names must not matter
    kernels = [linear_kernel, rbf_kernel]
    a = learn_kernel_weights(kernels, X, labels).weights
    b = learn_kernel_weights(kernels, X, renamed).weights
    np.testing.assert_allclose(a, b)
    target = X[:, 0] - X[:, 0].mean()
    combined = learn_kernel_weights(kernels, X, X[:, 0], task="regression")
    best = _alignment(combined.gram_matrix(X, X), target)
    for kernel in kernels:
        assert best >= _alignment(np.asarray(compute_gram_matrix(X, X, kernel)), target)
    for bad in ({"method": "best"}, {"task": "ranking"}):
        with pytest.raises(ValueError, match="must be"):
            learn_kernel_weights(kernels, X, labels, **bad)
    with pytest.raises(ValueError, match="two classes"):
        learn_kernel_weights(kernels, X, np.zeros(30))


def test_multiple_kernel_svc_learns_inside_fit(rng):
    X = rng.normal(size=(60, 2))
    y = np.where(X[:, 0] ** 2 + X[:, 1] ** 2 > 1.4, 1, -1)
    model = MultipleKernelSVC(kernels=[linear_kernel, rbf_kernel], C=5.0)
    assert cross_val_score(model, X, y, cv=3).mean() > 0.8
    model = clone(model).fit(X, y)
    assert model.weights_[1] > 0.9  # a circle: the linear kernel is useless
    expected = learn_kernel_weights([linear_kernel, rbf_kernel], X, y).weights
    np.testing.assert_allclose(model.weights_, expected)
    again = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(again.predict(X), model.predict(X))


INDEFINITE = np.array([[1.0, 0.9, 0.1], [0.9, 1.0, 0.9], [0.1, 0.9, 1.0]])


@pytest.mark.parametrize("method", ["clip", "flip", "shift"])
def test_nearest_psd(method):
    assert not check_gram(INDEFINITE)["positive_semidefinite"]
    repaired = nearest_psd(INDEFINITE, method)
    assert check_gram(repaired)["positive_semidefinite"]
    unit = nearest_psd(INDEFINITE, method, unit_diagonal=True)
    report = check_gram(unit)
    assert report["positive_semidefinite"]
    assert report["unit_diagonal"]
    valid = pairwise.rbf_kernel(np.arange(6.0).reshape(3, 2))
    np.testing.assert_allclose(nearest_psd(valid, method), valid, atol=1e-12)


def test_clip_is_the_closest_matrix(rng):
    closest = np.linalg.norm(nearest_psd(INDEFINITE) - INDEFINITE)
    for method in ("flip", "shift"):
        assert closest <= np.linalg.norm(nearest_psd(INDEFINITE, method) - INDEFINITE)
    for _ in range(100):
        A = rng.normal(size=(3, 3))
        assert closest <= np.linalg.norm(A @ A.T - INDEFINITE)
    with pytest.raises(ValueError, match="method"):
        nearest_psd(INDEFINITE, "drop")
    with pytest.raises(ValueError, match="square"):
        check_gram(np.ones((2, 3)))


def test_center_gram_matches_explicit_features(rng):
    X, Z = rng.normal(size=(8, 3)), rng.normal(size=(4, 3))
    mean = X.mean(axis=0)
    np.testing.assert_allclose(
        center_gram(X @ X.T), (X - mean) @ (X - mean).T, atol=1e-12
    )
    np.testing.assert_allclose(
        center_gram(Z @ X.T, X @ X.T), (Z - mean) @ (X - mean).T, atol=1e-12
    )


def test_concentration_warning(rng):
    X = rng.normal(size=(20, 3))
    y = np.where(X[:, 0] > 0, 1, -1)
    # a huge gamma makes every pair of different points look unalike
    with pytest.warns(KernelConcentrationWarning):
        SVCCustom(gamma=1e4).fit(X, y)
    with pytest.warns(KernelConcentrationWarning):
        KernelRidgeCustom(gamma=1e-9).fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error", KernelConcentrationWarning)
        SVCCustom(gamma=0.5).fit(X, y)
    # normalised first: a kernel times a constant is the same kernel
    K = pairwise.rbf_kernel(X)
    assert kernel_concentration(1e-6 * K) == pytest.approx(kernel_concentration(K))
    with pytest.raises(ValueError, match="3 x 3"):
        kernel_concentration(np.eye(2))
