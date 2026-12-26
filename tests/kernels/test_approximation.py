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
"""Approximate kernel features are compared with the exact kernels."""

from __future__ import annotations

import inspect
import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.estimator_checks import check_estimator

from qcml.kernels import (
    NystromFeatures,
    RandomFourierFeatures,
    cauchy_kernel,
    iqp_embedding_kernel,
    laplacian_kernel,
    matern_kernel,
    rbf_kernel,
    sigmoid_kernel,
)


@pytest.fixture
def X(rng):
    return rng.normal(size=(30, 3))


def _exact(kernel, A, B, **params):
    return np.asarray(kernel(A[:, None, :], B[None, :, :], **params))


@pytest.mark.parametrize(
    ("kernel", "exact", "settings"),
    [
        ("rbf", rbf_kernel, {"gamma": 0.4}),
        ("rbf", rbf_kernel, {"gamma": np.array([0.1, 0.8, 0.0])}),
        ("laplacian", laplacian_kernel, {"gamma": 0.4}),
        ("matern", matern_kernel, {"length_scale": 1.4, "nu": 0.5}),
        ("matern", matern_kernel, {"length_scale": 1.4, "nu": 2.5}),
        ("cauchy", cauchy_kernel, {"length_scale": np.array([1.0, 2.0, 0.7])}),
    ],
)
def test_random_fourier_features_approximate_the_kernel(X, kernel, exact, settings):
    features = RandomFourierFeatures(
        kernel=kernel, n_components=100_000, random_state=0, **settings
    )
    Z = features.fit_transform(X[:8])
    np.testing.assert_allclose(
        Z @ Z.T, _exact(exact, X[:8], X[:8], **settings), atol=0.02
    )


def test_random_fourier_gamma_from_the_data_and_bad_settings(X):
    model = RandomFourierFeatures(gamma="median", random_state=0).fit(X)
    assert model.transform(X).shape == (30, 100)
    for settings in (
        {"kernel": "linear"},
        {"gamma": -1.0},
        {"gamma": [1.0, 2.0]},
        {"kernel": "matern", "length_scale": 0.0},
        {"kernel": "matern", "nu": 0.0},
        {"n_components": 0},
    ):
        with pytest.raises(ValueError, match="must"):
            RandomFourierFeatures(**settings).fit(X)


def test_nystrom_with_all_points_is_exact(X):
    model = NystromFeatures(n_components=100, kernel_params={"gamma": 0.4})
    Z = model.fit_transform(X)
    np.testing.assert_allclose(Z @ Z.T, _exact(rbf_kernel, X, X, gamma=0.4), atol=1e-6)


def test_nystrom_is_exact_for_the_landmarks_and_improves_with_more(X):
    exact = _exact(rbf_kernel, X, X, gamma=0.4)
    errors = []
    for m in (3, 10, 30):
        model = NystromFeatures(
            n_components=m, kernel_params={"gamma": 0.4}, random_state=0
        ).fit(X)
        Z, L = model.transform(X), model.transform(model.landmarks_)
        K_L = _exact(rbf_kernel, X, model.landmarks_, gamma=0.4)
        np.testing.assert_allclose(Z @ L.T, K_L, atol=1e-6)
        errors.append(np.abs(Z @ Z.T - exact).max())
    assert errors[0] > errors[1] > errors[2]


def test_nystrom_with_a_quantum_kernel(X):
    A = X[:12, :2]
    Z = NystromFeatures(kernel=iqp_embedding_kernel, n_components=12).fit_transform(A)
    exact = np.asarray(iqp_embedding_kernel.gram_matrix(A, A))
    np.testing.assert_allclose(Z @ Z.T, exact, atol=1e-4)


def test_nystrom_refuses_what_is_not_a_kernel(X):
    model = NystromFeatures(kernel=sigmoid_kernel, kernel_params={"alpha": 2, "c": -3})
    with pytest.raises(ValueError, match="not"):
        model.fit(X)
    with pytest.raises(ValueError, match="at least 1"):
        NystromFeatures(n_components=0).fit(X)


@pytest.mark.parametrize(
    "features",
    [
        NystromFeatures(n_components=15, random_state=0),
        RandomFourierFeatures(n_components=15, random_state=0),
    ],
)
def test_behaves_like_a_scikit_learn_transformer(X, features):
    y = np.where(X[:, 0] > 0, 1, -1)
    with pytest.raises(NotFittedError):
        clone(features).transform(X)
    model = make_pipeline(clone(features), LinearSVC()).fit(X, y)
    again = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(again.predict(X), model.predict(X))
    with pytest.raises(ValueError, match="features"):
        model[0].transform(X[:, :2])
    np.testing.assert_array_equal(
        clone(features).fit_transform(X), clone(features).fit(X).transform(X)
    )


@pytest.mark.parametrize("features", [NystromFeatures(), RandomFourierFeatures()])
def test_passes_scikit_learns_own_checks(features):
    # scikit-learn 1.6 added on_skip, to not warn about checks it leaves out.
    quiet = "on_skip" in inspect.signature(check_estimator).parameters
    check_estimator(features, **({"on_skip": None} if quiet else {}))
