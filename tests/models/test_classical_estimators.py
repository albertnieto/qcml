# Copyright 2026 Albert Nieto

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""KernelPerceptron and KernelMLPClassifier as estimators (issues #16, #17)."""

from __future__ import annotations

import functools
import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV, cross_val_score

import qcml.models as M
from qcml.kernels import rbf_kernel
from qcml.models.classical import KernelPerceptron as BaseKernelPerceptron


def _data():
    X = np.random.default_rng(0).uniform(-1, 1, (24, 4))
    return X, np.where(X[:, 0] + X[:, 1] > 0, 1, -1)


@pytest.mark.parametrize(
    "kernel", [rbf_kernel, functools.partial(rbf_kernel, gamma=0.5)]
)
def test_kernel_perceptron_takes_a_qcml_kernel_and_any_two_labels(kernel):
    X, y = _data()
    words = np.where(y == 1, "yes", "no")
    model = M.KernelPerceptron(kernel=kernel).fit(X, words)
    assert model.classes_.tolist() == ["no", "yes"]
    assert model.score(X, words) > 0.9
    copy = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(copy.predict(X), model.predict(X))


def test_kernel_perceptron_still_takes_a_jax_kernel_for_single_vectors():
    import jax.numpy as jnp

    X, y = _data()
    model = M.KernelPerceptron(kernel=lambda a, b: (jnp.dot(a, b) + 1) ** 2)
    assert model.fit(X, y).score(X, y) > 0.6


def test_square_raw_data_is_not_taken_for_a_kernel_matrix():
    X, _ = _data()
    with pytest.raises(ValueError, match="symmetric"):
        M.KernelPerceptron(kernel="precomputed").fit(X[:4], [1, -1, 1, -1])
    with pytest.raises(ValueError, match="square"):
        M.KernelPerceptron(kernel="precomputed").fit(X, _data()[1])


@pytest.mark.parametrize("model", [M.KernelPerceptron(), BaseKernelPerceptron()])
def test_kernel_perceptron_takes_raw_data_by_default(model):
    X, y = _data()
    assert model.kernel == "rbf"
    assert model.fit(X, y).score(X, y) > 0.9
    expected = clone(model).set_params(kernel=rbf_kernel).fit(X, y).predict_proba(X)
    np.testing.assert_allclose(model.predict_proba(X), expected)
    # square data is data too: no error and no kernel-matrix reading
    assert model.fit(X[:4], [1, -1, 1, -1]).n_features_in_ == 4


def test_default_kernel_warns_when_given_a_kernel_matrix():
    X, y = _data()
    K = rbf_kernel(X, X)
    with pytest.warns(UserWarning, match="precomputed"):
        M.KernelPerceptron().fit(K, y)


def test_kernel_perceptron_checks_new_data():
    X, y = _data()
    model = M.KernelPerceptron(kernel=rbf_kernel)
    with pytest.raises(NotFittedError):
        model.predict(X)
    with pytest.raises(ValueError, match="features"):
        model.fit(X, y).predict(X[:, :2])


def test_kernel_mlp_is_a_scikit_learn_estimator():
    X, y = _data()
    model = M.KernelMLPClassifier(max_iter=5)
    assert clone(model).get_params()["max_iter"] == 5
    with pytest.raises(NotFittedError):
        model.predict(X)
    assert cross_val_score(model, X, y, cv=2).shape == (2,)
    search = GridSearchCV(model, {"learning_rate_init": [0.01, 0.1]}, cv=2)
    assert 0 <= search.fit(X, y).score(X, y) <= 1


def test_kernel_mlp_takes_the_number_of_classes_from_y():
    X, _ = _data()
    y = np.arange(len(X)) % 3
    model = M.KernelMLPClassifier([8], max_iter=3).fit(X.tolist(), y.tolist())
    assert model.predict_proba(X).shape == (len(X), 3)
    assert set(model.predict(X)) <= {0, 1, 2}
    with pytest.raises(ValueError, match="num_classes"):
        M.KernelMLPClassifier(num_classes=2).fit(X, y)
    # more outputs than classes must not give labels that do not exist
    wide = M.KernelMLPClassifier([8], num_classes=10, max_iter=3).fit(X, y)
    assert set(wide.predict(X)) <= {0, 1, 2}
    copy = pickle.loads(pickle.dumps(wide))
    np.testing.assert_allclose(copy.predict_proba(X), wide.predict_proba(X))


@pytest.mark.parametrize("layers", [["k"], [8, "k"], ["k", 8], ["ck"], [8, "ck"]])
def test_kernel_mlp_kernel_layers_train_and_judge_each_row_alone(layers):
    X = np.random.default_rng(0).uniform(-1, 1, (64, 4))
    y = np.where(X[:, 0] + X[:, 1] > 0, 1, -1)
    model = M.KernelMLPClassifier(layers, max_iter=60, learning_rate_init=0.01)
    assert model.fit(X, y).score(X, y) > 0.7
    proba = model.predict_proba(X)
    np.testing.assert_allclose(model.predict_proba(X[5:7]), proba[5:7], atol=1e-6)
    copy = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(copy.predict_proba(X), proba, atol=1e-6)


def test_mlp_with_a_kernel_layer_works():
    X, y = _data()
    model = M.MLPClassifierCustom([8], kernel_layer=True, num_classes=2, max_iter=30)
    assert model.fit(X, y).predict(X).shape == y.shape


def test_cross_validation_splits_a_precomputed_kernel_on_both_sides():
    X, y = _data()
    K = rbf_kernel(X, X)
    model = M.KernelPerceptron(kernel="precomputed")
    assert model.__sklearn_tags__().input_tags.pairwise
    assert not M.KernelPerceptron().__sklearn_tags__().input_tags.pairwise
    np.testing.assert_allclose(
        cross_val_score(model, K, y, cv=3),
        cross_val_score(M.KernelPerceptron(), X, y, cv=3),
    )
