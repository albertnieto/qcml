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
"""Every quantum model behaves like a scikit-learn classifier (issues #12-#15)."""

from __future__ import annotations

import inspect
import pickle
import warnings

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

import qcml.models as M

FAST_SETTINGS = {
    "max_steps": 3,
    "n_episodes": 2,
    "max_iter": 20,
    "batch_size": 4,
    "max_vmap": 4,
    "n_layers": 1,
    "convergence_interval": 2,
}
IMAGE_MODELS = {"ConvolutionalNeuralNetwork", "QuanvolutionalNeuralNetwork", "WeiNet"}
PRECOMPUTED = {"KernelPerceptron"}
REQUIRED_ARGS = {
    "KernelMLPClassifier": {
        "hidden_layer_sizes": [8],
        "learning_rate_init": 0.01,
        "num_classes": 2,
    }
}


def build(name):
    cls = getattr(M, name)
    params = inspect.signature(cls.__init__).parameters
    kwargs = {k: v for k, v in FAST_SETTINGS.items() if k in params}
    kwargs.update(REQUIRED_ARGS.get(name, {}))
    return cls(**kwargs)


QUANTUM = [name for name in M.__all__ if ".quantum." in getattr(M, name).__module__]
# A fast model of each kind for the quick test run; the others are marked slow.
QUICK = {"VanillaQNN", "IQPKernelClassifier", "DataReuploadingClassifier"}
EVERY = [n if n in QUICK else pytest.param(n, marks=pytest.mark.slow) for n in QUANTUM]


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _data(name, n=18):
    X = np.random.default_rng(0).uniform(
        -1, 1, size=(n, 16 if name in IMAGE_MODELS else 4)
    )
    return X, (np.arange(n) % 2) * 2 - 1


def test_every_quantum_model_is_covered():
    assert len(QUANTUM) >= 20
    assert FAST_SETTINGS["max_steps"] < 10


@pytest.mark.parametrize("name", EVERY)
def test_any_two_labels_and_lists(name):
    X, y = _data(name)
    reference = build(name).fit(X, y)
    words = np.where(y == 1, "yes", "no")
    model = build(name).fit(X.tolist(), words.tolist())
    assert model.classes_.tolist() == ["no", "yes"]
    assert model.n_features_in_ == X.shape[1]
    proba = np.asarray(reference.predict_proba(X))
    np.testing.assert_allclose(np.asarray(model.predict_proba(X)), proba, atol=1e-6)
    expected = np.where(reference.predict(X) == 1, "yes", "no")
    np.testing.assert_array_equal(model.predict(X), expected)


@pytest.mark.parametrize("name", EVERY)
def test_more_than_two_classes(name):
    X, _ = _data(name)
    y = np.arange(len(X)) % 3 + 5
    model = build(name).fit(X, y)
    assert model.classes_.tolist() == [5, 6, 7]
    assert set(model.predict(X)) <= {5, 6, 7}
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert 0 <= model.score(X, y) <= 1


@pytest.mark.parametrize("name", EVERY)
def test_a_fitted_model_can_be_pickled(name):
    X, y = _data(name)
    model = build(name).fit(X, y)
    copy = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(
        np.asarray(copy.predict_proba(X)), np.asarray(model.predict_proba(X))
    )
    np.testing.assert_array_equal(copy.predict(X), model.predict(X))


def test_a_multiclass_model_can_be_pickled():
    X, _ = _data("VanillaQNN")
    model = build("VanillaQNN").fit(X, np.arange(len(X)) % 3)
    copy = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(copy.predict_proba(X), model.predict_proba(X))


@pytest.mark.parametrize("name", QUANTUM + ["SVCCustom", "KernelPerceptron"])
def test_predict_before_fit(name):
    X, _ = _data(name)
    model = build(name)
    if name == "SVCCustom":  # like SVC, it has predict_proba only when asked
        assert not hasattr(model, "predict_proba")
        model.set_params(probability=True)
    with pytest.raises(NotFittedError):
        model.predict(X)
    with pytest.raises(NotFittedError):
        model.predict_proba(X)


@pytest.mark.parametrize("name", QUANTUM + ["SVCCustom"])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nan_and_infinite_data_are_rejected(name, bad):
    X, y = _data(name)
    X[0, 0] = bad
    with pytest.raises(ValueError, match="NaN|infinity"):
        build(name).fit(X, y)


def test_wrong_number_of_features_and_one_class():
    X, y = _data("VanillaQNN")
    model = build("VanillaQNN").fit(X, y)
    with pytest.raises(ValueError, match="features"):
        model.predict(X[:, :2])
    with pytest.raises(ValueError, match="two classes"):
        build("VanillaQNN").fit(X, np.ones(len(X)))


@pytest.mark.parametrize(
    ("name", "n_features"),
    [
        ("WeiNet", 4),
        ("WeiNet", 8),
        ("WeiNet", 10),
        ("ConvolutionalNeuralNetwork", 4),
        ("ConvolutionalNeuralNetwork", 9),
        ("ConvolutionalNeuralNetwork", 17),
        ("QuanvolutionalNeuralNetwork", 1),
        ("QuanvolutionalNeuralNetwork", 8),
        ("TreeTensorClassifier", 1),
        ("IQPVariationalClassifier", 1),
    ],
)
def test_impossible_feature_counts_say_what_is_needed(name, n_features):
    X = np.random.default_rng(0).uniform(-1, 1, size=(8, n_features))
    with pytest.raises(ValueError, match="features"):
        build(name).fit(X, np.arange(8) % 2)


def test_the_smallest_quanvolutional_images_still_use_the_data():
    X = np.random.default_rng(0).uniform(-1, 1, size=(8, 4))
    model = build("QuanvolutionalNeuralNetwork").fit(X, np.arange(8) % 2)
    assert np.ptp(model.predict_proba(X)[:, 1]) > 0


BACKEND_MODELS = [
    n for n in QUANTUM if "backend" in inspect.signature(getattr(M, n)).parameters
]


@pytest.mark.parametrize(
    "name",
    [
        n if n == "VanillaQNN" else pytest.param(n, marks=pytest.mark.slow)
        for n in BACKEND_MODELS
    ],
)
def test_a_model_on_a_backend_can_be_pickled(name):
    X, y = _data(name)
    model = build(name).set_params(backend="pennylane").fit(X, y)
    copy = pickle.loads(pickle.dumps(model))
    assert copy.backend == "pennylane"
    np.testing.assert_allclose(
        np.asarray(copy.predict_proba(X)),
        np.asarray(model.predict_proba(X)),
        atol=1e-6,
    )


def test_a_multiclass_model_keeps_its_backend():
    X, _ = _data("VanillaQNN", n=9)
    model = build("VanillaQNN").set_params(backend="pennylane")
    model.fit(X, np.arange(len(X)) % 3)
    assert [m.backend for m in model.ovr_.estimators_] == ["pennylane"] * 3


def test_kitchen_sinks_on_a_backend_repeats_its_predictions():
    X, y = _data("QuantumKitchenSinks")
    model = build("QuantumKitchenSinks").set_params(backend="pennylane").fit(X, y)
    np.testing.assert_allclose(model.transform(X), model.transform(X))
    np.testing.assert_allclose(model.predict_proba(X), model.predict_proba(X))


@pytest.mark.parametrize("name", EVERY)
def test_predictions_repeat_and_do_not_depend_on_the_other_rows(name):
    X, y = _data(name)
    model = build(name).fit(X, y)
    if name == "QuantumMetricLearner":
        model.set_params(n_examples_predict=3)  # fewer than a class holds
    proba = np.asarray(model.predict_proba(X))
    np.testing.assert_allclose(np.asarray(model.predict_proba(X)), proba, atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(model.predict_proba(X[5:7])), proba[5:7], atol=1e-6
    )
    copy = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(np.asarray(copy.predict_proba(X)), proba, atol=1e-6)


def test_three_class_metric_learner_predicts_the_same_every_time():
    X = np.random.default_rng(0).uniform(-1, 1, size=(36, 4))
    y = np.digitize(X[:, 0], [-0.3, 0.3])
    model = M.QuantumMetricLearner(max_steps=5, n_examples_predict=4).fit(X, y)
    first = model.predict_proba(X)
    np.testing.assert_allclose(model.predict_proba(X), first)
    np.testing.assert_array_equal(model.predict(X), model.classes_[first.argmax(1)])
