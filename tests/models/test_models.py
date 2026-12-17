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

"""Every model in qcml.models must fit and predict on a tiny dataset.

These are smoke tests: they run very few optimisation steps and only check
that the full fit / predict path works end to end with current PennyLane, JAX
and scikit-learn releases.
"""

from __future__ import annotations

import inspect
import warnings

import numpy as np
import pytest
from sklearn.base import clone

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
PRECOMPUTED = {"SVC", "KernelPerceptron"}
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


def dataset(name):
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(16, 16 if name in IMAGE_MODELS else 4))
    y = np.where(X[:, 0] + X[:, 1] > 0, 1, -1)
    if name == "KernelMLPClassifier":
        y = (y > 0).astype(int)
    return X, y


@pytest.mark.slow
@pytest.mark.parametrize("name", M.__all__)
def test_fit_and_predict(name):
    model = build(name)
    X, y = dataset(name)
    if name in PRECOMPUTED:
        X = X @ X.T
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence warnings are expected here
        model.fit(X, y)
        predictions = np.asarray(model.predict(X)).ravel()
    assert predictions.shape == (len(y),)
    assert set(np.unique(predictions)) <= set(np.unique(y))


@pytest.mark.parametrize("name", [n for n in M.__all__ if n != "KernelMLPClassifier"])
def test_models_follow_the_scikit_learn_parameter_api(name):
    """get_params / clone must work so models can be used in grid searches."""
    model = build(name)
    assert clone(model).get_params().keys() == model.get_params().keys()


@pytest.mark.parametrize(
    "name", ["IQPKernelClassifier", "CircuitCentricClassifier", "VanillaQNN"]
)
def test_non_binary_labels_are_rejected(name):
    model = build(name)
    X, _ = dataset(name)
    with pytest.raises(ValueError, match="binary labels"):
        model.fit(X, np.arange(len(X)) % 3)


@pytest.mark.slow
def test_quantum_kitchen_sinks_instances_do_not_share_state():
    X, y = dataset("QuantumKitchenSinks")
    a = M.QuantumKitchenSinks(n_episodes=2, random_state=0).fit(X, y)
    b = M.QuantumKitchenSinks(n_episodes=2, random_state=1).fit(X, y)
    assert a.linear_model_ is not b.linear_model_


@pytest.mark.slow
def test_projected_quantum_kernel_predictions_do_not_depend_on_the_test_batch():
    """The bandwidth must come from the training data, not from the points we predict.

    It used to be recomputed from the variance of the test batch, so the prediction
    for a point changed depending on which other points were passed with it.
    """
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 3))
    y = np.where(X[:, 0] + 0.5 * X[:, 1] > 0, 1, -1)
    model = M.ProjectedQuantumKernel(trotter_steps=2).fit(X, y)
    X_test = rng.normal(size=(8, 3))
    batch = model.predict_proba(X_test)
    one_by_one = np.vstack([model.predict_proba(x[None]) for x in X_test])
    np.testing.assert_allclose(batch, one_by_one, atol=1e-10)


SEEDED_MODELS = [
    n
    for n in M.__all__
    if "random_state" in inspect.signature(getattr(M, n).__init__).parameters
]


def _outputs(model, X):
    if hasattr(model, "predict_proba"):
        try:
            return np.asarray(model.predict_proba(X))
        except (AttributeError, NotImplementedError):
            pass
    return np.asarray(model.predict(X))


@pytest.mark.slow
@pytest.mark.parametrize("name", SEEDED_MODELS)
def test_fitting_twice_gives_the_same_model(name):
    """With a fixed random_state, every fit must start from the same random numbers.

    The random number generator used to be created in __init__, so a second fit
    continued its sequence and started from different initial weights.
    """
    model = build(name)
    if model.get_params()["random_state"] is None:
        model.set_params(random_state=0)  # scikit-learn models default to None
    X, y = dataset(name)
    if name in PRECOMPUTED:
        X = X @ X.T
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = _outputs(model.fit(X, y), X)
        second = _outputs(model.fit(X, y), X)
    np.testing.assert_allclose(first, second, atol=1e-10)


@pytest.mark.parametrize("labels", [(-1, 1), (0, 1), (3, 7)])
def test_custom_perceptron_learns_separable_data_with_any_labels(labels):
    """Labels -1/1 used to be mapped to +1/+1, so nothing was learned."""
    from qcml.models import PerceptronCustom

    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 2))
    y = np.where(X[:, 0] - X[:, 1] > 0, labels[1], labels[0])
    model = PerceptronCustom(n_iter=50).fit(X, y)
    assert model.score(X, y) == 1.0
    assert set(np.unique(model.predict(X))) == set(labels)
