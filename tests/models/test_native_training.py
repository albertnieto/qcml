"""The training steps made in Rust against the same steps made in Python."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

import qcml.models as models
from qcml.models.quantum import _circuit_model

NAMES = [
    "VanillaQNN",
    "SeparableVariationalClassifier",
    "IQPVariationalClassifier",
    "CircuitCentricClassifier",
    "TreeTensorClassifier",
    "QuantumNeuralNetworkRegressor",
]


def _fit(name, steps, interval, monkeypatch, native):
    rng = np.random.default_rng(4)
    X = rng.random((30, 4))
    y = np.where(X.sum(axis=1) > 2, 1, -1)
    if name == "QuantumNeuralNetworkRegressor":
        y = np.sin(X.sum(axis=1))
    used = []
    with monkeypatch.context() as patch:
        of = _circuit_model._NativeSteps.of

        def spy(model, X, y):
            found = of(model, X, y) if native else None
            used.append(found is not None)
            return found

        patch.setattr(_circuit_model._NativeSteps, "of", spy)
        model = getattr(models, name)(max_steps=steps, random_state=3)
        model.convergence_interval = interval
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(X, y)
    assert used == [native]
    return model


@pytest.mark.parametrize("name", NAMES)
# fewer steps than a block, more than a block, and a stop inside a block
@pytest.mark.parametrize(("steps", "interval"), [(7, None), (120, None), (2000, 20)])
def test_rust_makes_the_steps_that_python_makes(name, steps, interval, monkeypatch):
    rust = _fit(name, steps, interval, monkeypatch, True)
    python = _fit(name, steps, interval, monkeypatch, False)
    assert len(rust.loss_history_) == len(python.loss_history_)
    np.testing.assert_allclose(rust.loss_history_, python.loss_history_, atol=1e-7)
    assert rust.params_.keys() == python.params_.keys()
    for key, value in python.params_.items():
        assert rust.params_[key].shape == value.shape
        np.testing.assert_allclose(rust.params_[key], value, atol=1e-6)
    assert rust.rng_.bit_generator.state == python.rng_.bit_generator.state


def test_a_subclass_with_its_own_loss_is_trained_in_python():
    class Own(models.VanillaQNN):
        def _loss_slopes(self, output, y, params):
            return (output - y) / len(y), {}

    model = Own(max_steps=2)
    model.rng_ = np.random.default_rng(0)
    model.initialize(2, np.array([-1, 1]))
    X, y = np.zeros((4, 2)), np.ones(4)
    assert _circuit_model._NativeSteps.of(model, X, y) is None
