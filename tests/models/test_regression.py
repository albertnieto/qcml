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
"""Quantum regressors."""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pytest
from sklearn.base import clone

from qcml import models
from qcml.backends.pennylane import PennyLaneBackend
from qcml.bench import run_benchmark
from qcml.kernels import quantum_kernels

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, (20, 2))
y = 3 + 2 * np.sin(X[:, 0]) - X[:, 1]

KERNEL = [
    (models.QuantumKernelRidge, {"alpha": 1e-4}),
    (models.QuantumSVR, {"C": 100, "epsilon": 0.01}),
    (models.QuantumGaussianProcess, {"noise": 1e-4}),
]
QNN = {"n_layers": 2, "max_steps": 150, "convergence_interval": None}


@pytest.mark.parametrize(("cls", "settings"), KERNEL)
def test_kernel_regressors_learn_and_run_on_a_backend(cls, settings):
    model = cls(**settings).fit(X, y)
    assert model.score(X, y) > 0.98
    on_backend = clone(model).set_params(backend="pennylane").fit(X, y)
    # the same kernel to 1e-15; the SVR solver stops at its own tolerance
    np.testing.assert_allclose(on_backend.predict(X), model.predict(X), atol=1e-2)
    loaded = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(loaded.predict(X), model.predict(X))


def test_kernel_ridge_matches_the_formula():
    model = models.QuantumKernelRidge(alpha=0.1, fit_intercept=False).fit(X, y)
    low, high = X.min(axis=0), X.max(axis=0)
    angles = (X - low) / (high - low) * np.pi - np.pi / 2
    K = np.asarray(quantum_kernels.iqp_embedding_kernel.gram_matrix(angles, angles))
    np.testing.assert_allclose(
        model.predict(X), K @ np.linalg.solve(K + 0.1 * np.eye(len(X)), y)
    )


def test_a_kernel_that_is_not_quantum_is_refused():
    with pytest.raises(ValueError, match="quantum kernel"):
        models.QuantumSVR(kernel="rbf").fit(X, y)


@pytest.mark.slow
def test_the_neural_network_learns():
    model = models.QuantumNeuralNetworkRegressor(**QNN).fit(X, y)
    assert model.score(X, y) > 0.9
    loaded = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(loaded.predict(X), model.predict(X))
    with pytest.raises(ValueError, match="features"):
        model.predict(X[:, :1])


@pytest.mark.slow
def test_the_neural_network_is_the_same_on_a_backend():
    settings = {"n_layers": 1, "max_steps": 3, "batch_size": 4}
    settings["convergence_interval"] = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = models.QuantumNeuralNetworkRegressor(**settings).fit(X, y)
        other = models.QuantumNeuralNetworkRegressor(
            backend=PennyLaneBackend(), **settings
        ).fit(X, y)
    np.testing.assert_allclose(other.predict(X), model.predict(X), atol=1e-6)


def test_benchmark_names():
    table = run_benchmark(
        ["QuantumKernelRidge", "KernelRidge"],
        ["sine"],
        task="regression",
        seeds=[0],
        n_samples=30,
    )
    assert list(table["error"]) == ["", ""]
