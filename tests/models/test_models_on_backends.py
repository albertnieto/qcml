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
"""Every quantum model learns the same on a qcml backend as with its own device."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning

from qcml import models
from qcml.backends.pennylane import PennyLaneBackend

SHORT = {"max_steps": 2, "batch_size": 4, "convergence_interval": 1000}
CASES = [
    ("CircuitCentricClassifier", {"n_layers": 1, **SHORT}),
    ("DataReuploadingClassifier", {"n_layers": 1, **SHORT}),
    ("DataReuploadingClassifierNoScaling", {"n_layers": 1, **SHORT}),
    ("DataReuploadingClassifierNoTrainableEmbedding", {"n_layers": 1, **SHORT}),
    ("DataReuploadingClassifierNoCost", {"n_layers": 1, **SHORT}),
    ("DataReuploadingClassifierSeparable", {"n_layers": 1, **SHORT}),
    ("DressedQuantumCircuitClassifier", {"n_layers": 1, **SHORT}),
    ("DressedQuantumCircuitClassifierSeparable", {"n_layers": 1, **SHORT}),
    ("IQPVariationalClassifier", {"n_layers": 1, **SHORT}),
    ("QuantumMetricLearner", {"n_layers": 1, "n_examples_predict": 2, **SHORT}),
    ("QuanvolutionalNeuralNetwork", {"qkernel_shape": 2, **SHORT}),
    ("SeparableVariationalClassifier", {"encoding_layers": 1, **SHORT}),
    ("TreeTensorClassifier", SHORT),
    ("VanillaQNN", {"max_steps": 2, "batch_size": 4}),
    ("WeiNet", SHORT),
    ("AnsatzEmbeddingKernel", {}),
    ("IQPKernelClassifier", {}),
    ("ProjectedQuantumKernel", {}),
    ("SeparableKernelClassifier", {}),
]


def _data(name):
    rng = np.random.default_rng(1)
    n_features = 16 if name in ("QuanvolutionalNeuralNetwork", "WeiNet") else 4
    X = rng.uniform(-1, 1, (12, n_features))
    return X, np.array([-1, 1] * 6)


class Counting(PennyLaneBackend):
    calls = 0

    def state(self, circuit, params=None):
        type(self).calls += 1
        return super().state(circuit, params)


@pytest.mark.slow
@pytest.mark.parametrize(("name", "settings"), CASES, ids=[c[0] for c in CASES])
def test_same_result_on_a_backend(name, settings):
    X, y = _data(name)
    built_in = getattr(models, name)(**settings)
    on_backend = clone(built_in).set_params(backend=Counting())
    Counting.calls = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        want = built_in.fit(X, y).predict_proba(X)
        got = on_backend.fit(X, y).predict_proba(X)
    assert Counting.calls > 0
    if hasattr(built_in, "precompute_kernel"):
        # The kernel matrices agree to rounding; the SVM fitted on them stops at
        # an approximate solution, so its probabilities are compared loosely.
        Z = built_in.transform(X)
        np.testing.assert_allclose(
            on_backend.precompute_kernel(Z, Z),
            built_in.precompute_kernel(Z, Z),
            atol=1e-10,
        )
        np.testing.assert_allclose(got, want, atol=1e-2)
    else:
        np.testing.assert_allclose(got, want, atol=1e-6)


def test_kitchen_sinks_runs_on_a_backend():
    X, y = _data("QuantumKitchenSinks")
    model = models.QuantumKitchenSinks(n_episodes=3, backend="pennylane")
    assert model.fit(X, y).predict(X).shape == y.shape


def test_one_quantum_model_quickly():
    X, y = _data("SeparableKernelClassifier")
    built_in = models.SeparableKernelClassifier().fit(X, y)
    on_backend = models.SeparableKernelClassifier(backend=Counting()).fit(X, y)
    np.testing.assert_allclose(
        on_backend.predict_proba(X), built_in.predict_proba(X), atol=1e-2
    )
