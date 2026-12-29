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

import pickle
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


def test_the_pennylane_backend_trains_as_fast_as_no_backend():
    # issue #25: it was 100 times slower, one circuit at a time
    model = models.VanillaQNN(max_steps=2, batch_size=4, backend="pennylane")
    X, y = _data("VanillaQNN")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # no warning about slowness
        warnings.simplefilter("ignore", ConvergenceWarning)
        want = clone(model).set_params(backend=None).fit(X, y).predict_proba(X)
        model.fit(X, y)
    assert model.circuit.device.name == "default.qubit"
    np.testing.assert_allclose(model.predict_proba(X), want, atol=1e-12)


def test_training_on_another_backend_warns_that_it_is_slow():
    X, y = _data("VanillaQNN")
    for backend in (Counting(), "qiskit"):  # an object or a name
        model = models.VanillaQNN(max_steps=1, batch_size=4, backend=backend)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            with pytest.warns(UserWarning, match="much slower"):
                model.fit(X, y)


def test_no_warning_for_a_backend_with_its_own_gradients():
    class Own(Counting):
        def weighted_gradient(self, *args, **kwargs):
            return super().weighted_gradient(*args, **kwargs)

    X, y = _data("VanillaQNN")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("ignore", ConvergenceWarning)
        models.VanillaQNN(max_steps=1, batch_size=4, backend=Own()).fit(X, y)


def test_a_model_on_a_backend_device_can_be_pickled():
    X, y = _data("SeparableKernelClassifier")
    model = models.VanillaQNN(max_steps=1, batch_size=4, backend="qiskit")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y)
    copy = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(copy.predict_proba(X), model.predict_proba(X))
