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
"""A backend of your own works in a kernel, a trained model and a benchmark."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin

import qcml.backends
from qcml.backends import Backend, get_backend, register_backend
from qcml.bench import run_benchmark
from qcml.bench.multiclass import needs_one_vs_rest
from qcml.circuits import Circuit, Parameter
from qcml.kernels import iqp_embedding_kernel
from qcml.models import VanillaQNN


class Dummy(Backend):
    name = "dummy"
    calls = 0

    def state(self, circuit, params=None):
        type(self).calls += 1
        return get_backend("pennylane").state(circuit, params)


@pytest.fixture
def dummy(monkeypatch):
    monkeypatch.setattr(qcml.backends, "_REGISTERED", {})
    register_backend("dummy", Dummy)
    Dummy.calls = 0
    return "dummy"


def test_a_kernel(dummy):
    X = np.random.default_rng(0).uniform(-1, 1, (4, 3))
    np.testing.assert_allclose(
        iqp_embedding_kernel(X, X, backend=dummy),
        iqp_embedding_kernel(X, X),
        atol=1e-10,
    )
    assert Dummy.calls > 0


def test_a_trained_model_and_a_benchmark(dummy):
    X = np.random.default_rng(0).uniform(-1, 1, (8, 3))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        VanillaQNN(max_steps=1, batch_size=4, backend=dummy).fit(X, [-1, 1] * 4)
    assert Dummy.calls > 0
    Dummy.calls = 0
    result = run_benchmark(
        ["IQPKernelClassifier"], ["moons"], seeds=[0], n_samples=20, backend=dummy
    )
    assert result["error"].eq("").all()
    assert Dummy.calls > 0


class TwoClassOnly(ClassifierMixin, BaseEstimator):
    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags


def test_a_two_class_model_of_your_own_says_so_with_a_tag():
    assert needs_one_vs_rest(TwoClassOnly())


@pytest.mark.parametrize(
    ("state", "message"),
    [
        (lambda n, batch: np.ones(3), "shape"),
        (lambda n, batch: np.ones((*batch, 2**n)), "length 1"),
        (lambda n, batch: np.full((*batch, 2**n), np.nan), "length 1"),
        (lambda n, batch: np.eye(1, 2**n)[0] if batch else np.eye(2**n), "shape"),
    ],
)
def test_a_wrong_state_is_an_error(state, message):
    # issue #30
    class Wrong(Backend):
        name = "wrong"

        def state(self, circuit, params=None):
            params = np.asarray(circuit.check_params(params))
            return state(circuit.n_qubits, params.shape[:-1])

    X = np.random.default_rng(0).uniform(-1, 1, (4, 3))
    expected = f"'wrong'.*{message}.*check_backend"
    with pytest.raises(ValueError, match=expected):
        iqp_embedding_kernel(X, X, backend=Wrong())
    one_angle = Circuit(1, [("ry", (0,), Parameter(0))])
    with pytest.raises(ValueError, match=expected):
        Wrong().state(one_angle, np.zeros((2, 1)))  # a batch of parameters
    # in training JAX wraps the error in its own; the model unwraps it
    with pytest.raises(ValueError, match=f"^the backend {expected}$"):
        VanillaQNN(max_steps=1, batch_size=4, backend=Wrong()).fit(X, [-1, 1] * 2)
