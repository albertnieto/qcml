# Copyright 2026 Albert Nieto
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http:#www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Models that need no JAX, and the perceptrons' loops in Rust."""

import ast
import inspect
import subprocess
import sys
import warnings

import numpy as np
import pytest

import qcml.models as M
from qcml.encoding import AngleEncoding
from qcml.models.classical.kernel_perceptron import KernelPerceptron
from qcml.models.classical.perceptron import Perceptron
from qcml.models.quantum.quantum_metric_learning import _three_pairs
from qcml.utils import random
from tests import slow_versions as slow


def _data(n=80, d=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    return X, np.where(X @ rng.normal(size=d) + 0.3 * rng.normal(size=n) > 0, 1, -1)


@pytest.mark.parametrize("passes", [0, 1, 7])
def test_perceptron_matches_the_plain_loop(passes):
    X, y = _data()
    model = Perceptron(n_iter=passes).fit(X, y)
    weights, bias = slow.perceptron(X, y, passes)
    np.testing.assert_allclose(model.weights, weights, atol=1e-12)
    assert model.bias == bias


@pytest.mark.parametrize("passes", [1, 6])
def test_kernel_perceptron_matches_the_plain_loop(passes):
    X, y = _data()
    K = np.exp(-0.1 * np.sum((X[:, None] - X) ** 2, axis=-1))
    model = M.KernelPerceptron(kernel="precomputed", n_iter=passes).fit(K, y)
    alpha = slow.kernel_perceptron(K, y, passes)
    np.testing.assert_array_equal(model.sv, np.flatnonzero(alpha))
    np.testing.assert_array_equal(model.alpha, alpha[alpha > 0])
    assert model.n_iter_ == passes


def test_kernel_perceptron_stops_after_a_pass_without_mistakes():
    X, y = _data(20)
    until = KernelPerceptron(n_iter=-1, params={"gamma": 5.0}).fit(X, y)
    assert 1 < until.n_iter_ < 1000
    again = KernelPerceptron(n_iter=500, params={"gamma": 5.0}).fit(X, y)
    np.testing.assert_array_equal(until.alpha, again.alpha)
    assert until.score(X, y) == 1.0


def test_these_models_need_no_jax_or_pennylane():
    """In a new process, because the other tests have loaded both."""
    code = """
import sys, warnings
import numpy as np
import qcml.models as M
warnings.simplefilter("ignore")
rng = np.random.default_rng(0)
X = rng.normal(size=(20, 2)); y = np.where(X[:, 0] > 0, 1, -1)
for name in ("IQPKernelClassifier", "SeparableKernelClassifier", "ProjectedQuantumKernel",
             "SVCCustom", "KernelPerceptron", "PerceptronCustom"):
    model = getattr(M, name)().fit(X, y)
    assert model.predict(X).shape == y.shape
    if name != "SVCCustom":
        assert model.predict_proba(X[:3]).shape == (3, 2)
for name in ("VanillaQNN", "SeparableVariationalClassifier", "IQPVariationalClassifier",
             "CircuitCentricClassifier", "DataReuploadingClassifier",
             "DressedQuantumCircuitClassifier", "QuantumMetricLearner",
             "QuantumBoltzmannMachine", "QuantumBoltzmannMachineSeparable"):
    model = getattr(M, name)(max_steps=2).fit(X, y)
    assert model.predict_proba(X).shape == (len(X), 2)
assert M.QuantumNeuralNetworkRegressor(max_steps=2).fit(X, y).predict(X).shape == y.shape
for name in ("AnsatzEmbeddingKernel", "QuantumKitchenSinks"):
    assert getattr(M, name)().fit(X, y).predict_proba(X).shape == (len(X), 2)
images = rng.uniform(size=(20, 16))
assert M.WeiNet(max_steps=2).fit(images, y).predict_proba(images).shape == (len(X), 2)
for name in ("QuantumSVR", "QuantumKernelRidge", "QuantumGaussianProcess"):
    assert getattr(M, name)().fit(X, X[:, 0]).predict(X).shape == y.shape
print(sorted({"jax", "flax", "optax", "pennylane"} & set(sys.modules)))
"""
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "[]"


def test_models_that_load_later_are_listed_once_for_all():
    """Editors and the documentation read the imports, Python uses the table."""
    block = next(
        node
        for node in ast.parse(inspect.getsource(M)).body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "TYPE_CHECKING"
    )
    imports = {
        name.name: line.module.removeprefix("qcml.models.")
        for line in block.body
        for name in line.names
    }
    assert imports == M._LATER
    for name in {*M.__all__, *M._LATER}:
        assert inspect.isclass(getattr(M, name))
        assert name in dir(M)
    with pytest.raises(AttributeError, match="NoSuchModel"):
        M.NoSuchModel  # noqa: B018


_FULL = {"observable_type": "full"}
TRAINED = [
    ("VanillaQNN", {}),
    ("SeparableVariationalClassifier", {"encoding_layers": 2}),
    ("IQPVariationalClassifier", {"n_layers": 2, "repeats": 2}),
    ("CircuitCentricClassifier", {"n_input_copies": 2, "n_layers": 2}),
    ("TreeTensorClassifier", {}),
    ("DataReuploadingClassifier", _FULL),
    ("DataReuploadingClassifierNoScaling", {}),
    ("DataReuploadingClassifierNoTrainableEmbedding", _FULL),
    ("DataReuploadingClassifierNoCost", _FULL),
    ("DataReuploadingClassifierSeparable", {"observable_type": "half"}),
    ("DressedQuantumCircuitClassifier", {"n_layers": 2}),
    ("DressedQuantumCircuitClassifierSeparable", {"n_layers": 2}),
    ("QuantumMetricLearner", {"n_layers": 2}),
]
_VISIBLE = {"visible_qubits": "full", "temperature": 2.0}
ONLY_NUMPY = [
    ("DressedQuantumCircuitClassifierOnlyNN", {}),
    ("QuantumBoltzmannMachine", _VISIBLE),
    ("QuantumBoltzmannMachine", {**_VISIBLE, "observable_type": "product"}),
    ("QuantumBoltzmannMachineSeparable", _VISIBLE),
    ("QuantumBoltzmannMachineSeparable", {**_VISIBLE, "observable_type": "product"}),
    ("WeiNet", {}),
]


@pytest.mark.parametrize(("name", "settings"), TRAINED)
def test_training_gives_the_same_as_with_jax(name, settings):
    """The same start, batches, steps and results; also in several pieces at once."""
    X, y = _data(30, 5)
    settings = {**settings, "max_steps": 12, "learning_rate": 0.1, "batch_size": 8}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ours = getattr(M, name)(**settings, max_vmap=4).fit(X, y)
        others = [{"backend": "pennylane"}]
        if name == "VanillaQNN":
            others.append({"qnode_kwargs": {"interface": "jax"}})
        for other in others:
            theirs = getattr(M, name)(**settings, **other).fit(X, y)
            assert hasattr(theirs.circuit, "device")
            np.testing.assert_allclose(
                ours.loss_history_, theirs.loss_history_, rtol=1e-9
            )
            np.testing.assert_allclose(
                ours.predict_proba(X), theirs.predict_proba(X), atol=1e-9
            )


def test_each_prediction_is_compared_with_its_own_label():
    """Not with all labels of the batch, which only trains the offset."""
    X, y = _data(12, 5)
    model = M.TreeTensorClassifier(max_steps=1, batch_size=4)
    model.rng_ = np.random.default_rng(0)
    model.initialize(5)
    columns = model.transform(X)
    loss, slopes = model._value_and_grad(model.params_, columns, y)
    values = model.forward(model.params_, columns)
    assert values.shape == (12,)
    assert loss == pytest.approx(np.mean((values - y) ** 2))
    for name, k in (("weights", 0), ("weights", 3), ("bias", 0)):
        moved = []
        for step in (1e-5, -1e-5):
            params = {key: value.copy() for key, value in model.params_.items()}
            params[name][k] += step
            moved.append(np.mean((model.forward(params, columns) - y) ** 2))
        assert slopes[name][k] == pytest.approx((moved[0] - moved[1]) / 2e-5, abs=1e-7)


@pytest.mark.parametrize(("name", "settings"), TRAINED + ONLY_NUMPY)
def test_slopes_of_the_loss(name, settings):
    """Compared with small steps of each parameter."""
    X, y = _data(6, {"WeiNet": 9}.get(name, 4 if "Boltzmann" in name else 7))
    model = getattr(M, name)(max_steps=1, batch_size=4, max_vmap=4, **settings)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y)
    X = np.asarray(model.transform(X))
    if name == "WeiNet":
        X = model._means(X)
    if name == "QuantumMetricLearner":
        A, B = model.params_.pop("examples_-1"), model.params_.pop("examples_+1")
        X, y = _three_pairs(A, B, random.key(0), 5)

    def loss(params):
        return model._loss(model.forward(params, X), y, params, np)

    value, slopes = model._value_and_grad(model.params_, X, y)
    assert value == pytest.approx(loss(model.params_))
    for key, start in model.params_.items():
        assert slopes[key].shape == start.shape
        for k in {0, start.size // 2, start.size - 1}:
            moved = []
            for step in (1e-5, -1e-5):
                params = {n: np.array(p) for n, p in model.params_.items()}
                params[key].flat[k] += step
                moved.append(loss(params))
            want = (moved[0] - moved[1]) / 2e-5
            assert slopes[key].flat[k] == pytest.approx(want, abs=1e-7), (key, k)


@pytest.mark.parametrize("encoding", [None, AngleEncoding(n_qubits=3, layers=2)])
def test_regression_gives_the_same_as_with_jax(encoding):
    X, _ = _data(30, 2)
    y = np.sin(X[:, 0]) + X[:, 1]
    settings = {"n_layers": 2, "max_steps": 12, "batch_size": 8, "encoding": encoding}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ours = M.QuantumNeuralNetworkRegressor(**settings).fit(X, y)
        theirs = M.QuantumNeuralNetworkRegressor(backend="pennylane", **settings)
        theirs.fit(X, y)
    np.testing.assert_allclose(ours.loss_history_, theirs.loss_history_, rtol=1e-9)
    np.testing.assert_allclose(ours.predict(X), theirs.predict(X), atol=1e-9)


def test_kitchen_sinks_draw_the_same_samples_as_with_pennylane():
    X, y = _data(20, 3)
    ours = M.QuantumKitchenSinks(n_episodes=4).fit(X, y)
    theirs = M.QuantumKitchenSinks(n_episodes=4, backend="pennylane").fit(X, y)
    np.testing.assert_array_equal(ours.transform(X), theirs.transform(X))


def test_models_on_another_pennylane_device():
    qml = pytest.importorskip("pennylane")
    try:  # the package installs without its binaries where none are published (Intel Macs)
        qml.device("lightning.qubit", wires=1)
    except (ImportError, qml.exceptions.DeviceError) as error:
        pytest.skip(f"lightning.qubit cannot be used here: {error}")
    X, y = _data(8, 2)
    settings = {"dev_type": "lightning.qubit"}
    kernels = [
        M.AnsatzEmbeddingKernel(**some).fit(X, y).precompute_kernel(X, X)
        for some in ({}, settings)
    ]
    np.testing.assert_allclose(*kernels, atol=1e-8)
    samples = [
        M.QuantumKitchenSinks(n_episodes=4, **some).fit(X, y).transform(X)
        for some in ({}, settings)
    ]
    np.testing.assert_array_equal(*samples)
