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

import numpy as np
import pytest

from tests.conftest import requires_torch

pytestmark = requires_torch

torch = pytest.importorskip("torch")
pytest.importorskip("schedulefree")

from qcml.bench import GridSearch  # noqa: E402
from qcml.nn import (  # noqa: E402
    HQNNQuanv,
    ImageClassifier,
    QuantumConvolution,
    sweep,
)


def _data(n=12, size=8):
    rng = np.random.default_rng(0)
    X = rng.random((n, 3 * size * size), dtype=np.float32)
    return X, np.arange(n) % 2


def test_convolution_keeps_channels_and_positions_apart():
    layer = QuantumConvolution(2, "angle_x", "ring", "z", seed=3)
    x = torch.rand(2, 3, 4, 5)
    out = layer(x)
    assert out.shape == (2, 12, 3, 4)
    patch = x[1, 2, 1:3, 3:5].reshape(1, 4)
    torch.testing.assert_close(out[1, 8:12, 1, 3], layer.circuit(patch)[0])


def test_published_convolution_is_frozen():
    layer = QuantumConvolution(2, as_published=True)
    assert not list(layer.parameters())


def test_published_quanv_never_trains_the_first_dense_layer():
    net = HQNNQuanv(2, image_size=8, quantum=False, as_published=True)
    assert not net.fc1.weight.requires_grad
    assert HQNNQuanv(2, image_size=8, quantum=False).fc1.weight.requires_grad


@pytest.mark.parametrize("as_published", [False, True])
def test_no_entanglement_gradient(as_published):
    model = QuantumConvolution(2, ansatz="none", as_published=as_published)
    assert bool(list(model.parameters())) is not as_published


def test_classifier_is_reproducible_and_keeps_labels():
    X, y = _data()
    labels = np.where(y == 0, "sea", "forest")
    model = ImageClassifier("hqnn_quanv", ansatz="ring", epochs=1, batch_size=4)
    first = model.fit(X, labels).predict_proba(X)
    np.testing.assert_allclose(first, model.fit(X, labels).predict_proba(X))
    assert set(model.predict(X)) <= {"sea", "forest"}
    assert model.history_[0]["epoch"] == 1


def test_early_stopping_needs_validation_data():
    X, y = _data()
    model = ImageClassifier(
        "pure",
        "amplitude",
        ansatz="two_kernels",
        epochs=4,
        lr=0.0,
        patience=1,
        optimizer="adam",
    )
    assert len(model.fit(X, y).history_) == 4
    assert len(model.fit(X, y, X_val=X, y_val=y).history_) == 2


@pytest.mark.parametrize("ansatz", ["qcnn", "one_kernel", "two_kernels", "two_design"])
@pytest.mark.parametrize("measurement", ["z", "paulis", "histogram"])
def test_pure_models_train(ansatz, measurement):
    X, y = _data(6)
    model = ImageClassifier(
        "pure",
        "amplitude",
        ansatz=ansatz,
        measurement=measurement,
        model_params={"levels": 1},
        epochs=1,
        batch_size=3,
    )
    assert model.fit(X, y).predict_proba(X).shape == (6, 2)
    assert model.network_.weights.grad.abs().sum() > 0


@pytest.mark.slow
def test_grid_search_over_circuit_choices(tmp_path):
    X, y = _data(16, 16)
    search = GridSearch(
        classifiers=[ImageClassifier],
        param_grid={
            ImageClassifier: {
                "architecture": ["hqnn_parallel"],
                "encoding": ["angle_x", "iqp"],
                "model_params": [{"n_qubits": 4}],
                "epochs": [1],
            }
        },
        cv=2,
        random_state=0,
        results_path=str(tmp_path),
    )
    search.run(X=X, y=y)
    assert search.summary_frame().iloc[0]["test_accuracy"] >= 0


def test_sweep_records_and_resumes(tmp_path):
    X, y = _data(8)
    grid = {"architecture": ["hqnn_quanv"], "ansatz": ["ring", "nope"]}
    base = ImageClassifier(epochs=2, batch_size=4)
    path = tmp_path / "sweep.csv"
    first = sweep(grid, X, y, X, y, path, base)
    assert first["error"].str.len().gt(0).sum() == 1
    assert first["n_epochs"].max() == 2
    assert len(sweep(grid, X, y, X, y, path, base)) == 2


def test_wrong_inputs():
    X, y = _data()
    with pytest.raises(ValueError, match="amplitude"):
        ImageClassifier("pure", ansatz="qcnn").fit(X, y)
    with pytest.raises(ValueError, match="architecture"):
        ImageClassifier("cnn").fit(X, y)
    with pytest.raises(ValueError, match="square"):
        ImageClassifier().fit(X[:, :-1], y)


def test_predict_before_fit_says_so():
    from sklearn.exceptions import NotFittedError

    model = ImageClassifier("hqnn_quanv")
    with pytest.raises(NotFittedError):
        model.predict(np.zeros((2, 64)))
    with pytest.raises(NotFittedError):
        model.predict_proba(np.zeros((2, 64)))
