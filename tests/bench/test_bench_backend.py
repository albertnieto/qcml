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
"""One backend setting for a whole benchmark."""

from __future__ import annotations

import json

import numpy as np
import pytest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from qcml.backends.pennylane import PennyLaneBackend
from qcml.bench import run_benchmark
from qcml.bench.benchmark import _on_backend
from qcml.bench.record import describe
from qcml.models import SeparableKernelClassifier

MODELS = ["SVC", "SeparableKernelClassifier"]
SETTINGS = {"seeds": [0], "n_samples": 30}


class Counting(PennyLaneBackend):
    calls = 0

    def state(self, circuit, params=None):
        type(self).calls += 1
        return super().state(circuit, params)


def test_same_scores_on_a_backend(tmp_path):
    want = run_benchmark(MODELS, ["linearly_separable"], **SETTINGS)
    Counting.calls = 0
    path = tmp_path / "r.csv"
    got = run_benchmark(
        MODELS,
        ["linearly_separable"],
        backend=Counting(),
        results_path=path,
        **SETTINGS,
    )
    assert Counting.calls > 0
    assert list(got["error"]) == ["", ""]
    np.testing.assert_allclose(got["test_score"], want["test_score"])
    record = json.loads(path.with_suffix(".meta.json").read_text())
    assert record["settings"]["backend"] == "pennylane"
    # results from one backend are not continued with another
    with pytest.raises(ValueError, match="backend"):
        run_benchmark(MODELS, ["linearly_separable"], results_path=path, **SETTINGS)


def test_only_qcml_models_change():
    svc = SVC()
    assert _on_backend(svc, "pennylane") is svc
    model = SeparableKernelClassifier()
    assert _on_backend(model, "pennylane").backend == "pennylane"
    assert model.backend is None
    pipeline = _on_backend(make_pipeline(StandardScaler(), model), "pennylane")
    assert pipeline[-1].backend == "pennylane"


def test_an_unset_backend_is_not_recorded():
    assert "backend" not in describe(SeparableKernelClassifier())["params"]


def test_unknown_backend_is_refused():
    with pytest.raises(ValueError, match="nope"):
        run_benchmark(MODELS, ["linearly_separable"], backend="nope", **SETTINGS)
