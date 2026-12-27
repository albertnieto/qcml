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
"""The cost columns of a benchmark."""

from __future__ import annotations

import numpy as np
import pytest

from qcml.bench import noisy_backends, run_benchmark, summarize
from qcml.bench.benchmark import COST_COLUMNS, main
from qcml.bench.cost import PeakMemory
from qcml.noise import NoiseModel

MODELS = {"quantum": ("IQPKernelClassifier", {}), "SVC": ("SVC", {})}
SETTINGS = {"seeds": [0], "n_samples": 30, "cv": 2}


def test_classical_models_have_time_and_memory_only():
    results = run_benchmark(["SVC"], ["two_curves"], cost=True, **SETTINGS)
    assert results[COST_COLUMNS[0]].iloc[0] > 0
    assert results["circuit_runs"].isna().all()
    table = summarize(results)
    assert "peak_memory_mb" in table
    plain = run_benchmark(["SVC"], ["two_curves"], **SETTINGS)
    assert not set(COST_COLUMNS) & set(plain.columns)
    np.testing.assert_array_equal(plain["test_score"], results["test_score"])


def test_memory_growth_is_seen():
    with PeakMemory(interval=0.001) as memory:
        block = np.ones(2 * 10**7)  # 150 MB
        block.sum()
    if not np.isnan(memory.megabytes):
        assert memory.megabytes > 100


@pytest.mark.slow
def test_circuits_are_counted_without_changing_scores():
    options = {"backend": "pennylane", **SETTINGS}
    counted = run_benchmark(MODELS, ["two_curves"], cost=True, **options)
    plain = run_benchmark(MODELS, ["two_curves"], **options)
    np.testing.assert_array_equal(plain["cv_score"], counted["cv_score"])
    quantum = counted[counted["model"] == "quantum"].iloc[0]
    assert quantum["circuit_runs"] >= 30
    assert quantum["n_qubits"] == 2
    assert quantum["n_gates"] > 2
    assert counted[counted["model"] == "SVC"]["circuit_runs"].isna().all()


@pytest.mark.slow
def test_hardware_counts_pairs_and_shots():
    backend = noisy_backends({"noisy": NoiseModel(depolarizing=0.1)}, shots=10)["noisy"]
    row = run_benchmark(
        {"quantum": MODELS["quantum"]},
        ["two_curves"],
        backend=backend,
        cost=True,
        **SETTINGS,
    ).iloc[0]
    assert row["error"] == ""
    assert row["shots"] == backend.shots_used > 0
    assert row["circuit_runs"] > 30  # one per pair of samples


def test_command_line(capsys):
    arguments = ["--models", "SVC", "--datasets", "two_curves", "--seeds", "1"]
    assert main([*arguments, "--n-samples", "30", "--cost"]) == 0
    assert "predict_seconds" in capsys.readouterr().out


def test_parallel_folds_are_refused():
    with pytest.raises(ValueError, match="n_jobs=1"):
        run_benchmark(["SVC"], ["two_curves"], cost=True, n_jobs=2)
