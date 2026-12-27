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
"""The same benchmark under several conditions."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from qcml.bench import (
    compare,
    compare_backends,
    load_experiment,
    noisy_backends,
    rank_models,
    run_benchmark,
    summarize,
    to_markdown,
)
from qcml.bench.benchmark import main
from qcml.hardware import HardwareBackend, SimulatedDevice
from qcml.noise import NoiseModel

NOISE = NoiseModel(depolarizing=0.3, readout=0.05)
SETTINGS = {"seeds": [0], "n_samples": 30, "cv": 2}
MODELS = {"quantum": ("IQPKernelClassifier", {}), "SVC": ("SVC", {})}


def _run(path=None, noise=NOISE, shots=100):
    backends = noisy_backends({"noisy": noise}, shots=shots)
    return compare_backends(
        MODELS, ["two_curves"], backends, results_path=path, **SETTINGS
    )


@pytest.mark.slow
def test_each_condition_is_run_and_reported():
    results = _run()
    assert results["condition"].tolist() == ["ideal", "ideal", "noisy", "noisy"]
    assert results["affected"].tolist() == [True, False, True, False]
    assert results["error"].eq("").all()
    # the classical model does not depend on the condition
    svc = results[results["model"] == "SVC"]["test_score"]
    assert svc.nunique() == 1
    # "ideal" is the ordinary benchmark
    plain = run_benchmark(MODELS, ["two_curves"], **SETTINGS)
    np.testing.assert_array_equal(results["test_score"][:2], plain["test_score"])
    table = summarize(results)
    assert len(table) == 4
    assert "| dataset | condition | quantum | SVC |" in to_markdown(table)
    with pytest.raises(ValueError, match="several backends"):
        compare(results, "quantum", "SVC")
    with pytest.raises(ValueError, match="several backends"):
        rank_models(results)


@pytest.mark.slow
def test_the_circuits_really_go_to_the_machine_and_repeat():
    backends = noisy_backends({"noisy": NOISE}, shots=100)
    first = compare_backends(MODELS, ["two_curves"], backends, **SETTINGS)
    assert backends["noisy"].shots_used > 0
    second = _run()
    np.testing.assert_array_equal(first["cv_score"], second["cv_score"])


@pytest.mark.slow
def test_a_changed_machine_cannot_continue_a_file(tmp_path):
    _run(tmp_path / "runs.csv")
    assert (tmp_path / "runs.noisy.csv").is_file()
    _run(tmp_path / "runs.csv")  # the same again: fine
    with pytest.raises(ValueError, match="machine"):
        _run(tmp_path / "runs.csv", noise=NoiseModel(depolarizing=0.01))
    with pytest.raises(ValueError, match="machine"):
        _run(tmp_path / "runs.csv", shots=7)


def test_a_model_that_cannot_move_is_reported(caplog):
    backend = HardwareBackend(SimulatedDevice(), shots=10, max_total_shots=10)
    models = {"qbm": ("QuantumBoltzmannMachine", {})}
    with caplog.at_level(logging.WARNING):
        results = compare_backends(
            models, ["two_curves"], {"noisy": backend}, **SETTINGS
        )
    assert "ignore noise" in caplog.text
    assert not results["affected"].any()
    assert backend.shots_used == 0


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: compare_backends(["SVC"], ["two_curves"], {}), "empty"),
        (
            lambda: compare_backends(
                ["SVC"], ["two_curves"], {"a": None}, backend="pennylane"
            ),
            "backends=",
        ),
        (
            lambda: compare_backends(
                ["SVC"], ["two_curves"], {"a/b": None}, results_path="r.csv"
            ),
            "file name",
        ),
        (lambda: noisy_backends({"ideal": None}), "taken"),
    ],
)
def test_what_is_refused(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_noise_in_an_experiment_file(tmp_path, capsys):
    path = tmp_path / "e.toml"
    path.write_text(
        'models = ["SVC"]\ndatasets = ["two_curves"]\nseeds = [0, 1]\n'
        "n_samples = 30\nshots = 50\n"
        'noise = { "shots only" = {}, noisy = { depolarizing = 0.1 } }\n'
    )
    backends = load_experiment(path)["backends"]
    assert list(backends) == ["ideal", "shots only", "noisy"]
    assert backends["noisy"].shots == 50
    assert backends["shots only"].device.noise is None
    assert main(["--experiment", str(path), "--compare", "SVC", "SVC"]) == 0
    out = capsys.readouterr().out
    assert "shots only" in out


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("noise = { a = { depolarising = 0.1 } }", "noise 'a'"),
        ("noise = { a = 0.1 }", "table of tables"),
        ("shots = 5", "noise table"),
        ('noise = { a = {} }\nbackend = "qiskit"', "either"),
    ],
)
def test_wrong_noise_in_a_file(tmp_path, line, message):
    path = tmp_path / "e.toml"
    path.write_text(f'models = ["SVC"]\ndatasets = ["two_curves"]\n{line}\n')
    with pytest.raises(ValueError, match=message):
        load_experiment(path)
