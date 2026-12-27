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
"""Experiment files."""

from __future__ import annotations

import json

import numpy as np
import pytest

from qcml.bench import load_experiment, run_benchmark, run_experiment
from qcml.bench.benchmark import main

FILE = """
seeds = [0, 1]
n_samples = 60
results = "runs.csv"
models = [
    "SVC",
    { label = "fixed", name = "SVC", params = { C = 10.0 }, grid = {} },
]
datasets = [
    "linearly_separable",
    { label = "wide", name = "two_curves", params = { n_features = 3 } },
    { csv = "mine.csv" },
]
"""


@pytest.fixture
def experiment(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 2))
    np.savetxt(tmp_path / "mine.csv", np.c_[X, X[:, 0] > 0], delimiter=",")
    path = tmp_path / "experiment.toml"
    path.write_text(FILE)
    return path


def test_the_file_is_read(experiment):
    options = load_experiment(experiment)
    assert list(options["models"]) == ["SVC", "fixed"]
    assert list(options["datasets"]) == ["linearly_separable", "wide", "mine.csv"]
    assert options["models"]["fixed"][0].C == 10.0
    assert options["datasets"]["wide"][1]["n_features"] == 3
    assert options["datasets"]["wide"][1]["degree"] == 3  # the other defaults stay
    assert options["results_path"] == experiment.parent / "runs.csv"


def test_running_twice_gives_the_same_scores(experiment):
    first = run_experiment(experiment, results_path=None)
    second = run_experiment(experiment, results_path=None)
    assert len(first) == 2 * 2 * 3
    assert first["error"].eq("").all()
    np.testing.assert_array_equal(first["test_score"], second["test_score"])


def test_it_matches_run_benchmark(experiment):
    from_file = run_experiment(experiment, results_path=None, datasets=["two_curves"])
    direct = run_benchmark(["SVC"], ["two_curves"], seeds=[0, 1], n_samples=60)
    np.testing.assert_array_equal(
        from_file[from_file["model"] == "SVC"]["test_score"], direct["test_score"]
    )


def test_results_are_saved_next_to_the_file(experiment):
    run_experiment(experiment)
    assert (experiment.parent / "runs.csv").is_file()
    assert (experiment.parent / "runs.meta.json").is_file()


def test_command_line(experiment, capsys):
    assert main(["--experiment", str(experiment), "--markdown"]) == 0
    assert "fixed" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["--experiment", str(experiment), "--n-samples", "5"])
    assert "--n-samples" in capsys.readouterr().err


def test_json_and_a_fixed_parameter_leaves_the_default_grid(tmp_path):
    path = tmp_path / "e.json"
    path.write_text(
        json.dumps(
            {
                "models": [{"name": "SVC", "params": {"C": 3}}],
                "datasets": ["two_curves"],
            }
        )
    )
    estimator, grid = load_experiment(path)["models"]["SVC"]
    assert estimator.C == 3
    assert "C" not in grid
    assert "gamma" in grid


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('models = ["SVC"]', "no \\['datasets'\\]"),
        ('models = ["SVC"]\ndatasets = ["two_curves"]\nseed = [1]', "unknown settings"),
        ('models = ["SVC", "SVC"]\ndatasets = ["two_curves"]', "give a label"),
        ('models = [{ name = "SVC", grids = {} }]\ndatasets = ["x"]', "unknown keys"),
        ('models = ["Nothing"]\ndatasets = ["two_curves"]', "Unknown model"),
        ('models = ["SVC"]\ndatasets = [{ label = "a" }]', "either a name or a csv"),
        ('models = ["SVC"]\ndatasets = [{ csv = "no.csv" }]', "no such file"),
        (
            'models = [{ name = "SVC", params = { C = 1 }, grid = { C = [2] } }]\n'
            'datasets = ["two_curves"]',
            "both",
        ),
    ],
)
def test_what_is_refused(tmp_path, text, message):
    path = tmp_path / "e.toml"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        load_experiment(path)


def test_other_file_types_are_refused(tmp_path):
    with pytest.raises(ValueError, match="toml or .json"):
        load_experiment(tmp_path / "e.yaml")
