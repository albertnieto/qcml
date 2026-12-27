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
"""Successive halving in the benchmark."""

from __future__ import annotations

import pytest
from sklearn.svm import SVC

from qcml.bench import run_benchmark
from qcml.bench.benchmark import main

GRID = {"C": [0.01, 0.1, 1, 10, 100], "gamma": [0.001, 0.1, 1]}
SETTINGS = {"seeds": [0, 1], "n_samples": 120}


def _run(**kwargs):
    models = {"SVC": ("SVC", GRID)}
    return run_benchmark(models, ["two_curves"], **SETTINGS, **kwargs)


def test_halving_picks_settings_of_the_grid_and_repeats():
    first = _run(search="halving", feature_scaling=["none", "standard"])
    assert first["error"].eq("").all()
    assert first["n_settings"].tolist() == [30, 30]
    for best in first["best_params"]:
        assert best["C"] in GRID["C"]
        assert best["gamma"] in GRID["gamma"]
        assert best["feature_scaling"] in ("none", "standard")
    second = _run(search="halving", feature_scaling=["none", "standard"])
    assert first["test_score"].tolist() == second["test_score"].tolist()
    assert first["best_params"].tolist() == second["best_params"].tolist()


class _CountingSVC(SVC):
    fitted: list = []

    def fit(self, X, y, sample_weight=None):
        self.fitted.append(len(y))
        return super().fit(X, y, sample_weight)


def test_halving_trains_on_less_data():
    work = {}
    for method in ("grid", "halving"):
        _CountingSVC.fitted = []
        run_benchmark(
            {"SVC": (_CountingSVC(), GRID)},
            ["two_curves"],
            search=method,
            seeds=[0],
            n_samples=120,
        )
        work[method] = sum(_CountingSVC.fitted)
    assert work["halving"] < work["grid"] / 2


def test_the_search_is_part_of_the_record(tmp_path):
    path = tmp_path / "runs.csv"
    _run(search="halving", results_path=path)
    with pytest.raises(ValueError, match="search"):
        _run(results_path=path)
    _run(results_path=tmp_path / "grid.csv")
    with pytest.raises(ValueError, match="search"):
        _run(search="halving", results_path=tmp_path / "grid.csv")


def test_command_line_and_wrong_name(capsys):
    arguments = ["--models", "SVC", "--datasets", "two_curves", "--seeds", "1"]
    assert main([*arguments, "--search", "halving"]) == 0
    with pytest.raises(ValueError, match="halving"):
        _run(search="random")
