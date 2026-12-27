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

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsRegressor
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


def test_halving_never_trains_on_one_class_only():
    # seed 1 failed with "got 1 class" (#22)
    result = run_benchmark(
        ["SVC"], ["linearly_separable"], seeds=range(5), search="halving"
    )
    assert result["error"].eq("").all()


def test_halving_keeps_a_very_rare_class():
    X = np.random.default_rng(0).uniform(-1, 1, (120, 3))
    y = np.where(np.arange(120) % 15 == 0, 1, 0)
    result = run_benchmark(["SVC"], {"rare": (X, y)}, seeds=range(5), search="halving")
    assert result["error"].eq("").all()


def test_halving_trains_on_enough_samples_for_neighbours():
    grid = {"n_neighbors": [3, 5, 7, 9, 11], "weights": ["uniform", "distance"]}
    result = run_benchmark(
        {"knn": (KNeighborsRegressor(), grid)},
        ["friedman1"],
        task="regression",
        seeds=range(3),
        search="halving",
    )
    assert result["error"].eq("").all()


def test_halving_on_data_in_time_order_keeps_both_classes():
    X = np.random.default_rng(0).uniform(-1, 1, (160, 3))
    y = (np.arange(160) // 20) % 2  # long runs of one class
    result = run_benchmark(
        ["SVC"], {"runs": (X, y)}, seeds=[0], ordered=True, search="halving"
    )
    assert result["error"].eq("").all()


def test_halving_works_with_very_few_samples():
    # scikit-learn wants 3 folds * 2 * 3 classes = 18 samples; there are 15
    result = run_benchmark(
        ["SVC"], ["iris"], seeds=range(4), n_samples=20, search="halving"
    )
    assert (result["error"] == "").all(), result["error"].iloc[0]


@pytest.mark.parametrize("search", ["grid", "halving"])
def test_more_neighbours_than_samples_is_not_tried(search):
    result = run_benchmark(
        ["KNeighborsClassifier"], ["moons"], seeds=[0], n_samples=20, search=search
    ).iloc[0]
    full = run_benchmark(
        ["KNeighborsClassifier"], ["moons"], seeds=[0], n_samples=60, search=search
    ).iloc[0]
    assert result["error"] == ""
    assert result["best_params"]["n_neighbors"] <= 10  # the training part of a fold
    assert 0 < result["n_settings"] < full["n_settings"]


def test_a_grid_where_no_setting_fits_still_reports_the_error():
    spec = ("KNeighborsClassifier", {"n_neighbors": [50]})
    result = run_benchmark({"knn": spec}, ["moons"], seeds=[0], n_samples=20)
    assert "n_neighbors" in result.iloc[0]["error"]
