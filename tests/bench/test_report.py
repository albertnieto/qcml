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
"""The results format and the report."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from qcml.bench import (
    compare_backends,
    learning_curve,
    load_results,
    run_benchmark,
    write_report,
)
from qcml.bench.benchmark import main


@pytest.fixture
def saved(tmp_path):
    path = tmp_path / "runs.csv"
    table = run_benchmark(
        ["SVC", "LinearSVC", "Perceptron"],
        ["two_curves", "moons", "circles"],
        seeds=[0, 1],
        n_samples=40,
        results_path=path,
        feature_scaling=["none", "standard"],
        metrics=["f1"],
    )
    return path, table


def test_a_saved_file_reads_back(saved):
    path, table = saved
    read = load_results(path)
    assert read["best_params"].tolist() == table["best_params"].tolist()
    assert read["test_score"].tolist() == pytest.approx(table["test_score"].tolist())
    assert json.loads(path.with_suffix(".meta.json").read_text())["format"] == 1
    json.loads(pd.read_csv(path)["best_params"][0])  # JSON in the file


def test_old_and_new_files(tmp_path, saved):
    path, _ = saved
    old = pd.read_csv(path)
    old["best_params"] = "{'C': 1}"  # how files looked before format 1
    old.to_csv(path, index=False)
    assert load_results(path)["best_params"][0] == {"C": 1}
    record = path.with_suffix(".meta.json")
    data = json.loads(record.read_text())
    record.write_text(json.dumps({**data, "format": 99}))
    with pytest.raises(ValueError, match="update qcml"):
        load_results(path)
    pd.DataFrame({"a": [1]}).to_csv(tmp_path / "other.csv")
    with pytest.raises(ValueError, match="not a results file"):
        load_results(tmp_path / "other.csv")


def test_report_with_plots(saved, tmp_path):
    pytest.importorskip("matplotlib")
    path, _ = saved
    text = write_report(path, tmp_path / "report").read_text()
    for part in ("Test scores", "## f1", "Cost per run", "Ranking", "How it was run"):
        assert part in text
    pictures = sorted((tmp_path / "report").glob("*.png"))
    assert len(pictures) == 3
    assert all(f"]({p.name})" in text for p in pictures)


def test_report_keeps_conditions_and_sizes_apart(tmp_path):
    pytest.importorskip("matplotlib")
    sizes = learning_curve(["SVC"], ["two_curves"], [10, 20], seeds=[0], n_samples=40)
    text = write_report(sizes, tmp_path / "a").read_text()
    assert "| dataset | n_train | SVC |" in text
    both = compare_backends(
        ["SVC"], ["two_curves"], {"x": None, "y": None}, seeds=[0], n_samples=40
    )
    text = write_report(both, tmp_path / "b").read_text()
    assert "| dataset | condition | SVC |" in text
    assert list((tmp_path / "b").glob("*.png"))


def test_failed_runs_are_listed(tmp_path):
    def broken(n_samples, random_state):
        raise ValueError("no | data")

    table = run_benchmark(["SVC"], {"bad": broken}, seeds=[0])
    text = write_report(table, tmp_path, plots=False).read_text()
    assert "Failed runs" in text
    assert "no \\| data" in text
    with pytest.raises(ValueError, match="no results"):
        write_report(table.iloc[:0], tmp_path)


def test_command_line(tmp_path):
    pytest.importorskip("matplotlib")
    arguments = ["--models", "SVC", "--datasets", "two_curves", "--seeds", "1"]
    arguments += ["--output", str(tmp_path / "r.csv")]
    assert main([*arguments, "--report", str(tmp_path / "out")]) == 0
    assert "How it was run" in (tmp_path / "out" / "report.md").read_text()
