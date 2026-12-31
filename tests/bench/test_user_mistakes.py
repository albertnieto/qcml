# Copyright 2026 Albert Nieto

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Stale results and bad arguments are reported (issues #8 and #18)."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from sklearn.svm import SVC

from qcml.bench import GridSearch, run_benchmark
from qcml.bench.benchmark import main


def _data():
    X = np.random.default_rng(0).uniform(-1, 1, (24, 4))
    return X, np.where(X[:, 0] + X[:, 1] > 0, 1, -1)


def _search(path, y, C):
    search = GridSearch([SVC], {"C": [C]}, results_path=str(path))
    results = search.run(datasets=[{"name": "d", "X": _data()[0], "y": y}])
    return results, search.summary_


def test_grid_search_skips_only_the_same_run(tmp_path, caplog):
    y = _data()[1]
    _search(tmp_path, y, 1)
    with caplog.at_level(logging.WARNING):
        assert _search(tmp_path, y, 1)[0] == [[]]
    assert "Skipping" in caplog.text
    # new labels, then a new grid: both run again and keep the old file
    for labels, C in ((-y, 1), (-y, 100)):
        results, summary = _search(tmp_path, labels, C)
        assert len(results[0]) == 1
        assert summary[0]["best_params"] == {"C": C}
    assert (tmp_path / "SVC-d_best-hypa.csv.old").exists()


def test_a_result_file_without_fingerprint_is_not_trusted(tmp_path):
    y = _data()[1]
    (tmp_path / "SVC-d_best-hypa.csv").write_text("from an older qcml\n")
    assert len(_search(tmp_path, y, 1)[0][0]) == 1
    assert (tmp_path / "SVC-d_best-hypa.csv.old").read_text().startswith("from")


def test_an_empty_grid_is_an_error(tmp_path):
    search = GridSearch([SVC], {SVC: {"C": []}}, results_path=str(tmp_path))
    with pytest.raises(ValueError, match="at least one value"):
        search.run(X=_data()[0], y=_data()[1])


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--models", "NoSuchModel"], "Unknown model"),
        (["--seeds", "0"], "at least one seed"),
        (["--metrics", "bogus"], "Unknown metric"),
        (["--output", "/nonexistent/x.csv"], "does not exist"),
        (["--time-limit", "-1"], "above 0"),
        (["--csv-data", "/nonexistent/data.csv"], "data.csv"),
    ],
)
def test_command_line_mistakes_are_one_line(arguments, message, capsys):
    base = [] if "--models" in arguments else ["--models", "SVC"]
    with pytest.raises(SystemExit) as error:
        main(base + arguments)
    assert error.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("text", ["a,b,label\n1,2,1\n", "1,2,cat\n", "1\n2\n"])
def test_command_line_bad_csv_file(tmp_path, capsys, text):
    path = tmp_path / "data.csv"
    path.write_text(text)
    with pytest.raises(SystemExit):
        main(["--models", "SVC", "--csv-data", str(path)])
    assert "Cannot read" in capsys.readouterr().err


def test_seeds_can_be_a_number():
    table = run_benchmark(["SVC"], ["linearly_separable"], seeds=2, n_samples=20)
    assert sorted(table["seed"]) == [0, 1]


def test_command_line_reports_an_unknown_backend_in_one_message(capsys):
    with pytest.raises(SystemExit) as error:
        main(["--models", "SVC", "--datasets", "two_curves", "--backend", "nope"])
    assert error.value.code == 2
    assert "nope" in capsys.readouterr().err


@pytest.mark.parametrize(
    "arguments",
    [
        ["--cv", "1"],
        ["--n-samples", "-5"],
        ["--n-samples", "0"],
        ["--n-jobs", "0"],
        ["--outer-cv", "1"],
    ],
)
def test_command_line_rejects_impossible_numbers(arguments, capsys):
    with pytest.raises(SystemExit) as error:
        main(
            ["--models", "SVC", "--datasets", "two_curves", "--seeds", "1", *arguments]
        )
    assert error.value.code == 2
    assert "must" in capsys.readouterr().err


def test_grid_search_never_overwrites_a_backup(tmp_path):
    X = np.random.default_rng(0).uniform(-1, 1, (30, 3))
    y = (X[:, 0] > 0).astype(int)
    for C in (1.0, 2.0, 3.0):
        search = GridSearch([SVC], {"C": [C]}, results_path=str(tmp_path))
        search.run(datasets=[{"name": "d", "X": X, "y": y}])
    backups = sorted(p.name.split(".csv")[1] for p in tmp_path.rglob("*.old*"))
    assert backups == [".old", ".old2"]


def test_a_mistake_in_an_experiment_file_is_a_message_not_a_traceback(tmp_path, capsys):
    path = tmp_path / "experiment.toml"
    path.write_text('models = ["SVC"]\ndatasets = ["two_curves"]\ncv = 1\n')
    with pytest.raises(SystemExit) as error:
        main(["--experiment", str(path)])
    assert error.value.code == 2
    assert "cv must be at least 2" in capsys.readouterr().err


def test_merging_a_missing_file_is_a_message_not_a_traceback(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        main(["--merge", str(tmp_path / "nothing.csv")])
    assert error.value.code == 2
    assert "nothing.csv" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["ordered", "cost"])
def test_a_yes_or_no_setting_must_be_a_boolean(name):
    with pytest.raises(ValueError, match=name):
        run_benchmark(["SVC"], ["circles"], seeds=1, n_samples=20, **{name: "false"})


def test_command_line_refuses_datasets_with_csv_data(tmp_path, capsys):
    path = tmp_path / "d.csv"
    path.write_text("0.1,0\n0.2,1\n" * 10, encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["--csv-data", str(path), "--datasets", "moons", "--models", "SVC"])
    assert "--datasets" in capsys.readouterr().err


def test_command_line_refuses_two_csv_files_with_the_same_name(tmp_path, capsys):
    paths = []
    for folder in ("a", "b"):
        path = tmp_path / folder / "data.csv"
        path.parent.mkdir()
        path.write_text("0.1,0\n0.2,1\n" * 10, encoding="utf-8")
        paths.append(str(path))
    with pytest.raises(SystemExit):
        main(["--csv-data", *paths, "--models", "SVC", "--seeds", "1", "--cv", "2"])
    assert "data.csv" in capsys.readouterr().err
