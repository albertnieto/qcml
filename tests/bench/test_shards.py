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
"""Shards of a benchmark and their merge."""

from __future__ import annotations

import pandas as pd
import pytest

from qcml.bench import merge_results, run_benchmark
from qcml.bench.benchmark import main

SETTINGS = {"n_samples": 40, "seeds": [0, 1, 2]}
MODELS = ["SVC", "LinearSVC"]
DATASETS = ["two_curves", "moons"]


def _shards(folder, count, **extra):
    files = []
    for number in range(1, count + 1):
        files.append(folder / f"part{number}.csv")
        options = {**SETTINGS, **extra}
        run_benchmark(
            MODELS, DATASETS, shard=(number, count), results_path=files[-1], **options
        )
    return files


@pytest.mark.parametrize("count", [2, 4, 5])
def test_together_the_shards_are_the_whole_benchmark(tmp_path, count):
    files = _shards(tmp_path, count)
    sizes = [len(pd.read_csv(f)) for f in files]
    assert sum(sizes) == 12
    assert max(sizes) - min(sizes) <= 2
    if count == 2:  # each model is spread over both
        assert set(pd.read_csv(files[0])["model"]) == set(MODELS)
    merged = merge_results(files, tmp_path / "all.csv")
    whole = run_benchmark(MODELS, DATASETS, **SETTINGS)
    columns = ["model", "dataset", "seed", "test_score", "cv_score"]
    pd.testing.assert_frame_equal(merged[columns], whole[columns])
    # the merged file can be continued, and has nothing left to do
    again = run_benchmark(
        MODELS, DATASETS, results_path=tmp_path / "all.csv", **SETTINGS
    )
    assert again["test_score"].tolist() == whole["test_score"].tolist()


def test_missing_and_mismatched_files_are_refused(tmp_path):
    files = _shards(tmp_path, 2)
    with pytest.raises(ValueError, match="shards \\[2\\] of 2 are missing"):
        merge_results(files[:1])
    assert len(merge_results(files[:1], allow_incomplete=True)) == 6
    other = tmp_path / "other.csv"
    run_benchmark(
        MODELS,
        DATASETS,
        shard=(2, 2),
        results_path=other,
        seeds=[0, 1, 2],
        n_samples=50,
    )
    with pytest.raises(ValueError, match="n_samples"):
        merge_results([files[0], other])
    table = pd.read_csv(files[1])
    table.iloc[1:].to_csv(files[1], index=False)
    with pytest.raises(ValueError, match="1 runs are missing"):
        merge_results(files)
    with pytest.raises(ValueError, match="meta"):
        merge_results([tmp_path / "nothing.csv"])


def test_two_different_scores_for_one_run_are_refused(tmp_path):
    files = _shards(tmp_path, 2)
    copy = tmp_path / "copy.csv"
    table = pd.read_csv(files[0])
    table.loc[0, "test_score"] += 0.1
    table.to_csv(copy, index=False)
    copy.with_suffix(".meta.json").write_text(
        files[0].with_suffix(".meta.json").read_text()
    )
    with pytest.raises(ValueError, match="two different scores"):
        merge_results([*files, copy])


def test_command_line(tmp_path, capsys):
    base = ["--models", "SVC", "--datasets", "two_curves", "--seeds", "2"]
    base += ["--n-samples", "40"]
    files = [str(tmp_path / "a.csv"), str(tmp_path / "b.csv")]
    for number, file in enumerate(files, start=1):
        assert main([*base, "--shard", f"{number}/2", "--output", file]) == 0
    capsys.readouterr()
    assert main(["--merge", *files, "--output", str(tmp_path / "all.csv")]) == 0
    assert "two_curves" in capsys.readouterr().out
    assert len(pd.read_csv(tmp_path / "all.csv")) == 2
    with pytest.raises(SystemExit):
        main([*base, "--shard", "two"])


@pytest.mark.parametrize("shard", [(0, 2), (3, 2)])
def test_wrong_shard_numbers(shard):
    with pytest.raises(ValueError, match="shard"):
        run_benchmark(["SVC"], ["two_curves"], shard=shard)
