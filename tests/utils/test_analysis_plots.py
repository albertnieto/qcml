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
"""Checks of where :class:`GridSearchAnalysis` draws its points."""

from __future__ import annotations

import pandas as pd
import pytest

plt = pytest.importorskip("matplotlib.pyplot")
pytest.importorskip("seaborn")

from qcml.utils.analysis.grid_search import GridSearchAnalysis  # noqa: E402


@pytest.mark.parametrize("container", [list, pd.Series, pd.Index])
@pytest.mark.parametrize("x_labels", [["5", "10", "20"], None])
def test_datasets_are_drawn_in_the_given_order(
    tmp_path, monkeypatch, x_labels, container
):
    datasets = ["blobs_5", "blobs_10", "blobs_20"]
    pd.DataFrame(
        [
            {"experiment_name": e, "classifier": "SVC", "accuracy": a, "params": "{}"}
            for e, a in zip(datasets, [0.9, 0.6, 0.3], strict=True)
        ]
    ).to_csv(tmp_path / "e.csv")
    monkeypatch.setattr(plt, "show", lambda: None)
    plt.close("all")
    analysis = GridSearchAnalysis(str(tmp_path / "e.csv"))
    analysis.plot_dataset_evolution(container(datasets), ["SVC"], x_labels=x_labels)
    axes = plt.gca()
    names = [t.get_text() for t in axes.get_xticklabels()]
    x, y = axes.lines[0].get_data()
    drawn = {names[int(i)]: value for i, value in zip(x, y, strict=True)}
    assert drawn == dict(zip(x_labels or datasets, [0.9, 0.6, 0.3], strict=True))
    plt.close("all")


def test_every_point_stands_above_its_kernel(tmp_path, monkeypatch):
    accuracy = {"rbf": 0.9, "linear": 0.5, "iqp": 0.7, "angle": 0.6}
    pd.DataFrame(
        [
            {
                "experiment_name": "d",
                "classifier": "SVC",
                "accuracy": a,
                "params": "{}",
                "transf_params": str({"kernel_func": f"{k}_kernel"}),
            }
            for k, a in accuracy.items()
        ]
    ).to_csv(tmp_path / "r.csv")
    monkeypatch.setattr(plt, "show", lambda: None)
    plt.close("all")
    analysis = GridSearchAnalysis(str(tmp_path / "r.csv"))
    groups = [["rbf", "linear"], ["iqp", "angle"]]
    analysis.plot_kernel_accuracy_range("d", "SVC", groups)
    axes = plt.gca()
    names = [t.get_text() for t in axes.get_xticklabels()]
    points = [xy for c in axes.collections for xy in c.get_offsets().tolist()]
    drawn = {names[int(x)]: y for x, y in points if y in accuracy.values()}
    assert drawn == accuracy
    plt.close("all")
