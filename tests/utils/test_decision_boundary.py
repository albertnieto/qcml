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
"""Checks of :func:`qcml.utils.visualization.dataset.plot_decision_boundary`."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.svm import SVC

plt = pytest.importorskip("matplotlib.pyplot")
pytest.importorskip("seaborn")

from qcml.utils.visualization.dataset import plot_decision_boundary  # noqa: E402


@pytest.mark.parametrize(
    "labels", [(0, 1), (-1, 1), (1, 2), (3, 7), (0, 1, 2), ("a", "b")]
)
def test_every_class_region_has_its_own_colour(labels):
    X = np.random.default_rng(0).uniform(-1, 1, (90, 2))
    cuts = np.linspace(-1, 1, len(labels) + 1)[1:-1]
    y = np.array(labels)[np.searchsorted(cuts, X[:, 0])]
    palette = [(1, 0, 0), (0, 0, 1), (0, 1, 0)][: len(labels)]
    fig, ax = plt.subplots()
    model = SVC().fit(X, y)
    plot_decision_boundary(X, y, model, ax, palette)
    filled = ax.collections[0]
    # the middle of each class's strip must be filled, each with its own colour
    edges = np.linspace(-1, 1, len(labels) + 1)
    points = np.column_stack([(edges[:-1] + edges[1:]) / 2, np.zeros(len(labels))])
    assert list(model.predict(points)) == list(labels)
    colours = [
        tuple(colour)
        for point in points
        for colour, path in zip(filled.get_facecolor(), filled.get_paths(), strict=True)
        if len(path.vertices) and path.contains_point(point)
    ]
    assert len(colours) == len(set(colours)) == len(labels)
    plt.close(fig)
