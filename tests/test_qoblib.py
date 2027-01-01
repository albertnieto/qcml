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

"""The QOBLIB readers, on small files written in its formats (no network)."""

from __future__ import annotations

import gzip
import io
import lzma
from itertools import product

import numpy as np
import pytest

from qcml import qoblib


def answers(n):
    return np.array(list(product((0, 1), repeat=n)))


def test_read_market_split(tmp_path):
    path = tmp_path / "a.dat"
    path.write_text("# comment\n\n2 3\n 4 5 6 9\n 1 2 3 3\n")
    instance = qoblib.read_market_split(path)
    a, b = np.array([[4, 5, 6], [1, 2, 3]]), np.array([9, 3])
    expected = [np.sum((b - a @ x) ** 2) for x in answers(3)]
    np.testing.assert_allclose(instance.cost.diagonal(), expected)


def test_read_market_split_wrong_size(tmp_path):
    path = tmp_path / "a.dat"
    path.write_text("2 3\n4 5 6 9\n")
    with pytest.raises(ValueError, match="rows"):
        qoblib.read_market_split(path)


def test_read_graph(tmp_path):
    path = tmp_path / "a.gph"
    path.write_text("c triangle and one node\np edge 4 3\ne 1 2\ne 2 3\ne 1 3\n")
    instance = qoblib.read_graph(path)
    assert instance.n_qubits == 4
    assert instance.optimum == -2
    path.write_text("e 1 2\n")
    with pytest.raises(ValueError, match="p edge"):
        qoblib.read_graph(path)


@pytest.mark.parametrize("name", ["a.qs", "a.qs.xz"])
def test_read_qubo(tmp_path, name):
    text = "# ObjectiveOffset 7\n# Vars Non-zeros\n2 3\n1 1 -3\n1 2 2\n2 2 1\n"
    path = tmp_path / name
    opener = lzma.open if name.endswith("xz") else open
    with opener(path, "wt") as file:
        file.write(text)
    values = qoblib.read_qubo(path).cost.diagonal()
    # x = 00, 01, 10, 11: the off-diagonal entry counts twice
    np.testing.assert_allclose(values, [7, 8, 4, 9])


def test_load_downloads_once(tmp_path, monkeypatch):
    calls = []

    def fake(url):
        calls.append(url)
        return io.BytesIO(b"p edge 2 1\ne 1 2\n")

    monkeypatch.setattr("urllib.request.urlopen", fake)
    with pytest.raises(FileNotFoundError, match="download=True"):
        qoblib.load("farm", root=tmp_path)
    for _ in range(2):
        instance = qoblib.load("farm", root=tmp_path, download=True)
    assert instance.optimum == -1
    assert calls == [qoblib.URL + qoblib.SMALL["farm"]]


def test_load_unknown_name(tmp_path):
    with pytest.raises(ValueError, match="unknown instance"):
        qoblib.load("nothing", root=tmp_path)


PRICES = (
    "# comment\n0 A 10\n0 B 20\n0 C 5\n1 A 11\n1 B 19\n1 C 5\n2 A 12.1\n2 B 19\n2 C 6\n"
)


def test_load_portfolio(tmp_path):
    folder = tmp_path / "06-portfolio/instances/po_tiny"
    folder.mkdir(parents=True)
    with gzip.open(folder / "stock_prices.txt.gz", "wt") as file:
        file.write(PRICES)
    instance = qoblib.load_portfolio("tiny", root=tmp_path, budget=1)
    assert instance.data["symbols"] == ["A", "B", "C"]
    # returns: A 0.1, 0.1; B -0.05, 0; C 0, 0.2; summed over the two days
    np.testing.assert_allclose(instance.data["returns"], [0.2, -0.05, 0.2])
    np.testing.assert_allclose(instance.data["covariance"][0], [0, 0, 0], atol=1e-15)
    mu, c = instance.data["returns"], instance.data["covariance"]
    best = min(c[i, i] - mu[i] for i in range(3))
    assert instance.optimum == pytest.approx(best)
    two = qoblib.load_portfolio("tiny", root=tmp_path, assets=["C", "A"], budget=1)
    assert two.n_qubits == 2
    for options, match in [
        ({"assets": ["Z"]}, "unknown symbols"),
        ({"assets": 1}, "2 to 24"),
        ({"budget": 3}, "budget"),
        ({"risk_aversion": -1}, "risk_aversion"),
    ]:
        with pytest.raises(ValueError, match=match):
            qoblib.load_portfolio("tiny", root=tmp_path, **options)


def test_read_prices_with_a_missing_day(tmp_path):
    path = tmp_path / "p.txt"
    path.write_text("0 A 1\n0 B 1\n1 A 1\n")
    with pytest.raises(ValueError, match="no price"):
        qoblib.read_prices(path)
