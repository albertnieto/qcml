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

"""Read instances of QOBLIB, the Quantum Optimization Benchmarking Library.

Source of the data and of the file formats:
https://github.com/ZIB-AOPT/QOBLIB at commit
``55384509a610f040bea517a6c16079ce5c4edf0d``, described by Koch et al.,
arXiv:2504.03832v2. The instances are licensed under CC BY 4.0: cite them when
you use them. qcml does not ship them; :func:`load` downloads one file.

Only the instances small enough to simulate are listed in :data:`SMALL`. The
low autocorrelation sequences of QOBLIB need no file:
:func:`qcml.instances.labs` is the same cost. (QOBLIB's own QUBO files for them
add one extra variable per product.) The other problem classes need more
variables than can be simulated; their files can still be read. The stock
prices of the portfolio class can also be used on their own, see
:func:`load_portfolio`.
"""

from __future__ import annotations

import gzip
import logging
import lzma
import shutil
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from qcml.instances import Instance, _market_split_cost, _portfolio_cost
from qcml.operators import PauliSum
from qcml.problems import independent_set, qubo

__all__ = [
    "SMALL",
    "load",
    "load_portfolio",
    "read_graph",
    "read_market_split",
    "read_prices",
    "read_qubo",
]

logger = logging.getLogger(__name__)

COMMIT = "55384509a610f040bea517a6c16079ce5c4edf0d"
URL = f"https://raw.githubusercontent.com/ZIB-AOPT/QOBLIB/{COMMIT}/"

_MARKET_SPLIT = "01-marketsplit/instances/"
_GRAPHS = "07-independentset/instances/"

#: Name to file, for the instances of at most 28 variables.
SMALL: dict[str, str] = {
    **{
        f"ms_03_{name}": f"{_MARKET_SPLIT}ms_03_{name}.dat"
        for name in [
            "050_002",
            "050_005",
            "050_007",
            "050_009",
            "100_001",
            "100_012",
            "100_019",
            "100_022",
            "200_050",
            "200_068",
            "200_161",
            "200_177",
        ]
    },
    "farm": _GRAPHS + "farm.gph",
    "mammalia-kangaroo-interactions": _GRAPHS + "mammalia-kangaroo-interactions.gph",
    "johnson8-2-4": _GRAPHS + "johnson8-2-4.gph",
}


def _lines(path: str | Path, comment: str) -> list[str]:
    path = Path(path)
    opener = lzma.open if path.suffix == ".xz" else open
    with opener(path, "rt") as file:
        lines = [line.strip() for line in file]
    return [line for line in lines if line and not line.startswith(comment)]


def read_market_split(path: str | Path) -> Instance:
    """A market split file: ``m n``, then ``m`` rows of ``n`` entries and ``b``.

    The cost is ``sum (b - A x)**2``, the QUBO model of QOBLIB; 0 on solutions.

    Args:
        path: A ``.dat`` file of ``01-marketsplit/instances``.

    Raises:
        ValueError: If the rows do not have the size the first line says.
    """
    lines = _lines(path, "#")
    m, n = (int(v) for v in lines[0].split())
    rows = np.array([[int(v) for v in line.split()] for line in lines[1:]])
    if rows.shape != (m, n + 1):
        raise ValueError(f"{path}: expected {m} rows of {n + 1} numbers")
    a, b = rows[:, :n], rows[:, n]
    cost = _market_split_cost(a, b)
    return Instance("qoblib_market_split", cost, data={"A": a, "b": b})


def read_graph(path: str | Path, *, penalty: float = 2.0) -> Instance:
    """A graph file (``p edge n m`` and ``e i j`` lines) as an independent set.

    The cost is :func:`qcml.problems.independent_set`; with the default penalty
    it is the QUBO model of QOBLIB with the sign turned, to be minimized.

    Args:
        path: A ``.gph`` file of ``07-independentset/instances``.
        penalty: Cost of an edge inside the set; above 1.

    Raises:
        ValueError: If there is no ``p`` line.
    """
    n, edges = 0, []
    for line in _lines(path, "c"):
        kind, *values = line.split()
        if kind == "p":
            n = int(values[1])
        elif kind == "e":
            edges.append((int(values[0]) - 1, int(values[1]) - 1))
    if not n:
        raise ValueError(f"{path}: no 'p edge n m' line")
    cost = independent_set(edges, n, penalty)
    return Instance("qoblib_independent_set", cost, data={"edges": edges})


def read_qubo(path: str | Path) -> Instance:
    """A ``.qs`` or ``.qs.xz`` QUBO file of any QOBLIB problem class.

    The file lists ``i j value`` for the upper half of a symmetric matrix ``Q``,
    counted from 1, so the cost is ``x^T Q x`` plus the ``ObjectiveOffset`` of
    the header. All are written to be minimized.

    Args:
        path: The file, plain or compressed with xz.

    Raises:
        ValueError: If the number of entries differs from the header.
    """
    path = Path(path)
    opener = lzma.open if path.suffix == ".xz" else open
    offset, rows = 0.0, []
    with opener(path, "rt") as file:
        for line in file:
            words = line.split()
            if line.startswith("#"):
                if "ObjectiveOffset" in words:
                    offset = float(words[-1])
            elif words:
                rows.append(words)
    n, n_entries = int(rows[0][0]), int(rows[0][1])
    if len(rows) - 1 != n_entries:
        raise ValueError(f"{path}: expected {n_entries} entries, got {len(rows) - 1}")
    q = np.zeros((n, n))
    for i, j, value in rows[1:]:
        q[int(i) - 1, int(j) - 1] = q[int(j) - 1, int(i) - 1] = float(value)
    cost = qubo(q) + PauliSum([("I" * n, offset)], n)
    return Instance("qoblib_qubo", cost, data={"Q": q, "offset": offset})


def _fetch(relative: str, root: str | Path, download: bool) -> Path:
    path = Path(root) / relative
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{path} is missing; use download=True")
        url = URL + relative
        logger.info("Downloading %s", url)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            part = Path(tmp) / path.name
            with urllib.request.urlopen(url) as response, open(part, "wb") as file:
                shutil.copyfileobj(response, file)
            part.rename(path)
    return path


def read_prices(path: str | Path) -> tuple[list[str], np.ndarray]:
    """A ``stock_prices.txt`` or ``.gz`` file: lines ``day symbol price``.

    Args:
        path: A file of ``06-portfolio/instances``.

    Returns:
        The symbols, in the order of the file, and the prices with shape
        ``(days, symbols)``.

    Raises:
        ValueError: If a symbol has no price on some day.
    """
    opener = gzip.open if Path(path).suffix == ".gz" else open
    prices: dict[tuple[int, str], float] = {}
    symbols: dict[str, None] = {}
    with opener(path, "rt") as file:
        for line in file:
            if line.strip() and not line.startswith("#"):
                day, symbol, price = line.split()
                prices[int(day), symbol] = float(price)
                symbols[symbol] = None
    days = sorted({day for day, _ in prices})
    if len(prices) != len(days) * len(symbols):
        raise ValueError(f"{path}: some symbols have no price on some day")
    table = np.array([[prices[day, s] for s in symbols] for day in days])
    return list(symbols), table


def load_portfolio(
    name: str = "a010_t10_orig",
    *,
    assets: int | list[str] | None = None,
    budget: int | None = None,
    risk_aversion: float = 1.0,
    root: str | Path = "data/qoblib",
    download: bool = False,
) -> Instance:
    """A portfolio to choose from real stock prices of QOBLIB.

    Only the *data* are QOBLIB's. The problem is that of
    :func:`qcml.instances.portfolio` (one period, one bit per asset, ``budget``
    assets), not QOBLIB's multi-period problem with short selling and costs, so
    its solutions cannot be compared with QOBLIB's. Return and covariance are
    the mean and the covariance of the daily returns, times the number of daily
    returns (own design).

    Args:
        name: A folder of ``06-portfolio/instances`` without ``po_``, such as
            ``"a010_t10_orig"`` (10 stocks, 10 days) or ``"a050_t15_orig"``.
        assets: Symbols to choose among, or how many of the first ones of the
            file; default all.
        budget: How many to choose; default half.
        risk_aversion: Weight of the risk; at least 0.
        root: Folder that keeps the downloaded files.
        download: Fetch the file from GitHub if it is not there yet.

    Raises:
        ValueError: For an unknown symbol, more than 24 assets, or a budget that
            does not fit.
        FileNotFoundError: If the file is missing and ``download`` is false.
    """
    relative = f"06-portfolio/instances/po_{name}/stock_prices.txt.gz"
    symbols, prices = read_prices(_fetch(relative, root, download))
    if assets is None:
        assets = len(symbols)
    chosen = symbols[:assets] if isinstance(assets, int) else list(assets)
    if unknown := set(chosen) - set(symbols):
        raise ValueError(f"unknown symbols: {sorted(unknown)}")
    n = len(chosen)
    if not 2 <= n <= 24:
        raise ValueError(f"choose 2 to 24 assets, got {n}")
    budget = n // 2 if budget is None else budget
    if not 0 < budget < n:
        raise ValueError(f"budget must be between 1 and {n - 1}, got {budget}")
    if risk_aversion < 0:
        raise ValueError(f"risk_aversion must be at least 0, got {risk_aversion}")
    table = prices[:, [symbols.index(s) for s in chosen]]
    returns = table[1:] / table[:-1] - 1
    mu = returns.mean(axis=0) * len(returns)
    covariance = np.cov(returns, rowvar=False) * len(returns)
    cost, penalty = _portfolio_cost(mu, covariance, budget, risk_aversion)
    data = {
        "symbols": chosen,
        "returns": mu,
        "covariance": covariance,
        "budget": budget,
        "penalty": penalty,
    }
    return Instance("qoblib_portfolio", cost, data=data)


def load(name: str, *, root: str | Path = "data/qoblib", download: bool = False):
    """One of the small instances, by name.

    Args:
        name: A key of :data:`SMALL`.
        root: Folder that keeps the downloaded files.
        download: Fetch the file from GitHub if it is not there yet.

    Returns:
        The :class:`~qcml.instances.Instance`.

    Raises:
        ValueError: For an unknown name.
        FileNotFoundError: If the file is missing and ``download`` is false.
    """
    if name not in SMALL:
        raise ValueError(f"unknown instance {name!r}; choose one of {list(SMALL)}")
    relative = SMALL[name]
    path = _fetch(relative, root, download)
    reader = read_market_split if relative.endswith(".dat") else read_graph
    return reader(path)
