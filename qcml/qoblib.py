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
variables than can be simulated; their files can still be read.
"""

from __future__ import annotations

import logging
import lzma
import shutil
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from qcml.instances import Instance, _market_split_cost
from qcml.operators import PauliSum
from qcml.problems import independent_set, qubo

__all__ = ["SMALL", "load", "read_graph", "read_market_split", "read_qubo"]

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
    path = Path(root) / relative
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{path} is missing; use download=True")
        logger.info("Downloading %s", URL + relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            part = Path(tmp) / path.name
            url = URL + relative
            with urllib.request.urlopen(url) as response, open(part, "wb") as file:
                shutil.copyfileobj(response, file)
            part.rename(path)
    reader = read_market_split if relative.endswith(".dat") else read_graph
    return reader(path)
