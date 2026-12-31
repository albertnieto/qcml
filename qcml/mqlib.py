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

"""Read instance files of MQLib, a library of MaxCut and QUBO heuristics.

Source of the file format and of the two objectives:
https://github.com/MQLib/MQLib at commit
``585496274af5abb0849d0d47e135496b4688680b``: ``src/problem/instance.cpp``
(``Instance::Load``), and ``PopulateFromAssignments`` in
``src/heuristics/maxcut/max_cut_simple_solution.cpp`` and
``src/heuristics/qubo/qubo_simple_solution.cpp``. MQLib maximizes; the cost
returned here is minus its objective, to be minimized.

The file does not say which of the two problems it is, so the caller does.
MQLib keeps its instances in a separate store; qcml does not download them, and
most are too large to simulate.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from qcml.instances import Instance
from qcml.problems import maxcut, qubo

__all__ = ["read_mqlib"]


def read_mqlib(path: str | Path, problem: str) -> Instance:
    """Read one file: ``n m``, then ``m`` lines ``i j value``, counted from 1.

    As in MQLib, lines starting with ``#`` are skipped. ``"maxcut"``: the value
    is an edge weight and a self-loop counts for nothing. ``"qubo"``: the value
    is an entry of the symmetric matrix ``Q`` and the objective is ``x^T Q x``,
    so an off-diagonal entry counts twice; entries of the same pair add up, and
    the last diagonal entry of a variable replaces earlier ones.

    Args:
        path: The instance file.
        problem: ``"maxcut"`` or ``"qubo"``.

    Returns:
        An :class:`~qcml.instances.Instance` whose cost is minus the objective.

    Raises:
        ValueError: For another ``problem``, a number outside ``1..n``, or a
            number of lines that differs from ``m``.
    """
    if problem not in ("maxcut", "qubo"):
        raise ValueError(f"problem must be 'maxcut' or 'qubo', got {problem!r}")
    with open(path) as file:
        rows = [line.split() for line in file if not line.startswith("#")]
    rows = [row for row in rows if row]
    n, m = int(rows[0][0]), int(rows[0][1])
    if len(rows) - 1 != m:
        raise ValueError(f"{path}: expected {m} lines, got {len(rows) - 1}")
    entries = [(int(i) - 1, int(j) - 1, float(v)) for i, j, v in rows[1:]]
    if any(not (0 <= i < n and 0 <= j < n) for i, j, _ in entries):
        raise ValueError(f"{path}: a number is outside 1..{n}")
    if problem == "maxcut":
        edges = [(i, j, v) for i, j, v in entries if i != j]
        return Instance("mqlib_maxcut", maxcut(edges, n), data={"edges": edges})
    q = np.zeros((n, n))
    diagonal = np.zeros(n)
    for i, j, value in entries:
        if i == j:
            diagonal[i] = value
        else:
            q[i, j] += value
            q[j, i] += value
    np.fill_diagonal(q, diagonal)
    return Instance("mqlib_qubo", qubo(-q), data={"Q": q})
