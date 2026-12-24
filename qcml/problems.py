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

"""Standard problems written as :class:`~qcml.operators.PauliSum` costs.

Every cost is something to *minimize*. A bit ``x`` of the answer and the letter
``Z`` are related by ``x = (1 - Z) / 2``: bit 0 is ``Z = +1``, bit 1 is
``Z = -1``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from qcml.operators import PauliSum

__all__ = [
    "heisenberg",
    "independent_set",
    "ising",
    "maxcut",
    "qubo",
    "transverse_field_ising",
]


def _word(n: int, letters: dict[int, str]) -> str:
    return "".join(letters.get(q, "I") for q in range(n))


def _neighbours(n: int, periodic: bool) -> list[tuple[int, int]]:
    if n < 1:
        raise ValueError(f"the chain needs at least 1 qubit, got {n}")
    if periodic and n < 3:
        raise ValueError(f"a periodic chain needs at least 3 qubits, got {n}")
    return [(i, (i + 1) % n) for i in range(n if periodic else n - 1)]


def transverse_field_ising(
    n_qubits: int, coupling: float = 1.0, field: float = 1.0, periodic: bool = False
) -> PauliSum:
    """``H = -coupling * sum Z_i Z_{i+1} - field * sum X_i`` on a chain.

    Args:
        n_qubits: Length of the chain.
        coupling: Strength between neighbours.
        field: Strength of the sideways field.
        periodic: Also couple the last qubit to the first.
    """
    n = n_qubits
    terms = [
        (_word(n, {i: "Z", j: "Z"}), -coupling) for i, j in _neighbours(n, periodic)
    ]
    terms += [(_word(n, {i: "X"}), -field) for i in range(n)]
    return PauliSum(terms, n)


def heisenberg(
    n_qubits: int,
    jx: float = 1.0,
    jy: float = 1.0,
    jz: float = 1.0,
    field: float = 0.0,
    periodic: bool = False,
) -> PauliSum:
    """``H = sum (jx XX + jy YY + jz ZZ) + field * sum Z_i`` on a chain."""
    n = n_qubits
    terms = [
        (_word(n, {i: letter, j: letter}), strength)
        for i, j in _neighbours(n, periodic)
        for letter, strength in (("X", jx), ("Y", jy), ("Z", jz))
    ]
    terms += [(_word(n, {i: "Z"}), field) for i in range(n)]
    return PauliSum(terms, n)


def ising(
    fields: Sequence[float],
    couplings: dict[tuple[int, int], float],
    constant: float = 0.0,
) -> PauliSum:
    """``sum h_i Z_i + sum J_ij Z_i Z_j + constant``.

    Args:
        fields: One ``h_i`` per qubit.
        couplings: ``{(i, j): J_ij}``.
        constant: Added to every energy.

    Raises:
        ValueError: If a coupling names a missing or repeated qubit.
    """
    n = len(fields)
    terms = [("I" * n, constant)]
    terms += [(_word(n, {i: "Z"}), h) for i, h in enumerate(fields)]
    for (i, j), strength in couplings.items():
        if i == j or not (0 <= i < n and 0 <= j < n):
            raise ValueError(f"coupling ({i}, {j}) does not fit {n} qubits")
        terms.append((_word(n, {i: "Z", j: "Z"}), strength))
    return PauliSum(terms, n)


def _edges(edges, n_nodes: int | None) -> tuple[list[tuple[int, int, float]], int]:
    full = [(e[0], e[1], e[2] if len(e) == 3 else 1.0) for e in edges]
    if n_nodes is None:
        n_nodes = max((max(i, j) for i, j, _ in full), default=-1) + 1
    for i, j, _ in full:
        if i == j or not (0 <= i < n_nodes and 0 <= j < n_nodes):
            raise ValueError(f"edge ({i}, {j}) does not fit {n_nodes} nodes")
    return full, n_nodes


def maxcut(edges: Sequence[tuple], n_nodes: int | None = None) -> PauliSum:
    """Split the nodes of a graph in two so that many edges join the two parts.

    The energy of a split is minus the total weight of the edges it cuts.

    Args:
        edges: ``(i, j)`` or ``(i, j, weight)``.
        n_nodes: Number of nodes (default: the largest node number plus one).

    Example:
        >>> from qcml.problems import maxcut
        >>> float(maxcut([(0, 1), (1, 2), (0, 2)]).diagonal().min())
        -2.0
    """
    full, n = _edges(edges, n_nodes)
    terms = []
    for i, j, weight in full:
        terms += [(_word(n, {i: "Z", j: "Z"}), weight / 2), ("I" * n, -weight / 2)]
    return PauliSum(terms, n)


def qubo(matrix) -> PauliSum:
    """Minimize ``x^T Q x`` over bits ``x`` (each 0 or 1).

    Args:
        matrix: The square matrix ``Q``; it need not be symmetric.

    Raises:
        ValueError: If ``matrix`` is not square.
    """
    q = np.asarray(matrix, dtype=float)
    if q.ndim != 2 or q.shape[0] != q.shape[1]:
        raise ValueError(f"Q must be a square matrix, got shape {q.shape}")
    n = len(q)
    terms = []
    for i in range(n):
        for j in range(n):
            if i == j:
                terms += [("I" * n, q[i, i] / 2), (_word(n, {i: "Z"}), -q[i, i] / 2)]
                continue
            quarter = q[i, j] / 4
            terms += [
                ("I" * n, quarter),
                (_word(n, {i: "Z"}), -quarter),
                (_word(n, {j: "Z"}), -quarter),
                (_word(n, {i: "Z", j: "Z"}), quarter),
            ]
    return PauliSum(terms, n)


def independent_set(
    edges: Sequence[tuple], n_nodes: int | None = None, penalty: float = 2.0
) -> PauliSum:
    """Choose as many nodes as possible with no edge between two chosen ones.

    The energy of a valid choice is minus the number of chosen nodes.

    Args:
        edges: Pairs ``(i, j)``.
        n_nodes: Number of nodes (default: the largest node number plus one).
        penalty: Added for each edge inside the choice; must be above 1.
    """
    if penalty <= 1:
        raise ValueError(f"penalty must be above 1, got {penalty}")
    full, n = _edges(edges, n_nodes)
    q = -np.eye(n)
    for i, j, _ in full:
        q[i, j] += penalty
    return qubo(q)
