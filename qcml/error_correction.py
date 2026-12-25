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
"""Quantum error correction: repetition and surface codes, union-find decoder.

A *code* stores one logical qubit in several data qubits. *Checks* are products
of ``Z`` (or ``X``) on a few data qubits that are measured again and again; a
check that reports 1 (the *syndrome*) shows that an error happened next to it. A
*decoder* guesses from the syndrome which qubits to flip back.

* Surface code: A. Fowler, M. Mariantoni, J. Martinis and A. Cleland, "Surface
  codes: towards practical large-scale quantum computation" (2012,
  arXiv:1208.0928): the planar layout and the measurement circuit of figure 1.
* Decoder: N. Delfosse and N. Nickerson, "Almost-linear time decoding algorithm
  for topological codes" (2017, arXiv:1709.06218), algorithm 1 with the weighted
  growth of section 5, followed by the peeling decoder of N. Delfosse and G. Zemor, "Linear-time maximum likelihood
  decoding of surface codes over the quantum erasure channel" (2017,
  arXiv:1703.01517).

``X`` and ``Z`` errors are decoded separately: ``errors="x"`` uses the ``Z``
checks, ``errors="z"`` the ``X`` checks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

import numpy as np

from qcml.circuits import Circuit

__all__ = [
    "Code",
    "decode",
    "logical_error_rate",
    "repetition_code",
    "surface_code",
    "syndrome",
    "syndrome_circuit",
]


@dataclass(frozen=True)
class Code:
    """A code with separate ``X`` and ``Z`` checks on data qubits.

    Attributes:
        n_qubits: Number of data qubits.
        distance: The fewest errors that change the logical qubit unnoticed.
        z_schedule: For each ``Z`` check, its data qubits in the order in which
            the circuit visits them; ``None`` where there is no neighbour.
        x_schedule: The same for the ``X`` checks.
        logical_z: Data qubits of the logical ``Z``.
        logical_x: Data qubits of the logical ``X``.
    """

    n_qubits: int
    distance: int
    z_schedule: tuple
    x_schedule: tuple
    logical_z: tuple[int, ...]
    logical_x: tuple[int, ...]

    @property
    def z_checks(self) -> tuple[tuple[int, ...], ...]:
        """Data qubits of each ``Z`` check."""
        return tuple(tuple(q for q in s if q is not None) for s in self.z_schedule)

    @property
    def x_checks(self) -> tuple[tuple[int, ...], ...]:
        """Data qubits of each ``X`` check."""
        return tuple(tuple(q for q in s if q is not None) for s in self.x_schedule)


def _check_distance(distance: int) -> int:
    if int(distance) != distance or distance < 2:
        raise ValueError(f"the distance must be an integer above 1, got {distance!r}")
    return int(distance)


def repetition_code(distance: int) -> Code:
    """``distance`` qubits that hold copies of one bit; corrects ``X`` errors only.

    Raises:
        ValueError: With a distance below 2.
    """
    d = _check_distance(distance)
    checks = tuple((i, i + 1) for i in range(d - 1))
    return Code(d, d, checks, (), (0,), tuple(range(d)))


def surface_code(distance: int) -> Code:
    """The planar surface code of Fowler et al.

    Data and check qubits alternate on a square of side ``2 * distance - 1``:
    ``distance**2 + (distance - 1)**2`` data qubits and ``distance *
    (distance - 1)`` checks of each kind. ``X`` errors can end on the top and
    bottom edges, ``Z`` errors on the left and right ones.

    Raises:
        ValueError: With a distance below 2.

    Examples:
        >>> from qcml.error_correction import surface_code
        >>> code = surface_code(3)
        >>> code.n_qubits, len(code.z_checks), len(code.x_checks)
        (13, 6, 6)
    """
    d = _check_distance(distance)
    size = 2 * d - 1
    sites = [(r, c) for r in range(size) for c in range(size)]
    data = {site: i for i, site in enumerate(s for s in sites if sum(s) % 2 == 0)}

    def neighbours(r: int, c: int) -> tuple:
        # north, west, east, south: the order a, b, c, d of figure 1
        around = ((r - 1, c), (r, c - 1), (r, c + 1), (r + 1, c))
        return tuple(data.get(site) for site in around)

    z_schedule = tuple(neighbours(r, c) for r, c in sites if r % 2 and not c % 2)
    x_schedule = tuple(neighbours(r, c) for r, c in sites if c % 2 and not r % 2)
    logical_x = tuple(data[r, 0] for r in range(0, size, 2))
    logical_z = tuple(data[0, c] for c in range(0, size, 2))
    return Code(len(data), d, z_schedule, x_schedule, logical_z, logical_x)


def _checks(code: Code, errors: str) -> tuple:
    if errors not in ("x", "z"):
        raise ValueError(f"errors must be 'x' or 'z', got {errors!r}")
    checks = code.z_checks if errors == "x" else code.x_checks
    if not checks:
        raise ValueError(f"the code has no checks against {errors!r} errors")
    return checks


@cache
def _matrix(code: Code, errors: str) -> np.ndarray:
    checks = _checks(code, errors)
    matrix = np.zeros((len(checks), code.n_qubits), dtype=np.int64)
    for i, qubits in enumerate(checks):
        matrix[i, list(qubits)] = 1
    return matrix


def syndrome(code: Code, error, errors: str = "x") -> np.ndarray:
    """What the checks report for an error.

    Args:
        code: The code.
        error: One value per data qubit, 1 where there is an error.
        errors: ``"x"`` or ``"z"``, the kind of error.

    Raises:
        ValueError: If ``error`` does not fit.
    """
    matrix = _matrix(code, errors)
    error = np.asarray(error, dtype=np.int64)
    if error.shape != (code.n_qubits,):
        raise ValueError(f"error needs one value for each of {code.n_qubits} qubits")
    return (matrix @ error) % 2


@cache
def _graph(code: Code, errors: str, rounds: int) -> tuple[list, list, int]:
    """The decoding graph: ``(edges, edges at each vertex, first boundary)``.

    A vertex is a check in one round; vertices from ``first boundary`` on are
    open ends. An edge ``(u, v, qubit)`` is a data error, or with qubit ``-1`` a
    wrong measurement, which joins the same check in two rounds.
    """
    matrix = _matrix(code, errors)
    n_checks = len(matrix)
    first_boundary = rounds * n_checks
    vertices = first_boundary
    edges = []
    for t in range(rounds):
        for q in range(code.n_qubits):
            ends = [t * n_checks + int(c) for c in np.flatnonzero(matrix[:, q])]
            if len(ends) == 1:
                ends.append(vertices)
                vertices += 1
            if ends:
                edges.append((ends[0], ends[1], q))
        if t + 1 < rounds:
            edges += [
                (t * n_checks + c, (t + 1) * n_checks + c, -1) for c in range(n_checks)
            ]
    around: list = [[] for _ in range(vertices)]
    for number, (u, v, _) in enumerate(edges):
        around[u].append(number)
        around[v].append(number)
    return edges, around, first_boundary


def _union_find(edges, around, first_boundary, defects, erased) -> list[int]:
    """Algorithm 1 of Delfosse and Nickerson with weighted growth, then peeling."""
    parent = list(range(len(around)))
    members: dict[int, list[int]] = {}
    odd: dict[int, int] = {}
    open_end: dict[int, bool] = {}

    known: set = set()

    def add(v: int) -> int:
        if v not in known:  # merged vertices are no longer keys of ``members``
            known.add(v)
            members[v] = [v]
            odd[v] = int(v in defects)
            open_end[v] = v >= first_boundary
        return find(v)

    def find(v: int) -> int:
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    def union(u: int, v: int) -> None:
        a, b = add(u), add(v)
        if a == b:
            return
        if len(members[a]) < len(members[b]):
            a, b = b, a
        parent[b] = a
        members[a] += members.pop(b)
        odd[a] ^= odd.pop(b)
        open_end[a] |= open_end.pop(b)

    growth = [0] * len(edges)  # half-edges covered

    def boundary_size(root: int) -> int:
        """Vertices of the cluster that still have an edge to grow."""
        return sum(any(growth[e] < 2 for e in around[v]) for v in members[root])

    for number in erased:
        growth[number] = 2
        union(*edges[number][:2])
    for v in defects:
        add(v)
    turns: dict[int, int] = {}
    while True:
        active = [r for r in members if odd[r] and not open_end[r]]
        if not active:
            break
        # Weighted growth (section 5): only the cluster with the smallest
        # boundary grows, which raises the threshold.
        # Among equals the one that grew least goes first, so that all get
        # their turn.
        root = min(active, key=lambda r: (boundary_size(r), turns.get(r, 0), r))
        turns[root] = turns.get(root, 0) + 1
        fused = []
        for v in members[root]:
            for number in around[v]:
                if growth[number] < 2:
                    growth[number] += 1
                    if growth[number] == 2:
                        fused.append(number)
        for number in fused:
            union(*edges[number][:2])

    # Peeling: a spanning forest of the covered edges, taken apart from its
    # leaves. Trees start at an open end where there is one.
    covered = [number for number, g in enumerate(growth) if g == 2]
    ends = sorted({v for number in covered for v in edges[number][:2]})
    seen: set = set()
    order: list = []  # (vertex, its parent, edge)
    for start in sorted(ends, key=lambda v: v < first_boundary):
        if start in seen:
            continue
        seen.add(start)
        queue = [start]
        for v in queue:
            for number in around[v]:
                if growth[number] == 2:
                    u, w = edges[number][:2]
                    other = w if u == v else u
                    if other not in seen:
                        seen.add(other)
                        queue.append(other)
                        order.append((other, v, number))
    marked = set(defects)
    chosen = []
    for v, above, number in reversed(order):
        if v in marked:
            chosen.append(number)
            marked ^= {above}
    return chosen


def decode(
    code: Code, syndromes, errors: str = "x", erasure: Sequence[int] = ()
) -> np.ndarray:
    """The data qubits to flip, found by the union-find decoder.

    Args:
        code: The code.
        syndromes: The values of the checks, shape ``(n_checks,)``; or
            ``(rounds, n_checks)`` for repeated measurement, where values may be
            wrong in all rounds but the last.
        errors: ``"x"`` or ``"z"``, the kind of error.
        erasure: Qubits that are known to be lost or unreliable.

    Returns:
        One value per data qubit, 1 where to flip. Flipping them clears the last
        syndrome.

    Raises:
        ValueError: If the syndrome or the erasure does not fit.

    Examples:
        >>> from qcml.error_correction import decode, surface_code, syndrome
        >>> code = surface_code(3)
        >>> error = [0] * 13
        >>> error[4] = 1
        >>> decode(code, syndrome(code, error)).nonzero()[0].tolist()
        [4]
    """
    n_checks = len(_checks(code, errors))
    table = np.asarray(syndromes, dtype=np.int64)
    if table.ndim == 1:
        table = table[None]
    if table.ndim != 2 or table.shape[1] != n_checks or len(table) < 1:
        raise ValueError(f"a syndrome has {n_checks} values, got shape {table.shape}")
    erased_qubits = {int(q) for q in erasure}
    if any(not 0 <= q < code.n_qubits for q in erased_qubits):
        raise ValueError("erasure holds a qubit that is not in the code")
    edges, around, first_boundary = _graph(code, errors, len(table))
    changes = table.copy()
    changes[1:] ^= table[:-1]  # a defect is a change between rounds
    defects = {int(v) for v in np.flatnonzero(changes.ravel())}
    correction = np.zeros(code.n_qubits, dtype=np.int64)
    if defects or erased_qubits:
        erased = [i for i, edge in enumerate(edges) if edge[2] in erased_qubits]
        for number in _union_find(edges, around, first_boundary, defects, erased):
            qubit = edges[number][2]
            if qubit >= 0:
                correction[qubit] ^= 1
    return correction


def logical_error_rate(
    code: Code,
    p: float,
    shots: int = 1000,
    seed: int = 0,
    errors: str = "x",
    measurement_error: float = 0.0,
    rounds: int | None = None,
) -> tuple[float, float]:
    """How often decoding fails when every data qubit errs with chance ``p``.

    The errors are drawn directly, not from the gates of a circuit: in each
    round every data qubit is flipped with chance ``p``, then every check
    reports wrongly with chance ``measurement_error``. After the last round the
    checks are read once without error.

    Args:
        code: The code.
        p: Error chance of a data qubit in one round.
        shots: Number of trials.
        seed: Seed of the trials.
        errors: ``"x"`` or ``"z"``.
        measurement_error: Chance that a check reports the wrong value.
        rounds: Rounds of errors (default: 1, or ``code.distance`` with
            measurement errors).

    Returns:
        ``(rate, standard error)``.

    Raises:
        ValueError: For bad arguments.
    """
    for name, value in (("p", p), ("measurement_error", measurement_error)):
        if not 0 <= value <= 1:
            raise ValueError(f"{name} is a probability, got {value}")
    if int(shots) != shots or shots < 1:
        raise ValueError(f"shots must be a positive integer, got {shots!r}")
    if rounds is None:
        rounds = code.distance if measurement_error else 1
    if int(rounds) != rounds or rounds < 1:
        raise ValueError(f"rounds must be a positive integer, got {rounds!r}")
    matrix = _matrix(code, errors)
    logical = list(code.logical_z if errors == "x" else code.logical_x)
    rng = np.random.default_rng(seed)
    failures = 0
    for _ in range(int(shots)):
        new = (rng.random((rounds, code.n_qubits)) < p).astype(np.int64)
        total = np.cumsum(new, axis=0) % 2
        measured = (total @ matrix.T) % 2
        measured ^= rng.random(measured.shape) < measurement_error
        final = (matrix @ total[-1]) % 2
        history = np.vstack([measured, final]) if measurement_error else measured
        left = total[-1] ^ decode(code, history, errors)
        failures += int(left[logical].sum()) % 2
    rate = failures / shots
    return rate, float(np.sqrt(max(rate * (1 - rate), 1 / shots) / shots))


def syndrome_circuit(code: Code, rounds: int = 1) -> Circuit:
    """The circuit that measures all checks ``rounds`` times (Fowler, figure 1).

    Qubits are the data qubits, then one per ``Z`` check, then one per ``X``
    check. Classical bit ``t * (n_z + n_x) + i`` holds check ``i`` of round
    ``t``, the ``Z`` checks first. It is a Clifford circuit, so
    :mod:`qcml.stabilizer` runs it for large codes.

    Raises:
        ValueError: If ``rounds`` is not a positive integer.
    """
    if int(rounds) != rounds or rounds < 1:
        raise ValueError(f"rounds must be a positive integer, got {rounds!r}")
    n, n_z = code.n_qubits, len(code.z_schedule)
    schedules = [*code.z_schedule, *code.x_schedule]
    x_ancillas = range(n + n_z, n + len(schedules))
    steps = max(len(s) for s in schedules)
    gates: list = []
    for t in range(int(rounds)):
        gates += [("h", (a,)) for a in x_ancillas]
        for step in range(steps):
            for i, schedule in enumerate(schedules):
                if step < len(schedule) and schedule[step] is not None:
                    data, ancilla = schedule[step], n + i
                    pair = (data, ancilla) if i < n_z else (ancilla, data)
                    gates.append(("cx", pair))
        gates += [("h", (a,)) for a in x_ancillas]
        for i in range(len(schedules)):
            gates.append(("measure", (n + i,), t * len(schedules) + i))
            gates.append(("reset", (n + i,)))
    return Circuit(n + len(schedules), gates)
