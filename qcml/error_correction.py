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

Versions read: arXiv:1208.0928v2, arXiv:1709.06218v3 and arXiv:1703.01517v1. Differs:
logical error rates draw wrong data qubits and wrong check readings at random, not from
errors on the gates of the measurement circuit.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

import numpy as np

from qcml import _native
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
def _graph(code: Code, errors: str, rounds: int) -> tuple[list, int]:
    """The decoding graph: ``(edges, number of vertices)``.

    A vertex is a check in one round; the vertices after the checks are open ends. An edge ``(u, v, qubit)`` is a data error, or with qubit ``-1`` a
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
    return edges, vertices


def _corrections(code: Code, errors: str, defects, erased_qubits) -> np.ndarray:
    """The qubits to flip for each row of ``defects``, one value per vertex."""
    rounds = defects.shape[1] // len(_checks(code, errors))
    edges, vertices = _graph(code, errors, rounds)
    erased = [i for i, edge in enumerate(edges) if edge[2] in erased_qubits]
    return _native.union_find(
        np.array(edges, dtype=np.int64).reshape(-1, 3),
        vertices,
        code.n_qubits,
        np.ascontiguousarray(defects, dtype=bool),
        np.array(erased, dtype=np.int64),
    )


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
    changes = table.copy()
    changes[1:] ^= table[:-1]  # a defect is a change between rounds
    return _corrections(code, errors, changes.reshape(1, -1) != 0, erased_qubits)[0]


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
    rounds, shots, n = int(rounds), int(shots), code.n_qubits
    checks = matrix.T.astype(float)  # products of floats are faster, and exact here
    rng = np.random.default_rng(seed)
    failures = 0
    draws = rounds * (n + len(matrix))
    at_once = max(1, 2**22 // draws)
    for first in range(0, shots, at_once):
        # The order of one shot after another: its errors, then its readings.
        drawn = rng.random((min(at_once, shots - first), draws))
        new = drawn[:, : rounds * n].reshape(-1, rounds, n) < p
        total = np.logical_xor.accumulate(new, axis=1)
        measured = (total @ checks) % 2 != 0
        wrong = drawn[:, rounds * n :].reshape(measured.shape) < measurement_error
        history = measured ^ wrong
        if measurement_error:
            history = np.concatenate([history, measured[:, -1:]], axis=1)
        defects = history.copy()
        defects[:, 1:] ^= history[:, :-1]  # a defect is a change between rounds
        flips = _corrections(code, errors, defects.reshape(len(drawn), -1), ())
        left = total[:, -1] ^ (flips != 0)
        failures += int(np.count_nonzero(left[:, logical].sum(axis=1) % 2))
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
