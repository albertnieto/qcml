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

"""Circuit cutting: run a circuit in two smaller pieces.

A two-qubit gate ``exp(-i phi Z Z / 2)`` between the pieces is replaced by a sum
of operations on one qubit each (Mitarai and Fujii, 2021): with
``c = cos(phi/2)`` and ``s = sin(phi/2)``,

``U rho U^dagger = c^2 rho + s^2 (ZZ) rho (ZZ)
- c s sum_{a = +-1} a [M (x) R_a + R_a (x) M] (rho)``

where ``M`` measures ``Z`` and multiplies the result by the outcome ``+-1``, and
``R_a`` is ``rz(-a pi / 2)``. ``cz`` and ``cx`` are ``rzz(-pi/2)`` up to
one-qubit gates. Every cut gives 10 terms, each the product of one value from
each piece.

The pieces are simulated exactly. On hardware every term would be estimated from
shots, and their number grows by :attr:`CutResult.sampling_overhead`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np

from qcml.backends import Backend, get_backend
from qcml.backends.base import _check_words, _pauli_action
from qcml.circuits import Circuit

__all__ = ["CutResult", "cut_expectation"]

MAX_CUTS = 4
_CUTTABLE = ("rzz", "cz", "cx")


@dataclass
class CutResult:
    """What :func:`cut_expectation` computed.

    Attributes:
        value: The expectation value of the whole circuit.
        n_cuts: Gates that were cut.
        widths: Qubits of the two pieces.
        sampling_overhead: Factor by which hardware would need more shots,
            ``prod (1 + 2 |sin(phi)|)**2``.
    """

    value: float
    n_cuts: int
    widths: tuple[int, int]
    sampling_overhead: float


def _terms(phi: float) -> list[tuple[float, str | None, str | None]]:
    """``(weight, operation on the first qubit, on the second)``."""
    c, s = np.cos(phi / 2), np.sin(phi / 2)
    out = [(c * c, None, None), (s * s, "z", "z")]
    for a, rotation in ((1, "minus"), (-1, "plus")):
        out.append((-c * s * a, "measure", rotation))
        out.append((-c * s * a, rotation, "measure"))
    return out


def _operation(kind: str | None, q: int, bit: int) -> list:
    if kind is None:
        return []
    if kind == "z":
        return [("z", (q,))]
    if kind == "measure":
        return [("measure", (q,), bit)]
    return [("rz", (q,), -np.pi / 2 if kind == "minus" else np.pi / 2)]


def cut_expectation(
    circuit: Circuit,
    observable,
    partition: Sequence[int],
    params=None,
    *,
    backend: str | Backend = "pennylane",
) -> CutResult:
    """An expectation value computed from two smaller circuits.

    Args:
        circuit: Gates that cross the two pieces must be ``rzz``, ``cz`` or
            ``cx``, at most 4 of them. No measurement.
        observable: A :class:`~qcml.operators.PauliSum` or ``(word,
            coefficient)`` pairs.
        partition: The qubits of the first piece; the rest form the second.
        params: One set of parameters.
        backend: Name or :class:`~qcml.backends.Backend`.

    Raises:
        ValueError: If the circuit or partition cannot be cut this way.
    """
    circuit.require_static()
    n = circuit.n_qubits
    observable = list(observable)
    _check_words(observable, n)
    first = sorted(set(partition))
    if not first or len(first) == n or any(not 0 <= q < n for q in first):
        raise ValueError(f"the partition {list(partition)} must split the {n} qubits")
    pieces = (first, [q for q in range(n) if q not in first])
    side = {q: i for i, qubits in enumerate(pieces) for q in qubits}
    local = {q: qubits.index(q) for qubits in pieces for q in qubits}
    backend = get_backend(backend) if isinstance(backend, str) else backend
    gates = circuit.resolved(np.zeros(0) if params is None else params)

    # Per piece: its gates, with None and the cut number where a cut goes.
    programs: tuple[list, list] = ([], [])
    angles: list[float] = []
    for name, qubits, *values in gates:
        if name in ("gphase", "delay", "barrier"):
            continue  # these change no expectation value without noise
        sides = {side[q] for q in qubits}
        if len(sides) == 1:
            piece = sides.pop()
            moved = tuple(local[q] for q in qubits)
            programs[piece].append((name, moved, *values))
            continue
        if name not in _CUTTABLE:
            raise ValueError(f"{name!r} on {qubits} cannot be cut; use {_CUTTABLE}")
        number = len(angles)
        a, b = qubits
        before: tuple[list, list] = ([], [])
        after: tuple[list, list] = ([], [])
        if name == "rzz":
            angles.append(float(values[0]))
        else:  # cz = rz(pi/2) rz(pi/2) rzz(-pi/2), up to a global phase
            angles.append(-np.pi / 2)
            for q in (a, b):
                after[side[q]].append(("rz", (local[q],), np.pi / 2))
            if name == "cx":
                before[side[b]].append(("h", (local[b],)))
                after[side[b]].append(("h", (local[b],)))
        for q, position in ((a, 0), (b, 1)):
            programs[side[q]].extend(
                [
                    *before[side[q]],
                    (None, (local[q],), number, position),
                    *after[side[q]],
                ]
            )
    if len(angles) > MAX_CUTS:
        raise ValueError(f"at most {MAX_CUTS} gates can be cut, got {len(angles)}")

    cache: dict = {}

    def value(piece: int, word: str, operations: tuple) -> float:
        """Signed expectation value of one piece for one choice of operations."""
        key = (piece, word, operations)
        if key not in cache:
            program: list = []
            for gate in programs[piece]:
                if gate[0] is None:
                    _, (q,), number, position = gate
                    program += _operation(operations[number][position], q, number)
                else:
                    program.append(gate)
            width = len(pieces[piece])
            smaller = Circuit(width, program)
            branches = backend._branches(smaller, None, None)[0][0]
            flip, phase = _pauli_action(word)
            index = np.arange(2**width)
            total = 0.0
            for bits, rho in branches.items():
                # A bit is 1 only if this piece measured -1 at that cut.
                sign = 1 - 2 * (sum(bits) % 2)
                total += sign * (phase * rho[index ^ flip, index]).sum().real
            cache[key] = total
        return cache[key]

    choices = [_terms(phi) for phi in angles]
    result = 0.0
    for word, coefficient in observable:
        words = ["".join(word[q] for q in qubits) for qubits in pieces]
        for combination in product(*choices):
            weight = np.prod([term[0] for term in combination]) * coefficient
            if weight == 0:
                continue
            operations = tuple((term[1], term[2]) for term in combination)
            result += (
                weight * value(0, words[0], operations) * value(1, words[1], operations)
            )
    overhead = float(np.prod([(1 + 2 * abs(np.sin(phi))) ** 2 for phi in angles]))
    return CutResult(
        float(result), len(angles), (len(pieces[0]), len(pieces[1])), overhead
    )
