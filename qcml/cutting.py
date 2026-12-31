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

Versions read: arXiv:1909.07534v2 (Mitarai and Fujii, gate cuts) and arXiv:1904.00102v2
(Peng et al., wire cuts). Differs: both pieces are simulated exactly; no shots are
sampled.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np

from qcml.backends import Backend, get_backend
from qcml.backends.base import _check_words, _pauli_action
from qcml.circuits import Circuit

__all__ = ["CutResult", "cut_expectation", "cut_wires"]

MAX_CUTS = 4
_CUTTABLE = ("rzz", "cz", "cx")
_PI = np.pi
# Peng et al., equations 12 to 19: (sign of c_i, observable O_i, gates for rho_i);
# every |c_i| is 1/2.
WIRE_TERMS = (
    (1, "I", ()),
    (1, "I", (("x",),)),
    (1, "X", (("h",),)),
    (-1, "X", (("x",), ("h",))),
    (1, "Y", (("rx", -_PI / 2),)),
    (-1, "Y", (("rx", _PI / 2),)),
    (1, "Z", ()),
    (-1, "Z", (("x",),)),
)
# Gates that turn a measurement of the observable into one of Z.
_INTO_Z = {"X": (("h",),), "Y": (("rx", _PI / 2),), "Z": ()}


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
    widths: tuple[int, ...]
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


def _check_shots(shots) -> None:
    if shots is not None and (int(shots) != shots or shots < 1):
        raise ValueError(f"shots must be a positive integer, got {shots!r}")


def _piece_value(backend: Backend, width: int, program: list, word: str) -> float:
    """Mean of (+-1 results of the cut measurements) x (the Pauli word)."""
    branches = backend._branches(Circuit(width, program), None, None)[0][0]
    flip, phase = _pauli_action(word)
    index = np.arange(2**width)
    total = 0.0
    for bits, rho in branches.items():
        # A bit is 1 only if this piece measured -1 at that cut.
        sign = 1 - 2 * (sum(bits) % 2)
        total += sign * (phase * rho[index ^ flip, index]).sum().real
    return total


def _combine(observable, choices, means, shots, seed) -> float:
    """Add up the terms of all cuts, exactly or from ``shots`` random runs.

    ``choices`` holds, per cut, its terms with their weight first; ``means(word,
    combination)`` gives the mean result of each piece. With shots, every run
    picks a term for each cut with chance ``|weight| / kappa`` (``kappa`` is the
    sum of the sizes), runs each piece once and multiplies the +-1 results
    (Peng et al., theorem 1; Mitarai and Fujii, section III).
    """
    combinations = list(product(*[range(len(c)) for c in choices]))
    weights = np.array(
        [np.prod([choices[i][t][0] for i, t in enumerate(c)]) for c in combinations]
    )
    kappa = np.abs(weights).sum()
    rng = np.random.default_rng(seed)
    result = 0.0
    for word, coefficient in observable:
        if shots is not None and set(word) <= {"I"}:
            result += coefficient  # nothing is measured, so nothing is random
            continue
        if shots is None:
            for weight, combination in zip(weights, combinations, strict=True):
                if weight != 0:
                    result += coefficient * weight * np.prod(means(word, combination))
            continue
        counts = rng.multinomial(int(shots), np.abs(weights) / kappa)
        total = 0
        for k, weight, combination in zip(counts, weights, combinations, strict=True):
            if k:
                # A product of independent +-1 results is +-1 with the mean
                # equal to the product of their means.
                mean = np.clip(np.prod(means(word, combination)), -1, 1)
                ups = rng.binomial(k, (1 + mean) / 2)
                total += np.sign(weight) * (2 * ups - k)
        result += coefficient * kappa * total / shots
    return float(result)


def cut_expectation(
    circuit: Circuit,
    observable,
    partition: Sequence[int],
    params=None,
    *,
    backend: str | Backend = "qcml",
    shots: int | None = None,
    seed: int = 0,
) -> CutResult:
    """An expectation value computed from two smaller circuits.

    Args:
        circuit: Gates that cross the two pieces must be ``rzz``, ``cz`` or
            ``cx``, at most 4 of them. No measurement.
        observable: A :class:`~qcml.operators.PauliSum` or ``(word,
            coefficient)`` pairs.
        partition: The qubits of the first piece; the rest form the second.
        params: One set of parameters.
        shots: Estimate each word of the observable from this many random\n            runs instead of computing it exactly.\n        seed: Seed of those runs.\n        backend: Name or :class:`~qcml.backends.Backend`.

    Raises:
        ValueError: If the circuit or partition cannot be cut this way.
    """
    circuit.require_static()
    _check_shots(shots)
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
        key = (piece, word, operations)
        if key not in cache:
            program: list = []
            for gate in programs[piece]:
                if gate[0] is None:
                    _, (q,), number, position = gate
                    program += _operation(operations[number][position], q, number)
                else:
                    program.append(gate)
            cache[key] = _piece_value(backend, len(pieces[piece]), program, word)
        return cache[key]

    choices = [_terms(phi) for phi in angles]

    def means(word: str, combination: tuple) -> list:
        words = ["".join(word[q] for q in qubits) for qubits in pieces]
        terms = [choices[i][t] for i, t in enumerate(combination)]
        operations = tuple((term[1], term[2]) for term in terms)
        return [value(0, words[0], operations), value(1, words[1], operations)]

    result = _combine(observable, choices, means, shots, seed)
    overhead = float(np.prod([(1 + 2 * abs(np.sin(phi))) ** 2 for phi in angles]))
    widths = (len(pieces[0]), len(pieces[1]))
    return CutResult(result, len(angles), widths, overhead)


def cut_wires(
    circuit: Circuit,
    observable,
    cuts: Sequence[tuple[int, int]],
    params=None,
    *,
    backend: str | Backend = "qcml",
    shots: int | None = None,
    seed: int = 0,
) -> CutResult:
    """Cut qubit lines and run the pieces on fewer qubits.

    Peng, Harrow, Ozols and Wu, "Simulating large quantum circuits on a small
    quantum computer" (2020, arXiv:1904.00102). Cutting a line uses (their
    equation 21) ``A = sum_i c_i Tr(A O_i) rho_i``: the first part measures
    ``O_i`` and the second starts in ``rho_i``, for eight terms with
    ``c_i = +-1/2``. Each cut costs about 16 times more runs.

    Args:
        circuit: A circuit without measurements and without ``amplitudes``.
        observable: Pauli words and their coefficients.
        cuts: ``(qubit, position)`` pairs: the line of ``qubit`` is cut before
            gate number ``position`` of ``circuit.gates``.
        params: Values of the parameters of the circuit.
        backend: Name or :class:`~qcml.backends.Backend`.
        shots: Estimate each word of the observable from this many random runs
            instead of computing it exactly.
        seed: Seed of those runs.

    Raises:
        ValueError: For bad cuts, more than four of them, or a circuit that
            cannot be cut.

    Examples:
        >>> from qcml.circuits import Circuit
        >>> from qcml.cutting import cut_wires
        >>> chain = Circuit(3, [("h", (0,)), ("cx", (0, 1)), ("cx", (1, 2))])
        >>> result = cut_wires(chain, [("ZZZ", 1.0), ("XXX", 1.0)], [(1, 2)])
        >>> round(result.value, 6), result.widths
        (1.0, (2, 2))
    """
    circuit.require_static()
    _check_shots(shots)
    n = circuit.n_qubits
    observable = list(observable)
    _check_words(observable, n)
    cuts = list(cuts)
    if not cuts:
        raise ValueError("give at least one cut")
    if len(cuts) > MAX_CUTS:
        raise ValueError(f"at most {MAX_CUTS} wires can be cut, got {len(cuts)}")
    for qubit, position in cuts:
        if not 0 <= qubit < n:
            raise ValueError(f"no qubit {qubit} to cut")
        if not 0 <= position <= len(circuit.gates):
            raise ValueError(f"no position {position} in the circuit")
    backend = get_backend(backend) if isinstance(backend, str) else backend
    gates = circuit.resolved(np.zeros(0) if params is None else params)

    # Every cut ends one wire and starts another.
    wire = list(range(n))  # the wire that each qubit is on now
    total_wires = n
    ends: list[tuple[int, int]] = []  # per cut: (wire before, wire after)
    program: list = []
    for index in range(len(gates) + 1):
        for number, (qubit, position) in enumerate(cuts):
            if position == index:
                ends.append((number, wire[qubit], total_wires))
                wire[qubit] = total_wires
                total_wires += 1
        if index == len(gates):
            break
        name, qubits, *values = gates[index]
        if name == "amplitudes":
            raise ValueError("'amplitudes' sets the start state; use gates to cut")
        if name not in ("gphase", "delay", "barrier"):
            program.append((name, tuple(wire[q] for q in qubits), *values))
    ends.sort()  # by cut number

    # Wires joined by gates form one piece.
    group = list(range(total_wires))

    def root(w: int) -> int:
        while group[w] != w:
            group[w] = group[group[w]]
            w = group[w]
        return w

    for _, qubits, *_values in program:
        for other in qubits[1:]:
            group[root(other)] = root(qubits[0])
    pieces = [
        [w for w in range(total_wires) if root(w) == r]
        for r in sorted({root(w) for w in range(total_wires)})
    ]
    final = {w: q for q, w in enumerate(wire)}  # wires that are read at the end

    cache: dict = {}

    def value(piece: int, word: str, combination: tuple) -> float:
        wires = pieces[piece]
        local = {w: i for i, w in enumerate(wires)}
        letters = "".join(word[final[w]] if w in final else "I" for w in wires)
        start, stop = [], []
        for number, before, after in ends:
            _, letter, preparation = WIRE_TERMS[combination[number]]
            if after in local:
                start += [(g, (local[after],), *v) for g, *v in preparation]
            if before in local and letter != "I":
                stop += [(g, (local[before],), *v) for g, *v in _INTO_Z[letter]]
                stop.append(("measure", (local[before],), number))
        key = (piece, letters, tuple(start), tuple(stop))
        if key not in cache:
            body = [
                (name, tuple(local[w] for w in qubits), *values)
                for name, qubits, *values in program
                if qubits[0] in local
            ]
            cache[key] = _piece_value(
                backend, len(wires), [*start, *body, *stop], letters
            )
        return cache[key]

    choices = [[(sign / 2,) for sign, _, _ in WIRE_TERMS]] * len(cuts)

    def means(word: str, combination: tuple) -> list:
        return [value(i, word, combination) for i in range(len(pieces))]

    result = _combine(observable, choices, means, shots, seed)
    widths = tuple(len(piece) for piece in pieces)
    return CutResult(result, len(cuts), widths, float(16 ** len(cuts)))
