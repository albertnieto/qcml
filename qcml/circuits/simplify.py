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

"""Remove gates that do nothing and merge gates that can be one.

The rules are part of Nam, Ross, Su, Childs and Maslov, "Automated optimization
of large quantum circuits with continuous parameters" (2018,
arXiv:1710.07345): single-qubit and two-qubit gate cancellation past gates that
commute, and rotation merging with phase polynomials. Their Hadamard reduction
and special rules for Toffoli gates are not implemented.

arXiv versions of the works named above: arXiv:1710.07345v2.
"""

from __future__ import annotations

import numpy as np

from qcml.circuits.ir import Circuit, Parameter

# Rotations: angles add. The number is the angle after which nothing is left.
_PERIOD = {
    **dict.fromkeys(
        ("rx", "ry", "rz", "rxx", "ryy", "rzz", "crz", "pauli_rot"), 4 * np.pi
    ),
    **dict.fromkeys(("p", "cp", "gphase"), 2 * np.pi),
}
_OWN_INVERSE = frozenset({"h", "x", "y", "z", "cx", "cz", "swap", "ccx"})
_BARRIERS = frozenset({"set", "if", "while"})


def _is_nothing(name: str, angle) -> bool:
    if isinstance(angle, Parameter):
        return angle.scale == 0 and _is_nothing(name, angle.offset)
    if np.ndim(angle):
        return False
    period = _PERIOD[name]
    return abs((angle + period / 2) % period - period / 2) < 1e-12


def _add(a, b):
    """The sum of two angles, or ``None`` if it is not one angle."""
    if isinstance(a, Parameter) or isinstance(b, Parameter):
        if not isinstance(a, Parameter):
            a, b = b, a
        if isinstance(b, Parameter):
            if a.index != b.index:
                return None
            return Parameter(a.index, a.scale + b.scale, a.offset + b.offset)
        return None if np.ndim(b) else Parameter(a.index, a.scale, a.offset + b)
    if np.ndim(a) or np.ndim(b):
        return None
    return a + b


def _combine(first: tuple, second: tuple):
    """What two neighbouring gates become: ``()``, one gate, or ``None``."""
    name, qubits, *values = first
    if (name, qubits) != second[:2]:
        return None
    if name in _OWN_INVERSE:
        return ()
    if name in _PERIOD:
        if values[1:] != list(second[3:]):  # the word of pauli_rot
            return None
        angle = _add(values[0], second[2])
        if angle is None:
            return None
        return () if _is_nothing(name, angle) else (name, qubits, angle, *values[1:])
    return None


# The basis in which a gate is diagonal on each of its qubits, if there is one.
_BASIS = {
    **dict.fromkeys(("z", "s", "t", "rz", "p", "cz", "cp", "crz", "rzz"), "z"),
    **dict.fromkeys(("x", "rx", "rxx"), "x"),
    **dict.fromkeys(("y", "ry", "ryy"), "y"),
}
_PHASES = frozenset({"rz"})  # merged by their value, wherever they are


def _basis(gate: tuple, qubit: int) -> str | None:
    name, qubits, *values = gate
    if name in ("cx", "ccx"):
        return "x" if qubit == qubits[-1] else "z"
    if name == "pauli_rot":
        return values[1][qubits.index(qubit)].lower().replace("i", "z")
    if name == "controlled":
        count, inner, *rest = values
        if qubit in qubits[:count]:
            return "z"
        return _basis((inner, qubits[count:], *rest), qubit)
    return _BASIS.get(name)


def _commute(a: tuple, b: tuple) -> bool:
    """Whether two gates can swap places: a rule that is safe, not complete.

    True if on every qubit they share both are diagonal in the same basis. This
    covers the rules of Nam et al. (2018), figure 5.
    """
    if a[0] in _BARRIERS or b[0] in _BARRIERS:
        return False
    return all(
        _basis(a, q) is not None and _basis(a, q) == _basis(b, q)
        for q in set(a[1]) & set(b[1])
    )


def _cancel(gates) -> list:
    """Cancel or merge a gate with an earlier one that it can reach.

    Routines 2 and 3 of Nam et al. (2018): single-qubit and two-qubit gate
    cancellation.
    """
    out: list = []
    for gate in gates:
        name = gate[0]
        if name in ("if", "while"):
            blocks = [tuple(_simplified(block)) for block in gate[3:]]
            out.append((*gate[:3], *blocks))
            continue
        if name in _PERIOD and _is_nothing(name, gate[2]):
            continue
        for i in range(len(out) - 1, -1, -1):
            merged = _combine(out[i], gate)
            if merged is not None:
                if merged:
                    out[i] = merged
                else:
                    del out[i]
                break
            if name != "gphase" and not _commute(out[i], gate):
                out.append(gate)
                break
        else:
            out.append(gate)
    return out


def _merge_phases(gates) -> list:
    """Add up ``rz`` rotations that act on the same value, however far apart.

    Routine 4 of Nam et al. (2018), rotation merging with phase polynomials:
    after ``cx`` and ``x`` every qubit holds a sum (modulo 2) of earlier values,
    perhaps negated. Any other gate that is not diagonal gives new values.
    """
    wires: dict = {}  # qubit -> (set of variables, negated)
    first: dict = {}  # set of variables -> (position, negated there)
    fresh = 0
    out: list = []

    def value(q):
        nonlocal fresh
        if q not in wires:
            wires[q] = (frozenset([fresh]), False)
            fresh += 1
        return wires[q]

    for gate in gates:
        name, qubits = gate[:2]
        if name in _BARRIERS or name in ("measure", "reset", "delay", "barrier"):
            wires.clear()
            first.clear()
        elif name == "cx":
            (a, flip_a), (b, flip_b) = value(qubits[0]), value(qubits[1])
            wires[qubits[1]] = (a ^ b, flip_a != flip_b)
        elif name == "x":
            variables, flip = value(qubits[0])
            wires[qubits[0]] = (variables, not flip)
        elif name in _PHASES and not np.ndim(gate[2]):
            variables, flip = value(qubits[0])
            if variables in first:
                at, there = first[variables]
                _, wire, angle = out[at]
                extra = gate[2] if flip == there else -gate[2]
                total = _add(angle, extra)
                if total is not None:
                    out[at] = (name, wire, total)
                    continue
            else:
                first[variables] = (len(out), flip)
        else:
            for q in qubits:
                if _basis(gate, q) != "z":
                    wires.pop(q, None)
        out.append(gate)
    return [g for g in out if not (g[0] in _PERIOD and _is_nothing(g[0], g[2]))]


def _simplified(gates) -> list:
    gates = list(gates)
    while True:
        out = _merge_phases(_cancel(gates))
        if len(out) == len(gates):
            return out
        gates = out


def simplify(circuit: Circuit) -> Circuit:
    """The same circuit with fewer gates where that is easy to see.

    Drops rotations by nothing, cancels a gate followed by itself (``h``, ``cx``,
    ...) and adds up rotations about the same axis, also when other gates stand
    between them that they can pass. ``rz`` rotations that act on the same value
    are added even across ``cx`` and ``x`` gates. The matrix is unchanged, global
    phase included. Gates are never moved past measurements, delays or barriers
    on their qubits or past ``if``, ``while`` and classical steps.

    Examples:
        >>> from qcml.circuits import Circuit
        >>> from qcml.circuits.simplify import simplify
        >>> simplify(Circuit(1, [("h", (0,)), ("h", (0,))])).gates
        ()
    """
    return Circuit(circuit.n_qubits, _simplified(circuit.gates))
