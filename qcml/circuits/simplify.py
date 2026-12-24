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

"""Remove gates that do nothing and merge gates that can be one."""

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


def _touches(gate: tuple, qubits: tuple) -> bool:
    return gate[0] in _BARRIERS or bool(set(gate[1]) & set(qubits))


def _pass(gates) -> list:
    out: list = []
    for gate in gates:
        name, qubits = gate[:2]
        if name in ("if", "while"):
            blocks = [tuple(_simplified(block)) for block in gate[3:]]
            out.append((*gate[:3], *blocks))
            continue
        if name in _PERIOD and _is_nothing(name, gate[2]):
            continue
        # The last gate that shares a qubit; global phases only meet each other.
        for i in range(len(out) - 1, -1, -1):
            other = out[i]
            found = (
                other[0] == "gphase" if name == "gphase" else _touches(other, qubits)
            )
            if found or other[0] in _BARRIERS:
                merged = _combine(other, gate)
                if merged is None:
                    out.append(gate)
                elif merged:
                    out[i] = merged
                else:
                    del out[i]
                break
        else:
            out.append(gate)
    return out


def _simplified(gates) -> list:
    gates = list(gates)
    while True:
        out = _pass(gates)
        if len(out) == len(gates):
            return out
        gates = out


def simplify(circuit: Circuit) -> Circuit:
    """The same circuit with fewer gates where that is easy to see.

    Drops rotations by nothing, cancels a gate followed by itself (``h``, ``cx``,
    ...) and adds up neighbouring rotations about the same axis. Two gates are
    neighbours if no gate between them uses their qubits. The matrix is unchanged,
    global phase included. Gates are never moved past measurements on their
    qubits or past ``if``, ``while`` and classical steps.

    Examples:
        >>> from qcml.circuits import Circuit
        >>> from qcml.circuits.simplify import simplify
        >>> simplify(Circuit(1, [("h", (0,)), ("h", (0,))])).gates
        ()
    """
    return Circuit(circuit.n_qubits, _simplified(circuit.gates))
