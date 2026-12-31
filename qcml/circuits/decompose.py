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

"""Rewrite any circuit with only ``rz``, ``ry``, ``cx`` and ``gphase``.

Every rule gives exactly the same matrix, global phase included. Parameters stay
parameters: each new angle is the old one times a number, plus a number.
Controlled rotations use the multiplexed rotations of Mottonen et al. (2004).

arXiv versions of the works named above: arXiv:quant-ph/0407010v1.
"""

from __future__ import annotations

import numpy as np

from qcml.circuits.ir import Circuit, Parameter

_PI = np.pi


def _times(value, factor: float):
    if isinstance(value, Parameter):
        return Parameter(value.index, value.scale * factor, value.offset * factor)
    return value * factor


def _rz(angle, q) -> tuple:
    return ("rz", (q,), angle)


def _ry(angle, q) -> tuple:
    return ("ry", (q,), angle)


def _cx(a, b) -> tuple:
    return ("cx", (a, b))


def _gphase(angle) -> tuple:
    return ("gphase", (), angle)


def _u(theta, phi, lam, q) -> list:
    return [
        _rz(lam, q),
        _ry(theta, q),
        _rz(phi, q),
        _gphase(_times(phi, 0.5)),
        _gphase(_times(lam, 0.5)),
    ]


def _p(angle, q) -> list:
    return [_rz(angle, q), _gphase(_times(angle, 0.5))]


def _h(q) -> list:
    return _u(_PI / 2, 0.0, _PI, q)


def _rx(angle, q) -> list:
    return [_rz(_PI / 2, q), _ry(angle, q), _rz(-_PI / 2, q)]


def multiplexed(name: str, angles, controls, target) -> list:
    """``name`` (``ry`` or ``rz``) on ``target`` with one angle per control value.

    Args:
        name: ``"ry"`` or ``"rz"``.
        angles: ``2**len(controls)`` numbers; the first control is the most
            significant bit of the position.
        controls: Control qubits.
        target: Target qubit.
    """
    angles = np.asarray(angles, dtype=float)
    k = len(controls)
    if np.all(np.abs(angles) < 1e-12):
        return []
    size = 2**k
    gray = [i ^ (i >> 1) for i in range(size)]
    out = []
    for i, code in enumerate(gray):
        signs = np.array([(-1) ** (code & j).bit_count() for j in range(size)])
        angle = float(signs @ angles) / size
        if abs(angle) > 1e-12:
            out.append((name, (target,), angle))
        if k:
            flipped = (code ^ gray[(i + 1) % size]).bit_length() - 1
            out.append(_cx(controls[k - 1 - flipped], target))
    return out


def _controlled_rotation(name: str, angle, controls, target) -> list:
    """``name`` only when all controls are 1; ``angle`` may be a parameter."""
    k = len(controls)
    size = 2**k
    out = []
    gray = [i ^ (i >> 1) for i in range(size)]
    for i, code in enumerate(gray):
        sign = (-1) ** code.bit_count()
        out.append((name, (target,), _times(angle, sign / size)))
        if k:
            flipped = (code ^ gray[(i + 1) % size]).bit_length() - 1
            out.append(_cx(controls[k - 1 - flipped], target))
    return out


def _controlled_phase(angle, qubits) -> list:
    """Multiply the state where all ``qubits`` are 1 by ``exp(i angle)``."""
    *controls, target = qubits
    if not controls:
        return _p(angle, target)
    return [
        *_controlled_rotation("rz", angle, controls, target),
        *_controlled_phase(_times(angle, 0.5), controls),
    ]


def _control(gates: list, controls) -> list:
    """Each gate of a basis circuit, only when all ``controls`` are 1."""
    out = []
    for name, qubits, *values in gates:
        if name in ("rz", "ry"):
            out += _controlled_rotation(name, values[0], controls, qubits[0])
        elif name == "gphase":
            out += _controlled_phase(values[0], controls)
        else:  # cx: one more control; X is H Z H
            a, b = qubits
            out += _h(b)
            out += _controlled_phase(_PI, [*controls, a, b])
            out += _h(b)
    return out


def _pauli_rotation(angle, word: str, qubits) -> list:
    active = [(q, w) for q, w in zip(qubits, word, strict=True) if w != "I"]
    if not active:
        return [_gphase(_times(angle, -0.5))]
    before, after = [], []
    for q, letter in active:
        if letter == "X":
            before += _h(q)
            after += _h(q)
        elif letter == "Y":
            before += _rx(_PI / 2, q)
            after += _rx(-_PI / 2, q)
    wires = [q for q, _ in active]
    ladder = [_cx(a, b) for a, b in zip(wires, wires[1:], strict=False)]
    return [*before, *ladder, _rz(angle, wires[-1]), *ladder[::-1], *after]


def _rzz(angle, a, b) -> list:
    return [_cx(a, b), _rz(angle, b), _cx(a, b)]


def rewrite(name: str, qubits: tuple, values: tuple) -> list:
    """One gate as ``rz``, ``ry``, ``cx`` and ``gphase``."""
    from qcml.circuits.synthesis import synthesize

    q = qubits
    if name in ("rz", "ry", "cx", "gphase"):
        return [(name, qubits, *values)]
    if name == "h":
        return _h(q[0])
    if name == "x":
        return _u(_PI, 0.0, _PI, q[0])
    if name == "y":
        return _u(_PI, _PI / 2, _PI / 2, q[0])
    if name in ("z", "s", "t"):
        return _p({"z": _PI, "s": _PI / 2, "t": _PI / 4}[name], q[0])
    if name == "p":
        return _p(values[0], q[0])
    if name == "rx":
        return _rx(values[0], q[0])
    if name == "u":
        return _u(*values, q[0])
    if name == "cz":
        return [*_h(q[1]), _cx(*q), *_h(q[1])]
    if name == "swap":
        a, b = q
        return [_cx(a, b), _cx(b, a), _cx(a, b)]
    if name == "ccx":
        return _controlled_phase_x(q)
    if name == "crz":
        return _controlled_rotation("rz", values[0], [q[0]], q[1])
    if name == "cp":
        return _controlled_phase(values[0], q)
    if name == "cu":
        return _control(_u(*values, q[1]), [q[0]])
    if name == "rzz":
        return _rzz(values[0], *q)
    if name in ("rxx", "ryy"):
        return _pauli_rotation(values[0], name[1:].upper(), q)
    if name == "pauli_rot":
        return _pauli_rotation(values[0], values[1], q)
    if name == "unitary":
        circuit = synthesize(values[0])
        return [(g, tuple(q[i] for i in w), *v) for g, w, *v in circuit.gates]
    if name == "controlled":
        n_controls, inner, *rest = values
        gates = rewrite(inner, q[n_controls:], tuple(rest))
        return _control(gates, list(q[:n_controls]))
    raise ValueError(f"{name!r} cannot be decomposed")


def _controlled_phase_x(qubits) -> list:
    """Toffoli: X is H, a phase of pi, H."""
    target = qubits[-1]
    return [*_h(target), *_controlled_phase(_PI, qubits), *_h(target)]


def _decompose(gates) -> list:
    out = []
    for name, qubits, *values in gates:
        if name in ("if", "while"):
            blocks = [tuple(_decompose(block)) for block in values[1:]]
            out.append((name, qubits, values[0], *blocks))
        elif name in ("measure", "reset", "set", "delay", "barrier"):
            out.append((name, qubits, *values))
        elif name == "amplitudes":
            out += _prepare(values[0], qubits)
        else:
            if name == "unitary" and np.ndim(values[0]) != 2:
                raise ValueError("a batch of matrices cannot be decomposed")
            out += rewrite(name, qubits, tuple(values))
    return out


def _prepare(state, qubits) -> list:
    """Gates that make ``state`` from all zeros.

    Moettoenen et al. (2004, arXiv:quant-ph/0407010): rotations whose angle
    depends on the earlier qubits set the sizes of the amplitudes (Eq. 8), then
    the same kind of ``rz`` rotations sets their phases (Eq. 5). At most
    ``2**(n+1) - 2n - 2`` CNOT gates.
    """
    state = np.asarray(state, dtype=complex)
    if state.ndim != 1:
        raise ValueError("a batch of start states cannot be decomposed")
    n = len(qubits)
    sizes, phases = np.abs(state) / np.linalg.norm(state), np.angle(state)

    rz_angles = [None] * n
    for level in reversed(range(n)):
        pairs = phases.reshape(-1, 2)
        rz_angles[level] = pairs[:, 1] - pairs[:, 0]
        phases = pairs.mean(axis=1)

    gates = []
    for level in range(n):
        halves = np.linalg.norm(sizes.reshape(2**level, 2, -1), axis=2)
        ry_angles = 2 * np.arctan2(halves[:, 1], halves[:, 0])
        controls, target = list(qubits[:level]), qubits[level]
        ry = multiplexed("ry", ry_angles, controls, target)
        # Mirrored, so that the CNOT next to the ry gates cancels.
        rz = multiplexed("rz", rz_angles[level], controls, target)[::-1]
        if ry and rz and ry[-1] == rz[0]:
            ry, rz = ry[:-1], rz[1:]
        gates += ry + rz
    if abs(phases[0]) > 1e-12:
        gates.append(("gphase", (), float(phases[0])))
    return gates


def decompose(circuit: Circuit) -> Circuit:
    """The same circuit using only ``rz``, ``ry``, ``cx`` and ``gphase``.

    Measurement, reset, classical steps, delays and barriers stay; the blocks of ``if`` and
    ``while`` are rewritten too. The gate count is not the smallest possible; see
    :func:`qcml.circuits.simplify.simplify` to remove some.

    Raises:
        ValueError: For a batch of matrices or start states.

    Examples:
        >>> from qcml.circuits import Circuit
        >>> from qcml.circuits.decompose import decompose
        >>> [gate[0] for gate in decompose(Circuit(2, [("swap", (0, 1))])).gates]
        ['cx', 'cx', 'cx']
    """
    return Circuit(circuit.n_qubits, _decompose(circuit.gates))
