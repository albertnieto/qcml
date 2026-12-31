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

"""Two-qubit gates with as few CNOT gates as possible.

Vatan and Williams, "Optimal quantum circuits for general two-qubit gates"
(2004, arXiv:quant-ph/0308006). Every two-qubit gate is (their equation 1)

``U = (A1 x A2) exp(i (a XX + b YY + c ZZ)) (A3 x A4)``

with one-qubit gates ``A``. The middle part needs at most three CNOT gates
(their figure 6, theorem 5), and fewer for special values of ``a, b, c``:
none if all are multiples of ``pi/2``, one if only one is left and it is
``pi/4``, two if one of them is zero (compare Vidal and Dawson, 2004,
arXiv:quant-ph/0307177, and Shende, Markov and Bullock, arXiv:quant-ph/0308033).

arXiv versions of the works named above: arXiv:quant-ph/0307177v2, quant-ph/0308006v3 and
quant-ph/0308033v3.
"""

from __future__ import annotations

import numpy as np

_PI = np.pi
_I = np.eye(2)
_X = np.array([[0, 1], [1, 0]])
_Y = np.array([[0, -1j], [1j, 0]])
_Z = np.diag([1, -1])
_H = (_X + _Z) / np.sqrt(2)
_PAULIS = (_X, _Y, _Z)
# The "magic" basis: in it, products of one-qubit gates become real matrices.
_MAGIC = np.array(
    [[1, 1j, 0, 0], [0, 0, 1j, 1], [0, 0, 1j, -1], [1, -1j, 0, 0]]
) / np.sqrt(2)
_ZERO = 1e-10  # an interaction this small is left out


def _rz(angle: float) -> np.ndarray:
    return np.diag(np.exp([-0.5j * angle, 0.5j * angle]))


def _ry(angle: float) -> np.ndarray:
    c, s = np.cos(angle / 2), np.sin(angle / 2)
    return np.array([[c, -s], [s, c]])


def _rx(angle: float) -> np.ndarray:
    c, s = np.cos(angle / 2), np.sin(angle / 2)
    return np.array([[c, -1j * s], [-1j * s, c]])


def one_qubit(matrix: np.ndarray, q: int) -> list:
    """``exp(i gamma) Rz(phi) Ry(theta) Rz(lam)`` as gates on qubit ``q``."""
    gamma = np.angle(np.linalg.det(matrix)) / 2
    special = matrix * np.exp(-1j * gamma)
    a, b = special[0, 0], special[1, 0]
    theta = 2 * np.arctan2(abs(b), abs(a))
    total = -2 * np.angle(a) if abs(a) > 1e-12 else 0.0
    difference = 2 * np.angle(b) if abs(b) > 1e-12 else 0.0
    phi, lam = (total + difference) / 2, (total - difference) / 2
    if abs(b) <= 1e-12:  # one rotation about z
        theta, phi, lam = 0.0, 0.0, total
    elif np.abs(special.imag).max() <= 1e-12:  # one rotation about y
        theta, phi, lam = 2 * np.arctan2(b.real, a.real), 0.0, 0.0
    gates = []
    for name, angle in (("rz", lam), ("ry", theta), ("rz", phi)):
        # A full turn is minus the identity: keep it as a phase.
        if abs(abs(angle) - 2 * _PI) < 1e-12:
            gamma += _PI
        elif abs(angle) > 1e-12:
            gates.append((name, (q,), float(angle)))
    gamma = (gamma + _PI) % (2 * _PI) - _PI
    if abs(gamma) > 1e-12:
        gates.append(("gphase", (), float(gamma)))
    return gates


def _factors(local: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``a`` and ``b`` with ``local = a x b``."""
    rearranged = local.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
    u, s, vh = np.linalg.svd(rearranged)
    scale = np.sqrt(s[0])
    return scale * u[:, 0].reshape(2, 2), scale * vh[0].reshape(2, 2)


def interaction_form(matrix: np.ndarray):
    """``matrix = exp(i phase) left N(a, b, c) right`` (Kraus and Cirac, 2001).

    ``left`` and ``right`` are pairs of one-qubit gates, ``N`` is
    ``exp(i (a XX + b YY + c ZZ))`` and ``a, b, c`` are in ``(-pi/4, pi/4]``.
    """
    u, _, vh = np.linalg.svd(np.asarray(matrix, dtype=complex))
    unitary = u @ vh
    phase = np.angle(np.linalg.det(unitary)) / 4
    v = _MAGIC.conj().T @ (unitary * np.exp(-1j * phase)) @ _MAGIC
    # v^T v = p d^2 p^T with a real orthogonal p: its real and imaginary parts
    # commute, so a generic mix of them has their common eigenvectors.
    w = v.T @ v
    rng = np.random.default_rng(0)
    best = None
    for _ in range(20):
        _, p = np.linalg.eigh(w.real + rng.normal() * w.imag)
        rest = p.T @ w @ p
        error = np.abs(rest - np.diag(np.diag(rest))).max()
        if best is None or error < best[0]:
            best = (error, p, np.diag(rest))
        if error < 1e-13:
            break
    _, p, squares = best
    d = np.exp(0.5j * np.angle(squares))
    if np.linalg.det(p) < 0:
        p = p * np.array([-1, 1, 1, 1])
    if np.prod(d).real < 0:
        d = d * np.array([-1, 1, 1, 1])
    k1 = (v @ p / d).real

    # The diagonals of I, XX, YY, ZZ in the magic basis give a, b and c.
    basis = [np.diag(_MAGIC.conj().T @ np.kron(m, m) @ _MAGIC) for m in (_I, *_PAULIS)]
    shift, *angles = np.linalg.solve(np.real(np.array(basis)).T, np.angle(d))
    left = _MAGIC @ k1 @ _MAGIC.conj().T
    right = _MAGIC @ p.T @ _MAGIC.conj().T
    phase += shift
    # N(a + pi/2, ...) = N(a, ...) i XX, and XX is made of one-qubit gates.
    for axis, pauli in enumerate(_PAULIS):
        turns = int(np.ceil(angles[axis] / (_PI / 2) - 0.5 - 1e-9))
        angles[axis] -= turns * _PI / 2
        phase += turns * _PI / 2
        if turns % 2:
            right = np.kron(pauli, pauli) @ right
    return phase, _factors(left), tuple(float(x) for x in angles), _factors(right)


def _two_cnots(x: float, z: float, basis: np.ndarray) -> list:
    """``exp(i (x XX + z ZZ))``, seen in another basis on both qubits.

    A CNOT turns ``X x I`` into ``XX`` and ``I x Z`` into ``ZZ``.
    """
    back = basis.conj().T
    return [
        (0, back),
        (1, back),
        "cx",
        (0, _rx(-2 * x)),
        (1, _rz(-2 * z)),
        "cx",
        (0, basis),
        (1, basis),
    ]


def _core(a: float, b: float, c: float) -> tuple[float, list]:
    """A phase and the steps for ``N(a, b, c)``; ``"cx"`` has control 0."""
    angles = (a, b, c)
    present = [axis for axis in range(3) if abs(angles[axis]) > _ZERO]
    if not present:
        return 0.0, []
    if len(present) == 1 and abs(abs(angles[present[0]]) - _PI / 4) < _ZERO:
        # CNOT = exp(i pi/4 (I - Z) x (I - X)) gives exp(i pi/4 ZX) with one
        # CNOT; a change of basis on each qubit turns ZX into XX, YY or ZZ.
        sign = np.sign(angles[present[0]])
        first, second = ((_H, _I), (_rx(-_PI / 2), _rz(_PI / 2)), (_I, _H))[present[0]]
        return -sign * _PI / 4, [
            (0, first.conj().T),
            (1, second.conj().T),
            "cx",
            (0, first @ _rz(-sign * _PI / 2)),
            (1, second @ _rx(-sign * _PI / 2)),
        ]
    if len(present) < 3:
        if abs(b) <= _ZERO:
            return 0.0, _two_cnots(a, c, _I)
        if abs(c) <= _ZERO:  # Rx(pi/2) turns Z into -Y and leaves X
            return 0.0, _two_cnots(a, b, _rx(_PI / 2))
        return 0.0, _two_cnots(b, c, _rz(_PI / 2))  # turns X into Y, leaves Z
    # Figure 6 of Vatan and Williams; their rotations turn the other way.
    return _PI / 4, [
        (1, _rz(_PI / 2)),
        "xc",
        (0, _rz(_PI / 2 - 2 * c)),
        (1, _ry(_PI / 2 - 2 * a)),
        "cx",
        (1, _ry(2 * b - _PI / 2)),
        "xc",
        (0, _rz(-_PI / 2)),
    ]


def two_qubit_gates(matrix: np.ndarray, first: int, second: int) -> list:
    """``rz``, ``ry``, ``cx`` and ``gphase`` gates with this 4 by 4 matrix.

    ``first`` is the most significant qubit of the matrix.
    """
    phase, left, angles, right = interaction_form(matrix)
    extra, steps = _core(*angles)
    phase += extra
    qubits = (first, second)
    pending = [right[0], right[1]]
    gates: list = []

    def flush() -> None:
        nonlocal phase
        for wire in (0, 1):
            for gate in one_qubit(pending[wire], qubits[wire]):
                if gate[0] == "gphase":
                    phase += gate[2]
                else:
                    gates.append(gate)
            pending[wire] = _I

    for step in steps:
        if step in ("cx", "xc"):
            flush()
            gates.append(("cx", qubits if step == "cx" else qubits[::-1]))
        else:
            wire, gate = step
            pending[wire] = gate @ pending[wire]
    pending = [left[0] @ pending[0], left[1] @ pending[1]]
    flush()
    phase = (phase + _PI) % (2 * _PI) - _PI
    if abs(phase) > 1e-12:
        gates.append(("gphase", (), float(phase)))
    return gates
