# Copyright 2024 Albert Nieto

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Gate matrices for the state-vector simulator.

Every function returns the unitary matrix of a gate as an array of the chosen
backend. Two-qubit matrices use the basis order ``|00>, |01>, |10>, |11>``,
where the first qubit is the control for controlled gates.

:data:`GATES` maps gate names to ``(number_of_qubits, builder)`` pairs and is
what :class:`~qcml.simulator.QuantumSimulator` uses to look gates up.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable
from numbers import Number
from typing import Any

from .backend import ArrayBackend, get_backend

_SQRT1_2 = 1 / math.sqrt(2)


def _bk(backend: ArrayBackend | None) -> ArrayBackend:
    return get_backend() if backend is None else backend


def _cos_sin(theta, backend: ArrayBackend):
    """Return ``cos(theta / 2)`` and ``sin(theta / 2)``.

    Plain Python numbers use :mod:`math`; arrays (including JAX tracers, so the
    gates stay differentiable) use the backend's functions.
    """
    if isinstance(theta, Number):
        return math.cos(theta / 2), math.sin(theta / 2)
    return backend.xp.cos(theta / 2), backend.xp.sin(theta / 2)


def _phase(theta, backend: ArrayBackend):
    """Return ``exp(-i theta / 2)`` and ``exp(i theta / 2)``."""
    if isinstance(theta, Number):
        return cmath.exp(-0.5j * theta), cmath.exp(0.5j * theta)
    return backend.xp.exp(-0.5j * theta), backend.xp.exp(0.5j * theta)


def identity_gate(backend: ArrayBackend | None = None):
    """Single-qubit identity."""
    return _bk(backend).asarray([[1, 0], [0, 1]])


def X_gate(backend: ArrayBackend | None = None):
    """Pauli-X (NOT) gate."""
    return _bk(backend).asarray([[0, 1], [1, 0]])


def Y_gate(backend: ArrayBackend | None = None):
    """Pauli-Y gate."""
    return _bk(backend).asarray([[0, -1j], [1j, 0]])


def Z_gate(backend: ArrayBackend | None = None):
    """Pauli-Z gate."""
    return _bk(backend).asarray([[1, 0], [0, -1]])


def H_gate(backend: ArrayBackend | None = None):
    """Hadamard gate."""
    return _bk(backend).asarray([[_SQRT1_2, _SQRT1_2], [_SQRT1_2, -_SQRT1_2]])


def S_gate(backend: ArrayBackend | None = None):
    """Phase gate ``diag(1, i)``."""
    return _bk(backend).asarray([[1, 0], [0, 1j]])


def T_gate(backend: ArrayBackend | None = None):
    """T gate ``diag(1, exp(i pi / 4))``."""
    return _bk(backend).asarray([[1, 0], [0, cmath.exp(1j * math.pi / 4)]])


def RX_gate(theta, backend: ArrayBackend | None = None):
    """Rotation around the X axis: ``exp(-i theta X / 2)``."""
    bk = _bk(backend)
    c, s = _cos_sin(theta, bk)
    return bk.asarray([[c, -1j * s], [-1j * s, c]])


def RY_gate(theta, backend: ArrayBackend | None = None):
    """Rotation around the Y axis: ``exp(-i theta Y / 2)``."""
    bk = _bk(backend)
    c, s = _cos_sin(theta, bk)
    return bk.asarray([[c, -s], [s, c]])


def RZ_gate(theta, backend: ArrayBackend | None = None):
    """Rotation around the Z axis: ``exp(-i theta Z / 2)``."""
    bk = _bk(backend)
    minus, plus = _phase(theta, bk)
    return bk.asarray([[minus, 0], [0, plus]])


def CNOT_gate(backend: ArrayBackend | None = None):
    """Controlled-NOT. The first qubit is the control."""
    return _bk(backend).asarray(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]
    )


def CZ_gate(backend: ArrayBackend | None = None):
    """Controlled-Z."""
    return _bk(backend).asarray(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]]
    )


def SWAP_gate(backend: ArrayBackend | None = None):
    """Swap the states of two qubits."""
    return _bk(backend).asarray(
        [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
    )


GateBuilder = Callable[..., Any]

GATES: dict[str, tuple[int, GateBuilder]] = {
    "I": (1, identity_gate),
    "X": (1, X_gate),
    "Y": (1, Y_gate),
    "Z": (1, Z_gate),
    "H": (1, H_gate),
    "S": (1, S_gate),
    "T": (1, T_gate),
    "RX": (1, RX_gate),
    "RY": (1, RY_gate),
    "RZ": (1, RZ_gate),
    "CNOT": (2, CNOT_gate),
    "CX": (2, CNOT_gate),
    "CZ": (2, CZ_gate),
    "SWAP": (2, SWAP_gate),
}
"""Registry of supported gates: ``name -> (number_of_qubits, builder)``."""
