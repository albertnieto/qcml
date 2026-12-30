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

"""Quantum singular value transformation (Gilyen, Su, Low and Wiebe, 2019).

A circuit that applies a polynomial ``P`` to the singular values of a
block-encoded matrix. ``P`` is described by *phases* ``phi_0 .. phi_d`` in the
convention of quantum signal processing (Martyn et al., 2021):
``P(x) = <0| e^{i phi_0 Z} W(x) e^{i phi_1 Z} ... W(x) e^{i phi_d Z} |0>`` with
``W(x) = [[x, i sqrt(1 - x^2)], [i sqrt(1 - x^2), x]]``.

Sources: Gilyen, Su, Low and Wiebe, arXiv:1806.01838v1, Corollary 8 (which polynomials
phases can make) and Theorem 17 (singular value transformation by alternating phase
modulation).
"""

from __future__ import annotations

import warnings

import numpy as np
from numpy.polynomial import chebyshev
from scipy.optimize import least_squares
from sklearn.exceptions import ConvergenceWarning

from qcml.algorithms._controlled import controlled, fixed_gates
from qcml.algorithms.block_encoding import BlockEncoding
from qcml.circuits import Circuit


def _signal(phases: np.ndarray, x: np.ndarray) -> np.ndarray:
    """``P(x)`` for every ``x``."""
    s = 1j * np.sqrt(1 - x * x)
    turn = np.exp(1j * phases)
    # The top row of the product, built from the left.
    a = np.full(len(x), turn[0])
    b = np.zeros(len(x), dtype=complex)
    for factor in turn[1:]:
        a, b = (a * x + b * s) * factor, (a * s + b * x) * np.conj(factor)
    return a


def qsp_phases(coefficients, max_iterations: int = 500) -> np.ndarray:
    """Phases whose ``Re P(x)`` is the given polynomial.

    Solves for symmetric phases by least squares, starting from
    ``(pi/4, 0, ..., 0, pi/4)`` (Dong, Meng, Whaley and Lin, 2021).

    Args:
        coefficients: ``c_0 .. c_d`` of ``sum_k c_k T_k(x)`` (Chebyshev
            polynomials; see :func:`numpy.polynomial.chebyshev.chebinterpolate`).
            Only even or only odd ``k`` may be non-zero, matching ``d``, and the
            polynomial must stay between -1 and 1 on ``[-1, 1]``.
        max_iterations: Limit of the solver.

    Returns:
        ``d + 1`` phases.

    Raises:
        ValueError: If no circuit can do this polynomial.

    Warns:
        ConvergenceWarning: If the phases found are not exact. Polynomials that
            reach -1 or 1 are the hardest; scale them by 0.9 or so.

    Example:
        >>> from qcml.algorithms import qsp_phases
        >>> len(qsp_phases([0, 0.5, 0, 0.3]))  # 0.5 T_1 + 0.3 T_3
        4
    """
    target = np.asarray(coefficients, dtype=float)
    if target.ndim != 1 or len(target) < 2:
        raise ValueError("the polynomial needs degree 1 or more")
    degree = len(target) - 1
    if np.abs(target[(degree + 1) % 2 :: 2]).max() > 1e-12:
        raise ValueError(
            f"a polynomial of degree {degree} must have the parity of its degree: "
            "only even or only odd terms"
        )
    grid = np.cos(np.linspace(0, np.pi, 20 * degree + 1))
    if np.abs(chebyshev.chebval(grid, target)).max() > 1 + 1e-12:
        raise ValueError("the polynomial must stay between -1 and 1 on [-1, 1]")

    half = degree // 2 + 1
    nodes = np.cos((2 * np.arange(1, half + 1) - 1) * np.pi / (4 * half))
    values = chebyshev.chebval(nodes, target)

    def full(free):
        return np.concatenate([free, free[: degree + 1 - half][::-1]])

    start = np.zeros(half)
    start[0] = np.pi / 4
    solved = least_squares(
        lambda free: _signal(full(free), nodes).real - values,
        start,
        xtol=1e-15,
        ftol=1e-15,
        gtol=1e-15,
        max_nfev=max_iterations,
    )
    phases = full(solved.x)
    error = np.abs(_signal(phases, grid).real - chebyshev.chebval(grid, target)).max()
    if error > 1e-8:
        warnings.warn(
            f"the phases are only accurate to {error:.1e}",
            ConvergenceWarning,
            stacklevel=2,
        )
    return phases


def qsvt_circuit(encoding: BlockEncoding, phases, *, real_part: bool = True) -> Circuit:
    """Apply a polynomial to the singular values of a block-encoded matrix.

    With ``A / alpha = W S V+`` (singular value decomposition), the top-left
    corner of the circuit's matrix (all extra qubits 0) is ``W P(S) V+`` for odd
    degree and ``V P(S) V+`` for even degree. For a Hermitian matrix that is
    ``P(A / alpha)``. The circuit uses the encoding and its inverse ``d`` times.

    Args:
        encoding: From :func:`~qcml.algorithms.block_encode`.
        phases: ``d + 1`` phases, see :func:`qsp_phases`.
        real_part: Use ``Re P``, which needs one more extra qubit (qubit 0);
            otherwise the complex ``P`` itself.

    Raises:
        ValueError: With fewer than two phases.
    """
    phases = np.asarray(phases, dtype=float)
    if phases.ndim != 1 or len(phases) < 2:
        raise ValueError(f"at least two phases are needed, got {phases!r}")
    degree = len(phases) - 1
    offset = int(real_part)
    ancillas = tuple(range(offset, offset + encoding.n_ancillas))
    forwards = fixed_gates(encoding.circuit, offset)
    backwards = fixed_gates(encoding.circuit.inverse(), offset)
    flip = [("x", (q,)) for q in ancillas]

    # From the textbook W(x) to the reflection that a block encoding performs.
    shift = np.full(degree + 1, np.pi / 2)
    shift[[0, -1]] = np.pi / 4

    def on_zero(gate: tuple) -> list[tuple]:
        """``gate`` only where all extra qubits of the encoding are 0."""
        return [*flip, *controlled([gate], ancillas), *flip]

    def rotate(phi: float, turn: float) -> list[tuple]:
        """``exp(i (phi Z - turn) (2 Pi - I))``, ``Z`` on qubit 0."""
        angle = -turn if real_part else phi - turn
        last = ancillas[-1]
        gates = [("gphase", (), -angle)]
        gates += [
            *flip,
            *controlled([("p", (last,), 2 * angle)], ancillas[:-1]),
            *flip,
        ]
        if real_part:  # +phi where qubit 0 is 0, -phi where it is 1
            gates += [("rz", (0,), 2 * phi), *on_zero(("rz", (0,), -4 * phi))]
        return gates

    gates: list[tuple] = [("h", (0,))] if real_part else []
    for step in range(degree + 1):
        k = degree - step
        gates += rotate(phases[k], shift[k])
        if step < degree:
            gates += backwards if step % 2 else forwards
    gates.append(("gphase", (), degree * np.pi / 2))
    if real_part:
        gates.append(("h", (0,)))
    return Circuit(encoding.circuit.n_qubits + offset, gates)
