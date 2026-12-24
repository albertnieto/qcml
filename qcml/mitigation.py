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

"""Reducing the effect of errors on results: no extra qubits needed."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from qcml.circuits import Circuit

__all__ = ["correct_readout", "fold", "zero_noise_extrapolation"]


def fold(circuit: Circuit, scale: int) -> Circuit:
    """A circuit that does the same with ``scale`` times as many gates.

    ``U`` becomes ``U (U^-1 U)^((scale - 1) / 2)``. Without noise the result is
    unchanged; with gate noise the errors grow about ``scale`` times.

    Raises:
        ValueError: If ``scale`` is not a positive odd number, or the circuit
            cannot be inverted (measurement or ``amplitudes``).
    """
    if int(scale) != scale or scale < 1 or scale % 2 == 0:
        raise ValueError(f"scale must be a positive odd number, got {scale!r}")
    gates = list(circuit.gates)
    if scale > 1:
        gates += [*circuit.inverse().gates, *circuit.gates] * (int(scale) // 2)
    return Circuit(circuit.n_qubits, gates)


def zero_noise_extrapolation(
    run: Callable[[Circuit], float],
    circuit: Circuit,
    scales: Sequence[int] = (1, 3, 5),
    method: str = "richardson",
) -> float:
    """Estimate the value without noise from values with more noise.

    Runs folded circuits and extends the trend back to noise scale 0 (Temme,
    Bravyi and Gambetta, 2017; folding: Giurgica-Tiron et al., 2020). It is an
    estimate, not an exact result: folding multiplies the errors only roughly by
    the scale, because not every error changes the value equally.

    Args:
        run: ``run(circuit) -> value``, for example a noisy expectation value.
        circuit: A circuit with all values filled in or bound by ``run``.
        scales: Odd noise scales, see :func:`fold`.
        method: ``"richardson"`` (the polynomial through all points) or
            ``"linear"`` (a straight line fitted to them).

    Raises:
        ValueError: For an unknown method or fewer than two distinct scales.
    """
    if method not in ("richardson", "linear"):
        raise ValueError(f"method must be 'richardson' or 'linear', got {method!r}")
    if len(set(scales)) != len(scales) or len(scales) < 2:
        raise ValueError(f"give at least two different scales, got {scales}")
    values = [float(run(fold(circuit, scale))) for scale in scales]
    degree = len(scales) - 1 if method == "richardson" else 1
    return float(np.polyval(np.polyfit(scales, values, degree), 0.0))


def correct_readout(probabilities, error: float) -> np.ndarray:
    """Undo readout errors in measured probabilities.

    Each bit is wrong with probability ``error``; the known confusion matrix of
    every qubit is inverted. With estimated probabilities the inverse can give
    small negative numbers; they are set to 0 and the rest rescaled.

    Args:
        probabilities: Length ``2**n``.
        error: The readout error rate, below 0.5.

    Raises:
        ValueError: If ``error`` is not in ``[0, 0.5)``.
    """
    if not 0 <= error < 0.5:
        raise ValueError(f"the error rate must be in [0, 0.5), got {error}")
    probs = np.asarray(probabilities, dtype=float)
    n = probs.size.bit_length() - 1
    if probs.ndim != 1 or probs.size != 2**n:
        raise ValueError("probabilities must have length 2**n")
    inverse = np.linalg.inv(np.array([[1 - error, error], [error, 1 - error]]))
    table = probs.reshape((2,) * n)
    for q in range(n):
        table = np.moveaxis(np.tensordot(inverse, table, axes=(1, q)), 0, q)
    out = np.clip(table.reshape(-1), 0, None)
    return out / out.sum()
