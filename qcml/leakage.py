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
r"""Qubits that leave their two states (leakage).

A real qubit has higher energy levels. Here each qubit has three: 0, 1 and a
leaked one, 2. After every gate, each of its qubits goes through the
*depolarizing leakage* channel of Wood and Gambetta (2017, arXiv:1704.03081,
Eq. 44) with leakage rate :math:`L_1` and seepage rate :math:`L_2`: a qubit in
0 or 1 leaks with chance :math:`L_1`; a leaked one returns with chance
:math:`L_2`, to 0 or 1 alike.

A gate acts only if none of its qubits has leaked. A leaked qubit is read as 1,
and ``reset`` brings it back to 0.

Version read: arXiv:1704.03081v1 (Eq. 44).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qcml import _native
from qcml.backends import density
from qcml.circuits import Circuit
from qcml.circuits.matrices import gate_matrix
from qcml.noise import NoiseModel

__all__ = ["MAX_QUBITS", "LeakageResult", "leakage_kraus", "simulate_leakage"]

MAX_QUBITS = 7
"""Largest circuit: a density matrix of ``3**n`` by ``3**n``."""


@dataclass(frozen=True)
class LeakageResult:
    """The result of :func:`simulate_leakage`.

    Attributes:
        density_matrix: Shape ``(3**n, 3**n)``, qubit 0 most significant.
        probabilities: Chance of each result of measuring all qubits, a leaked
            qubit read as 1, with readout errors; length ``2**n``.
        leaked: Chance that each qubit is in the third level.
        bits: Chance of each set of classical bits, as ``{"10": 0.5, ...}``.
    """

    density_matrix: np.ndarray
    probabilities: np.ndarray
    leaked: np.ndarray
    bits: dict[str, float]


def leakage_kraus(leakage: float, seepage: float) -> list[np.ndarray]:
    """The 3 by 3 Kraus matrices of Eq. 44, with no other error on 0 and 1."""

    def move(to: int, source: int, chance: float) -> np.ndarray:
        matrix = np.zeros((3, 3))
        matrix[to, source] = np.sqrt(chance)
        return matrix

    return [
        np.diag([1.0, 1.0, 0.0]) * np.sqrt(1 - leakage),  # stays in 0 and 1
        move(2, 0, leakage),
        move(2, 1, leakage),
        move(0, 2, seepage / 2),
        move(1, 2, seepage / 2),
        move(2, 2, 1 - seepage),
    ]


def _on_qubit_levels(k: int) -> np.ndarray:
    """Positions of the ``2**k`` basis states without leakage among ``3**k``."""
    index = np.zeros(1, dtype=int)
    for _ in range(k):
        index = np.concatenate([3 * index + level for level in (0, 1)])
        index.sort()
    return index


def _lift(matrix: np.ndarray, k: int) -> np.ndarray:
    """A matrix on ``k`` qubits, zero if one of them has leaked."""
    out = np.zeros((3**k, 3**k), dtype=complex)
    index = _on_qubit_levels(k)
    out[np.ix_(index, index)] = matrix
    return out


def _else(k: int) -> np.ndarray:
    """The identity on the states with a leaked qubit."""
    out = np.eye(3**k)
    index = _on_qubit_levels(k)
    out[index, index] = 0
    return out


def _sandwich(rho: np.ndarray, kraus, qubits: tuple) -> np.ndarray:
    """``sum K rho K^dagger`` for matrices on three-level ``qubits``."""
    out = _native.apply_qutrit_channel(
        np.ascontiguousarray(rho, dtype=complex).reshape(-1),
        np.array(kraus, dtype=complex, order="C"),
        list(qubits),
    )
    return out.reshape(rho.shape)


class _Qutrits(density._DensityMatrix):
    """The density matrix with a third level per qubit."""

    def __init__(self, n: int, noise: NoiseModel) -> None:
        super().__init__(n)
        self.leak = None
        if noise.leakage or noise.seepage:
            self.leak = leakage_kraus(noise.leakage, noise.seepage)

    def gate(self, rho, name: str, qubits: tuple, values):
        k = len(qubits)
        matrix = gate_matrix(name, k, values)
        if k:
            matrix = _lift(matrix, k) + _else(k)
        return (
            _sandwich(rho, [matrix], qubits)
            if k
            else density._apply(rho, matrix, qubits, 0)
        )

    def channel(self, rho, kraus, qubits: tuple):
        k = len(qubits)
        if not k or len(kraus[0]) == 3**k:
            lifted = kraus
        else:  # an error of the two levels leaves leaked qubits alone
            lifted = [_lift(matrix, k) for matrix in kraus]
            lifted.append(_else(k))
        if not k:
            return sum(density._apply(rho, m, qubits, 0) for m in lifted)
        return _sandwich(rho, lifted, qubits)

    def after_gate(self, rho, qubits: tuple):
        if self.leak is not None:
            for q in qubits:
                rho = self.channel(rho, self.leak, (q,))
        return rho

    def measure(self, out: dict, key, rho, qubit: int, bit: int, noise) -> None:
        for outcome, levels in ((0, (0,)), (1, (1, 2))):
            projectors = [np.diag(np.eye(3)[level]) for level in levels]
            projected = _sandwich(rho, projectors, (qubit,))
            wrong = noise.readout_of(qubit)[outcome]
            self.add(out, density._with_bit(key, bit, outcome), (1 - wrong) * projected)
            if wrong:
                flipped = density._with_bit(key, bit, 1 - outcome)
                self.add(out, flipped, wrong * projected)

    def reset(self, rho, qubit: int):
        return self.channel(
            rho, [np.outer(np.eye(3)[0], np.eye(3)[i]) for i in range(3)], (qubit,)
        )


def simulate_leakage(circuit: Circuit, noise: NoiseModel, params=None) -> LeakageResult:
    """Run a circuit with three levels per qubit.

    Args:
        circuit: The circuit; measurements and ``if`` are allowed.
        noise: Errors to add, with ``leakage`` and ``seepage``.
        params: Values of the parameters, one set.

    Raises:
        ValueError: With more than 7 qubits.

    Example:
        >>> from qcml.circuits import Circuit
        >>> from qcml.leakage import simulate_leakage
        >>> from qcml.noise import NoiseModel
        >>> gates = [("x", (0,))] * 4
        >>> result = simulate_leakage(Circuit(1, gates), NoiseModel(leakage=0.1))
        >>> round(float(result.leaked[0]), 4)  # 1 - 0.9**4
        0.3439
    """
    n = circuit.n_qubits
    if n > MAX_QUBITS:
        raise ValueError(f"{n} qubits are too many with leakage (limit {MAX_QUBITS})")
    noise.check_qubits(n)
    density._refuse_slow(noise)
    params = np.asarray(circuit.check_params(params), dtype=float)
    if params.ndim != 1:
        raise ValueError("one set of parameters")
    gates = list(circuit.resolved(params))

    start = np.zeros(3**n, dtype=complex)
    start[0] = 1
    if gates and gates[0][0] == "amplitudes":
        _, qubits, amplitudes = gates[0]
        index = np.arange(len(amplitudes))
        position = np.zeros_like(index)
        for j, q in enumerate(qubits):
            position += ((index >> (len(qubits) - 1 - j)) & 1) * 3 ** (n - 1 - q)
        start[0] = 0
        start[position] = np.asarray(amplitudes) / np.linalg.norm(amplitudes)
        gates = gates[1:]
    rho = np.outer(start, start.conj()).reshape((3,) * (2 * n))
    ops = _Qutrits(n, noise)
    branches = density._run(gates, {(0,) * circuit.n_bits: rho}, noise, ops)

    matrices = {key: r.reshape(3**n, 3**n) for key, r in branches.items()}
    total = sum(matrices.values())
    levels = np.clip(np.diagonal(total).real, 0, None).reshape((3,) * n)
    leaked = np.array([np.take(levels, 2, axis=q).sum() for q in range(n)], dtype=float)
    read = levels
    for q in range(n):  # a leaked qubit is read as 1
        zero, one, two = (np.take(read, i, axis=q) for i in range(3))
        read = np.stack([zero, one + two], axis=q)
    probabilities = density.flip_probabilities(
        read.reshape(-1), [noise.readout_of(q) for q in range(n)]
    )
    bits = {
        "".join(map(str, key)): float(np.trace(m).real)
        for key, m in sorted(matrices.items())
    }
    return LeakageResult(total, probabilities, leaked, bits)
