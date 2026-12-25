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

"""Exact simulation of circuits with measurement or noise.

The state is a *density matrix* for every set of values the classical bits can
have; its trace is the probability of those values. It is kept as an array with
one axis of size 2 per qubit for the rows and one per qubit for the columns.
"""

from __future__ import annotations

import numpy as np

from qcml.circuits.classical import evaluate
from qcml.circuits.matrices import gate_matrix
from qcml.noise import NoiseModel

MAX_QUBITS = 12
MAX_LOOP = 1000
_EMPTY = 1e-14  # a branch this unlikely is rounding error


def _apply(rho, matrix, qubits, n: int):
    """``K rho K^dagger`` for the matrix ``K`` on ``qubits``."""
    k = len(qubits)
    if not k:
        return rho * abs(matrix[0, 0]) ** 2
    tensor = matrix.reshape((2,) * (2 * k))
    inputs = list(range(k, 2 * k))
    rho = np.tensordot(tensor, rho, axes=(inputs, list(qubits)))
    rho = np.moveaxis(rho, range(k), qubits)
    columns = [n + q for q in qubits]
    rho = np.tensordot(tensor.conj(), rho, axes=(inputs, columns))
    return np.moveaxis(rho, range(k), columns)


def _channel(rho, kraus, qubit: int, n: int):
    return sum(_apply(rho, matrix, (qubit,), n) for matrix in kraus)


def _trace(rho, n: int) -> float:
    return float(np.trace(rho.reshape(2**n, 2**n)).real)


def _add(branches: dict, key: tuple, rho, n: int) -> None:
    if _trace(rho, n) > _EMPTY:
        branches[key] = branches[key] + rho if key in branches else rho


def _with_bit(key: tuple, index: int, value: int) -> tuple:
    return (*key[:index], value, *key[index + 1 :])


def _run(gates, branches: dict, n: int, noise: NoiseModel) -> dict:
    for name, qubits, *values in gates:
        out: dict = {}
        if name == "barrier":
            out = branches
        elif name == "delay":
            channels = noise.delay_channels(float(values[0]))
            for key, rho in branches.items():
                for q in qubits:
                    for kraus in channels:
                        rho = _channel(rho, kraus, q, n)
                out[key] = rho
        elif name == "measure":
            (q,), bit = qubits, int(values[0])
            for key, rho in branches.items():
                for outcome in (0, 1):
                    projector = np.diag([1.0 - outcome, float(outcome)])
                    projected = _apply(rho, projector, qubits, n)
                    wrong = noise.readout
                    _add(out, _with_bit(key, bit, outcome), (1 - wrong) * projected, n)
                    if wrong:
                        flipped = _with_bit(key, bit, 1 - outcome)
                        _add(out, flipped, wrong * projected, n)
        elif name == "reset":
            kraus = [np.array([[1, 0], [0, 0]]), np.array([[0, 1], [0, 0]])]
            out = {k: _channel(r, kraus, qubits[0], n) for k, r in branches.items()}
        elif name == "set":
            index, expression = values
            for key, rho in branches.items():
                value = int(evaluate(expression, key)) & 1
                _add(out, _with_bit(key, index, value), rho, n)
        elif name == "if":
            condition, then, other = values
            for block, wanted in ((then, True), (other, False)):
                chosen = {
                    k: r
                    for k, r in branches.items()
                    if bool(evaluate(condition, k)) is wanted
                }
                for key, rho in _run(block, chosen, n, noise).items():
                    _add(out, key, rho, n)
        elif name == "while":
            out = _loop(values[0], values[1], branches, n, noise)
        else:
            matrix = gate_matrix(name, len(qubits), values)
            channels = noise.channels(len(qubits))
            for key, rho in branches.items():
                rho = _apply(rho, matrix, qubits, n)
                for q in qubits:
                    for kraus in channels:
                        rho = _channel(rho, kraus, q, n)
                if noise.two_qubit_zz and len(qubits) == 2:
                    zz = gate_matrix("rzz", 2, (noise.two_qubit_zz,))
                    rho = _apply(rho, zz, qubits, n)
                out[key] = rho
        branches = out
    return branches


def _loop(condition, body, branches: dict, n: int, noise: NoiseModel) -> dict:
    done: dict = {}
    for _ in range(MAX_LOOP):
        running = {}
        for key, rho in branches.items():
            if evaluate(condition, key):
                running[key] = rho
            else:
                _add(done, key, rho, n)
        if sum(_trace(rho, n) for rho in running.values()) < 1e-12:
            return done
        branches = _run(body, running, n, noise)
    raise ValueError(
        f"a while loop does not end: still running after {MAX_LOOP} rounds"
    )


def simulate(
    n_qubits: int, n_bits: int, gates: list, start, noise: NoiseModel | None
) -> dict:
    """Density matrices by classical bit values.

    Args:
        n_qubits: Number of qubits.
        n_bits: Number of classical bits, all 0 at the start.
        gates: Resolved gates without batches and without ``amplitudes``.
        start: Start state vector of length ``2**n_qubits``.
        noise: Errors to add, or ``None``.

    Returns:
        ``{bit values: matrix of shape (2**n, 2**n)}``.

    Raises:
        ValueError: With too many qubits or a loop that does not end.
    """
    if n_qubits > MAX_QUBITS:
        raise ValueError(
            f"{n_qubits} qubits are too many for a density matrix (limit {MAX_QUBITS})"
        )
    n = n_qubits
    rho = np.outer(start, np.conj(start)).reshape((2,) * (2 * n))
    branches = _run(gates, {(0,) * n_bits: rho}, n, noise or NoiseModel())
    return {key: rho.reshape(2**n, 2**n) for key, rho in branches.items()}


def flip_probabilities(probs: np.ndarray, error: float) -> np.ndarray:
    """Probabilities of the reported bits when each is wrong with chance ``error``."""
    n = len(probs).bit_length() - 1
    confusion = np.array([[1 - error, error], [error, 1 - error]])
    table = probs.reshape((2,) * n)
    for q in range(n):
        table = np.moveaxis(np.tensordot(confusion, table, axes=(1, q)), 0, q)
    return table.reshape(-1)
