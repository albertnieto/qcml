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
have; its trace is the probability of those values.
"""

from __future__ import annotations

import functools

import numpy as np

from qcml import _native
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
    tensor = matrix.reshape((rho.shape[0],) * (2 * k))  # 3 levels with leakage
    inputs = list(range(k, 2 * k))
    rho = np.tensordot(tensor, rho, axes=(inputs, list(qubits)))
    rho = np.moveaxis(rho, range(k), qubits)
    columns = [n + q for q in qubits]
    rho = np.tensordot(tensor.conj(), rho, axes=(inputs, columns))
    return np.moveaxis(rho, range(k), columns)


def apply_channels(rho: np.ndarray, channels) -> np.ndarray:
    """``sum K rho K^dagger`` for each ``(kraus, qubits)``, one after another."""
    steps = [
        (np.array(kraus, dtype=complex, order="C", copy=None, ndmin=3), tuple(qubits))
        for kraus, qubits in channels
    ]
    return _native.apply_channels(np.ascontiguousarray(rho, dtype=complex), steps)


class _Waiting:
    """A density matrix and channels that nobody applied yet."""

    __slots__ = ("before", "step", "value")

    def __init__(self, before, step) -> None:
        self.before = before  # a matrix, or another one that waits
        self.step = step
        self.value = None


def _trace(rho) -> float:
    size = round(np.sqrt(rho.size))
    return float(np.trace(rho.reshape(size, size)).real)


class _DensityMatrix:
    """What the loop below does to a state; here, to a density matrix.

    Gates and errors are collected and applied in one call, when somebody needs the
    result (:meth:`settle`).

    :mod:`qcml.trajectories` has the same methods for state vectors and matrix
    product states, so that the rules of the noise are written only once.
    """

    def __init__(self, n: int, apply=None) -> None:
        self.n = n
        self.apply = apply or apply_channels

    def gate(self, rho, name: str, qubits: tuple, values):
        return self.channel(rho, [gate_matrix(name, len(qubits), values)], qubits)

    def channel(self, rho, kraus, qubits: tuple):
        if not qubits:  # a global phase
            return self.settle(rho) * sum(abs(k[0, 0]) ** 2 for k in kraus)
        return _Waiting(rho, (np.array(kraus, dtype=complex, order="C"), qubits))

    def settle(self, rho) -> np.ndarray:
        """The matrix after everything that was collected."""
        steps = []
        state = rho
        while isinstance(state, _Waiting):
            if state.value is not None:
                state = state.value
                break
            steps.append(state.step)
            state = state.before
        if steps:
            shape = state.shape
            state = np.asarray(self.apply(state, steps[::-1]), dtype=complex)
            if state.shape != shape:
                raise ValueError(
                    f"a density matrix of shape {shape} became one of shape {state.shape}"
                )
            rho.value, rho.before = state, None
        return state

    def reset(self, rho, qubit: int):
        kraus = [np.array([[1, 0], [0, 0]]), np.array([[0, 1], [0, 0]])]
        return self.channel(rho, kraus, (qubit,))

    def elapse(self, rho, qubit: int, seconds: float):
        """``qubit`` lives through ``seconds``, for errors that need the time."""
        return rho

    def after_gate(self, rho, qubits: tuple):
        """Errors of a kind that only some simulators have."""
        return rho

    def weight(self, rho) -> float:
        """The probability of this branch."""
        return _trace(self.settle(rho))

    def add(self, branches: dict, key: tuple, rho) -> None:
        rho = self.settle(rho)
        if self.weight(rho) > _EMPTY:
            branches[key] = branches[key] + rho if key in branches else rho

    def measure(self, out: dict, key, rho, qubit: int, bit: int, noise) -> None:
        """Both results of measuring, each also possibly reported wrongly."""
        rho = self.settle(rho)
        for outcome in (0, 1):
            projector = np.diag([1.0 - outcome, float(outcome)])
            projected = self.settle(self.channel(rho, [projector], (qubit,)))
            wrong = noise.readout_of(qubit)[outcome]
            self.add(out, _with_bit(key, bit, outcome), (1 - wrong) * projected)
            if wrong:
                self.add(out, _with_bit(key, bit, 1 - outcome), wrong * projected)


def _with_bit(key: tuple, index: int, value: int) -> tuple:
    return (*key[:index], value, *key[index + 1 :])


def _each(branches: dict, channels, qubit: int, ops) -> dict:
    """The one-qubit ``channels`` on ``qubit`` in every branch."""
    out = {}
    for key, state in branches.items():
        for kraus in channels:
            state = ops.channel(state, kraus, (qubit,))
        out[key] = state
    return out


def _elapse(branches: dict, qubit: int, seconds: float, ops) -> dict:
    return {k: ops.elapse(x, qubit, seconds) for k, x in branches.items()}


class _Clock:
    """When each qubit becomes free, used only if operations take time."""

    def __init__(self, ops, noise: NoiseModel) -> None:
        self.ops = ops
        self.free = [0.0] * ops.n
        self.noise = noise
        # Most gates of a circuit have the same errors.
        self.channels = functools.cache(noise.gate_channels)
        self.timed = noise.durations is not None

    def wait(self, branches: dict, qubits, until: float | None = None) -> dict:
        """Let ``qubits`` idle until the latest of them, or ``until``, is free."""
        if not self.timed or not len(qubits):
            return branches
        until = max(self.free[q] for q in qubits) if until is None else until
        for q in qubits:
            idle = until - self.free[q]
            if idle > 0:
                channels = self.noise.delay_channels(idle, q)
                branches = _each(branches, channels, q, self.ops)
                branches = _elapse(branches, q, idle, self.ops)
                self.free[q] = until
        return branches


def _run(gates, branches: dict, noise: NoiseModel, ops) -> dict:
    """Run a block; at its end every qubit has waited for the slowest one."""
    n = ops.n
    clock = _Clock(ops, noise)
    for name, qubits, *values in gates:
        out: dict = {}
        if name in ("if", "while", "barrier"):
            # steps that all listed qubits, or for control flow all, wait for
            branches = clock.wait(branches, qubits if name == "barrier" else range(n))
        elif name not in ("delay", "set"):
            branches = clock.wait(branches, qubits)
            if clock.timed and name != "barrier":
                # disturbed neighbours must have idled up to the gate's start
                start = max((clock.free[q] for q in qubits), default=0.0)
                near = noise.neighbours_of(name, qubits)
                behind = [q for q in near if clock.free[q] < start]
                branches = clock.wait(branches, behind, start)
        if name == "barrier":
            out = branches
        elif name == "delay":
            seconds = float(values[0])
            out = branches
            for q in qubits:
                out = _each(out, noise.delay_channels(seconds, q), q, ops)
                out = _elapse(out, q, seconds, ops)
                clock.free[q] += seconds
        elif name == "measure":
            (q,), bit = qubits, int(values[0])
            for key, state in branches.items():
                ops.measure(out, key, state, q, bit, noise)
        elif name == "reset":
            out = {k: ops.reset(x, qubits[0]) for k, x in branches.items()}
        elif name == "set":
            index, expression = values
            for key, state in branches.items():
                value = int(evaluate(expression, key)) & 1
                ops.add(out, _with_bit(key, index, value), state)
        elif name == "if":
            condition, then, other = values
            for block, wanted in ((then, True), (other, False)):
                chosen = {
                    k: x
                    for k, x in branches.items()
                    if bool(evaluate(condition, k)) is wanted
                }
                for key, state in _run(block, chosen, noise, ops).items():
                    ops.add(out, key, state)
        elif name == "while":
            out = _loop(values[0], values[1], branches, noise, ops)
        else:
            noise.check_gate(name, qubits)
            channels = clock.channels(name, tuple(qubits))
            for key, state in branches.items():
                state = ops.gate(state, name, qubits, values)
                for kraus, where in channels:
                    state = ops.channel(state, kraus, where)
                if noise.two_qubit_zz and len(qubits) == 2:
                    angle = (noise.two_qubit_zz,)
                    state = ops.gate(state, "rzz", qubits, angle)
                out[key] = ops.after_gate(state, qubits)
        branches = out
        if clock.timed and name not in ("delay", "set", "barrier", "if", "while"):
            seconds = noise.duration_of(name, qubits)
            for q in qubits:
                # a measured or reset qubit has its own errors for that step
                if seconds and name not in ("measure", "reset"):
                    channels = noise.relaxation_channels(seconds, q)
                    branches = _each(branches, channels, q, ops)
                if seconds:
                    branches = _elapse(branches, q, seconds, ops)
                clock.free[q] += seconds
    return clock.wait(branches, range(n))


def _loop(condition, body, branches: dict, noise: NoiseModel, ops) -> dict:
    done: dict = {}
    for _ in range(MAX_LOOP):
        running = {}
        for key, state in branches.items():
            if evaluate(condition, key):
                running[key] = state
            else:
                ops.add(done, key, state)
        if sum(ops.weight(x) for x in running.values()) < 1e-12:
            return done
        branches = _run(body, running, noise, ops)
    raise ValueError(
        f"a while loop does not end: still running after {MAX_LOOP} rounds"
    )


def _refuse_slow(noise: NoiseModel) -> None:
    if noise.slow:
        raise ValueError(
            "noise that is linked in time needs qcml.trajectories.simulate_trajectories"
        )


def simulate(
    n_qubits: int,
    n_bits: int,
    gates: list,
    start,
    noise: NoiseModel | None,
    apply=None,
) -> dict:
    """Density matrices by classical bit values.

    Args:
        n_qubits: Number of qubits.
        n_bits: Number of classical bits, all 0 at the start.
        gates: Resolved gates without batches and without ``amplitudes``.
        start: Start state vector of length ``2**n_qubits``.
        noise: Errors to add, or ``None``.
        apply: Replaces :func:`apply_channels`, see
            :meth:`qcml.backends.base.Backend.apply_channels`.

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
    noise = noise or NoiseModel()
    noise.check_qubits(n)
    if noise.leakage or noise.seepage:
        raise ValueError("leakage needs three levels: use qcml.leakage")
    _refuse_slow(noise)
    rho = np.outer(start, np.conj(start)).astype(complex)
    ops = _DensityMatrix(n, apply)
    branches = _run(gates, {(0,) * n_bits: rho}, noise, ops)
    return {key: ops.settle(rho) for key, rho in branches.items()}


def flip_probabilities(probs: np.ndarray, errors: list) -> np.ndarray:
    """Probabilities of the reported bits.

    ``errors`` has one pair ``(read 1 for a 0, read 0 for a 1)`` per qubit.
    """
    n = len(errors)
    table = probs.reshape((2,) * n)
    for q, (up, down) in enumerate(errors):
        confusion = np.array([[1 - up, down], [up, 1 - down]])
        table = np.moveaxis(np.tensordot(confusion, table, axes=(1, q)), 0, q)
    return table.reshape(-1)
