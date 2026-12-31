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
"""Noisy circuits for more qubits: many runs with errors drawn at random.

A *trajectory* is one run of the circuit on a state vector (or a matrix product
state). At each error, one of its Kraus operators ``K_i`` is picked with chance
``<psi| K_i^dagger K_i |psi>`` and applied (Isakov et al., 2021,
arXiv:2111.02396). The average over many trajectories is the exact noisy result,
up to a statistical error that shrinks as one over the square root of their
number.

Version read: arXiv:2111.02396v1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qcml import _native
from qcml import mps as _mps
from qcml.backends import density
from qcml.backends.base import _check_words, expectation_of_state
from qcml.circuits import Circuit
from qcml.circuits.matrices import gate_matrix
from qcml.noise import NoiseModel

__all__ = ["MAX_QUBITS", "TrajectoryResult", "simulate_trajectories"]

MAX_QUBITS = 24
"""Largest circuit with state vectors."""


@dataclass(frozen=True)
class TrajectoryResult:
    """The result of :func:`simulate_trajectories`.

    Attributes:
        value: Mean of the observable, or ``None`` without one.
        standard_error: Statistical error of ``value``, or ``None``.
        samples: One measurement of all qubits per trajectory, with readout
            errors, shape ``(trajectories, n_qubits)``.
        truncation_error: Largest share of a state that a matrix product state
            trajectory dropped (0 for state vectors).
    """

    value: float | None
    standard_error: float | None
    samples: np.ndarray
    truncation_error: float = 0.0


def _mixture(kraus) -> list[float] | None:
    """The chances, if they do not depend on the state (``K^dagger K = p I``)."""
    chances = []
    for matrix in kraus:
        square = matrix.conj().T @ matrix
        p = square[0, 0].real
        if not np.allclose(square, p * np.eye(len(square)), rtol=0, atol=1e-12):
            return None
        chances.append(p)
    return chances


class _SlowProcesses:
    """The values of the wandering frequencies, sampled exactly.

    Over a step ``dt`` the new value and the integral of the old path are two
    correlated Gaussians (D. Gillespie, Phys. Rev. E 54, 2084, 1996).
    """

    def __init__(self, noise: NoiseModel, n: int, rng: np.random.Generator):
        self.rng = rng
        self.processes = [
            (p.sigma, p.correlation_time, q)
            for p in noise.slow
            for q in range(n)
            if p.qubits is None or q in p.qubits
        ]
        self.values = np.zeros(len(self.processes))
        self.start()

    def start(self) -> None:
        """Values that know nothing of the past."""
        for i, (sigma, _, _) in enumerate(self.processes):
            self.values[i] = sigma * self.rng.standard_normal()

    def step(self, i: int, dt: float) -> float:
        """Move process ``i`` on by ``dt``; returns the angle turned meanwhile."""
        sigma, tau, _ = self.processes[i]
        x, a = self.values[i], dt / tau
        if not a:
            return x * dt
        keep = np.exp(-a)
        gone = -np.expm1(-a)
        var_x = sigma**2 * -np.expm1(-2 * a)
        # the exact expression loses all digits for short steps
        shape = 2 * a**3 / 3 - a**4 / 2 if a < 1e-3 else 2 * a - gone * (2 + gone)
        var_angle = (sigma * tau) ** 2 * shape
        both = sigma**2 * tau * gone**2
        first, second = self.rng.standard_normal(2)
        kick = np.sqrt(var_x) * first
        share = both / var_x if var_x else 0.0
        rest = np.sqrt(max(var_angle - share * both, 0.0))
        self.values[i] = x * keep + kick
        return x * tau * gone + share * kick + rest * second

    def angle(self, qubit: int, seconds: float) -> float:
        return sum(
            self.step(i, seconds)
            for i, (_, _, q) in enumerate(self.processes)
            if q == qubit
        )

    def pause(self, seconds: float) -> None:
        """Time between two runs, unseen by the qubits."""
        for i in range(len(self.processes)):
            self.step(i, seconds)


class _Trajectory:
    """One run; the methods of the density matrix, but errors are drawn."""

    def __init__(self, n: int, rng: np.random.Generator, known: dict) -> None:
        self.n = n
        self.rng = rng
        self.known = known  # the chances of errors seen before, kept between runs

    def mixture(self, kraus) -> list[float] | None:
        key = b"".join(matrix.tobytes() for matrix in kraus)
        if key not in self.known:
            self.known[key] = _mixture(kraus)
        return self.known[key]

    def pick(self, chances) -> int:
        total = np.cumsum(chances)
        return min(
            int(np.searchsorted(total, self.rng.random() * total[-1], side="right")),
            len(total) - 1,
        )

    slow = None

    def elapse(self, state, qubit: int, seconds: float):
        if self.slow is None:
            return state
        angle = self.slow.angle(qubit, seconds)
        if not angle:
            return state
        return self.gate(state, "rz", (qubit,), (float(angle),))

    def reset(self, state, qubit: int):
        kraus = [np.array([[1, 0], [0, 0]]), np.array([[0, 1], [0, 0]])]
        return self.channel(state, kraus, (qubit,))

    def after_gate(self, state, qubits: tuple):
        return state

    def weight(self, state) -> float:
        return 1.0

    def add(self, branches: dict, key: tuple, state) -> None:
        branches[key] = state

    def measure(self, out: dict, key, state, qubit: int, bit: int, noise) -> None:
        projectors = [np.diag([1.0, 0.0]), np.diag([0.0, 1.0])]
        state, outcome = self.draw(state, projectors, (qubit,))
        if self.rng.random() < noise.readout_of(qubit)[outcome]:
            outcome = 1 - outcome
        out[density._with_bit(key, bit, outcome)] = state

    def channel(self, state, kraus, qubits: tuple):
        return self.draw(state, kraus, qubits)[0]


class _StateVector(_Trajectory):
    def start(self, gates: list):
        state = np.zeros(2**self.n, dtype=complex)
        state[0] = 1
        state = state.reshape((2,) * self.n)
        if gates and gates[0][0] == "amplitudes":
            _, qubits, amplitudes = gates[0]
            amplitudes = np.asarray(amplitudes) / np.linalg.norm(amplitudes)
            k = len(qubits)
            state = np.zeros_like(state)
            where = [slice(None) if q in qubits else 0 for q in range(self.n)]
            order = np.argsort(np.argsort(qubits))
            table = amplitudes.reshape((2,) * k)
            state[tuple(where)] = np.moveaxis(table, range(k), order)
            gates = gates[1:]
        return state, gates

    def apply(self, state, matrix, qubits: tuple):
        k = len(qubits)
        if not k:
            return state * matrix[0, 0]
        out = _native.apply_matrix(
            np.ascontiguousarray(state, dtype=complex).reshape(-1),
            np.ascontiguousarray(matrix, dtype=complex),
            list(qubits),
        )
        return out.reshape(state.shape)

    def gate(self, state, name: str, qubits: tuple, values):
        return self.apply(state, gate_matrix(name, len(qubits), values), qubits)

    def draw(self, state, kraus, qubits: tuple):
        chances = self.mixture(kraus)
        if chances is not None:
            i = self.pick(chances)
            return self.apply(state, kraus[i] / np.sqrt(chances[i]), qubits), i
        results = [self.apply(state, matrix, qubits) for matrix in kraus]
        chances = [np.vdot(r, r).real for r in results]
        i = self.pick(chances)
        return results[i] / np.sqrt(chances[i]), i

    def expectation(self, state, observable) -> float:
        return float(expectation_of_state(state.reshape(-1), observable, self.n))

    def sample(self, state) -> np.ndarray:
        outcome = self.pick(np.abs(state.reshape(-1)) ** 2)
        return (outcome >> np.arange(self.n - 1, -1, -1)) & 1


class _MatrixProduct(_Trajectory):
    def __init__(self, n: int, rng, known, max_bond, cutoff: float) -> None:
        super().__init__(n, rng, known)
        self.max_bond = max_bond
        self.cutoff = cutoff

    def start(self, gates: list):
        return _mps.MatrixProductState(self.n, self.max_bond, self.cutoff), gates

    def gate(self, state, name: str, qubits: tuple, values):
        _mps._apply_gate(state, name, qubits, values)
        return state

    def draw(self, state, kraus, qubits: tuple):
        if len(qubits) > 2:
            raise ValueError("matrix product states take errors on 1 or 2 qubits")
        if not qubits:
            return state, 0
        chances = self.mixture(kraus)
        if chances is None:
            rho = state.reduced_density_matrix(qubits)
            chances = [np.trace(k @ rho @ k.conj().T).real for k in kraus]
        i = self.pick(chances)
        matrix = kraus[i] / np.sqrt(chances[i])
        if len(qubits) == 1:
            # a matrix that is not unitary must act where the norm is kept
            state._move_centre(qubits[0])
        state.apply(matrix, qubits)
        return state, i

    def expectation(self, state, observable) -> float:
        return state.expectation(observable)

    def sample(self, state) -> np.ndarray:
        return state.sample(1, seed=int(self.rng.integers(2**63)))[0]


def simulate_trajectories(
    circuit: Circuit,
    noise: NoiseModel,
    observable=None,
    params=None,
    *,
    trajectories: int = 1000,
    seed: int = 0,
    method: str = "statevector",
    max_bond: int | None = None,
    cutoff: float = 1e-12,
    time_between_runs: float | None = None,
) -> TrajectoryResult:
    """Run a noisy circuit many times with errors drawn at random.

    Args:
        circuit: The circuit; measurements and ``if`` are allowed.
        noise: Errors to add.
        observable: Pairs ``(word, coefficient)`` to average, or ``None``.
        params: Values of the parameters, one set.
        trajectories: Number of runs.
        seed: Seed of the random draws.
        method: ``"statevector"`` (up to 24 qubits) or ``"mps"`` (more qubits,
            if they are not strongly linked).
        max_bond: For ``"mps"``: largest bond dimension, see
            :func:`qcml.mps.simulate`.
        cutoff: For ``"mps"``: smallest singular value kept.
        time_between_runs: Seconds from the end of one run to the start of the
            next, so that slow noise (``noise.slow``) *drifts*: neighbouring
            runs see similar errors. ``None``: every run is independent. With a
            value, the runs are not independent samples, and ``standard_error``
            is too small if the noise changes slowly.

    Returns:
        The mean, its statistical error and one measurement per run.

    Raises:
        ValueError: For bad arguments.

    Example:
        >>> from qcml.circuits import Circuit
        >>> from qcml.noise import NoiseModel
        >>> from qcml.trajectories import simulate_trajectories
        >>> flip = Circuit(16, [("x", (0,))])
        >>> noise = NoiseModel(amplitude_damping=0.3)
        >>> word = "Z" + "I" * 15
        >>> result = simulate_trajectories(
        ...     flip, noise, [(word, 1.0)], trajectories=200, seed=1
        ... )
        >>> abs(result.value - (-0.4)) < 4 * result.standard_error
        True
    """
    n = circuit.n_qubits
    if int(trajectories) != trajectories or trajectories < 2:
        raise ValueError(f"trajectories must be an integer above 1: {trajectories!r}")
    if method not in ("statevector", "mps"):
        raise ValueError(f"method must be 'statevector' or 'mps', got {method!r}")
    if method == "statevector" and n > MAX_QUBITS:
        raise ValueError(
            f"{n} qubits are too many for state vectors (limit {MAX_QUBITS}); "
            "use method='mps'"
        )
    noise.check_qubits(n)
    if noise.leakage or noise.seepage:
        raise ValueError("leakage needs three levels: use qcml.leakage")
    if observable is not None:
        observable = list(observable)
        _check_words(observable, n)
    params = np.asarray(circuit.check_params(params), dtype=float)
    if params.ndim != 1:
        raise ValueError("one set of parameters")
    gates = list(circuit.resolved(params))

    rng = np.random.default_rng(seed)
    errors = [noise.readout_of(q) for q in range(n)]
    values = np.empty(int(trajectories))
    samples = np.empty((int(trajectories), n), dtype=np.int64)
    truncation = 0.0
    known: dict = {}
    if time_between_runs is not None and not time_between_runs >= 0:
        raise ValueError("time_between_runs cannot be negative")
    slow = _SlowProcesses(noise, n, rng) if noise.slow else None
    for t in range(int(trajectories)):
        ops = (
            _StateVector(n, rng, known)
            if method == "statevector"
            else _MatrixProduct(n, rng, known, max_bond, cutoff)
        )
        if slow is not None and t:
            if time_between_runs is None:
                slow.start()
            elif time_between_runs:
                slow.pause(time_between_runs)
        ops.slow = slow
        state, rest = ops.start(gates)
        branches = density._run(rest, {(0,) * circuit.n_bits: state}, noise, ops)
        (state,) = branches.values()
        if observable is not None:
            values[t] = ops.expectation(state, observable)
        bits = ops.sample(state)
        wrong = [errors[q][bit] for q, bit in enumerate(bits)]
        samples[t] = bits ^ (rng.random(n) < wrong)
        if method == "mps":
            truncation = max(truncation, state.truncation_error)
    if observable is None:
        return TrajectoryResult(None, None, samples, truncation)
    error = values.std(ddof=1) / np.sqrt(len(values))
    return TrajectoryResult(float(values.mean()), float(error), samples, truncation)
