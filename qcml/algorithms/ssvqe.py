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

"""SSVQE: subspace-search VQE (Nakanishi, Mitarai and Fujii, 2019).

Source: Nakanishi, Mitarai and Fujii, arXiv:1810.09434v2, section II.C, "Weighted SSVQE for
finding up to the k-th excited states". Followed exactly; the default weights
``k, k-1, ..., 1`` are own design.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from qcml.algorithms.ansatz import hardware_efficient
from qcml.algorithms.common import (
    as_backend,
    as_pauli_sum,
    best_of,
    settings,
    start_points,
)
from qcml.backends import Backend
from qcml.backends.base import Objective
from qcml.circuits import Circuit
from qcml.noise import NoiseModel


@dataclass
class SSVQEResult:
    """What :func:`ssvqe` found.

    Attributes:
        energies: Energy of each output state, lowest first when converged.
        params: The values shared by all states.
        circuits: One circuit per state: its start state, then the ansatz.
        converged: Whether the best run finished before the iteration limit.
    """

    energies: np.ndarray
    params: np.ndarray
    circuits: list[Circuit]
    converged: bool


def ssvqe(
    hamiltonian,
    ansatz: Circuit | None = None,
    k: int = 2,
    *,
    weights: Sequence[float] | None = None,
    backend: str | Backend = "qcml",
    method: str | None = None,
    n_starts: int = 3,
    seed: int = 0,
    max_iterations: int = 1000,
    tol: float | None = None,
    learning_rate: float = 0.05,
    noise: NoiseModel | None = None,
    shots: int | None = None,
) -> SSVQEResult:
    """The ``k`` lowest energy levels, all at once.

    The same circuit ``U`` acts on the basis states ``|0>, |1>, ..., |k-1>``,
    which stay orthogonal. It minimizes ``sum_j w_j <j|U^dagger H U|j>`` with
    decreasing weights, so that ``U|j>`` becomes the ``j``-th level.

    Args:
        hamiltonian: A :class:`~qcml.operators.PauliSum` or ``(word,
            coefficient)`` pairs.
        ansatz: Circuit with parameters (default:
            :func:`~qcml.algorithms.hardware_efficient`).
        k: Number of levels.
        weights: ``k`` positive, strictly decreasing numbers (default:
            ``k, k-1, ..., 1``).
        backend: Name or :class:`~qcml.backends.Backend`.
        method: Optimizer, see :func:`qcml.optim.minimize`.
        n_starts: Random start points.
        seed: Seed of the start points and shots.
        max_iterations: Iteration limit per start.
        tol: Stop when an iteration improves by less than this.
        learning_rate: For ``"gradient_descent"``.
        noise: Errors to add while simulating.
        shots: Estimate energies from this many runs.

    Raises:
        ValueError: If ``k``, the weights or the sizes do not fit.
    """
    hamiltonian = as_pauli_sum(hamiltonian)
    n = hamiltonian.n_qubits
    ansatz = hardware_efficient(n) if ansatz is None else ansatz
    if ansatz.n_qubits != n:
        raise ValueError(f"the ansatz has {ansatz.n_qubits} qubits, not {n}")
    if not 1 <= k <= 2**n:
        raise ValueError(f"k must be between 1 and {2**n}, got {k}")
    weights = np.arange(k, 0, -1.0) if weights is None else np.asarray(weights, float)
    if weights.shape != (k,) or np.any(weights <= 0) or np.any(np.diff(weights) >= 0):
        raise ValueError(f"weights must be {k} positive decreasing numbers")
    backend = as_backend(backend)
    method, tol = settings(method, tol, shots)

    def circuit_for(level: int) -> Circuit:
        flips = [("x", (q,)) for q in range(n) if (level >> (n - 1 - q)) & 1]
        return Circuit(n, [*flips, *ansatz.gates])

    circuits = [circuit_for(level) for level in range(k)]
    parts = [
        backend.expectation_objective(c, hamiltonian, noise, shots, seed)
        for c in circuits
    ]

    def value(x) -> float:
        return float(sum(w * p.value(x) for w, p in zip(weights, parts, strict=True)))

    def value_and_grad(x):
        results = [p.value_and_grad(x) for p in parts]
        return (
            float(sum(w * v for w, (v, _) in zip(weights, results, strict=True))),
            sum(w * g for w, (_, g) in zip(weights, results, strict=True)),
        )

    best = best_of(
        circuits[0],
        Objective(value, value_and_grad),
        start_points(ansatz.n_params, None, n_starts, seed),
        method,
        max_iterations=max_iterations,
        tol=tol,
        learning_rate=learning_rate,
    )
    bound = [c.bind(best.x) for c in circuits]
    energies = np.array(
        [
            float(backend.expectation(c, hamiltonian, None, noise, shots, seed + 1))
            for c in bound
        ]
    )
    return SSVQEResult(energies, best.x, bound, best.converged)
