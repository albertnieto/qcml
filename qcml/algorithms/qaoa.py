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

"""QAOA: the quantum approximate optimization algorithm (Farhi et al., 2014).

Source: Farhi, Goldstone and Gutmann, arXiv:1411.4028v1, Eqs. (2), (4), (5) and (6), followed
exactly. Differs: the paper maximizes the number of satisfied clauses; here a diagonal
cost is minimized and its constant part is left out, which only changes the phase.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qcml.algorithms.common import (
    as_backend,
    as_pauli_sum,
    best_of,
    settings,
    start_points,
)
from qcml.backends import Backend
from qcml.circuits import Circuit, Parameter
from qcml.noise import NoiseModel
from qcml.operators import PauliSum


@dataclass
class QAOAResult:
    """What :func:`qaoa` found.

    Attributes:
        energy: Average cost of the final state.
        params: ``layers`` gammas followed by ``layers`` betas.
        best_bits: The cheapest of the sampled answers, one bit per qubit.
        best_cost: Its cost.
        probabilities: Chance of each answer, index ``0`` to ``2**n - 1``.
        circuit: The QAOA circuit with the values filled in.
        history: Best average cost after each call.
        converged: Whether the optimizer finished before the iteration limit.
    """

    energy: float
    params: np.ndarray
    best_bits: np.ndarray
    best_cost: float
    probabilities: np.ndarray
    circuit: Circuit
    history: list[float]
    converged: bool


def qaoa_circuit(cost, layers: int = 1) -> Circuit:
    """The QAOA circuit for a diagonal cost ``C``.

    Start from all answers equally likely, then ``layers`` times apply
    ``exp(-i gamma_l C)`` and ``exp(-i beta_l sum_q X_q)``. Parameters are
    ``gamma_0 .. gamma_{p-1}, beta_0 .. beta_{p-1}``. The constant part of ``C``
    only changes the overall phase and is left out.

    Args:
        cost: A :class:`~qcml.operators.PauliSum` with only ``I`` and ``Z``.
        layers: The number of layers ``p``.

    Raises:
        ValueError: If the cost uses ``X`` or ``Y`` or ``layers`` is below 1.
    """
    cost = as_pauli_sum(cost)
    if layers < 1:
        raise ValueError(f"layers must be at least 1, got {layers}")
    if any(set(word) - set("IZ") for word, _ in cost):
        raise ValueError("a QAOA cost may use only I and Z")
    n = cost.n_qubits
    gates: list[tuple] = [("h", (q,)) for q in range(n)]
    for layer in range(layers):
        for word, coefficient in cost:
            qubits = tuple(q for q, letter in enumerate(word) if letter == "Z")
            if qubits:
                gamma = Parameter(layer, scale=2 * coefficient)
                gates.append(("pauli_rot", qubits, gamma, "Z" * len(qubits)))
        beta = Parameter(layers + layer, scale=2.0)
        gates += [("rx", (q,), beta) for q in range(n)]
    return Circuit(n, gates)


def qaoa(
    cost: PauliSum,
    layers: int = 2,
    *,
    backend: str | Backend = "qcml",
    method: str | None = None,
    initial_params=None,
    n_starts: int = 3,
    seed: int = 0,
    shots: int = 1000,
    max_iterations: int = 200,
    tol: float | None = None,
    learning_rate: float = 0.01,
    noise: NoiseModel | None = None,
    cost_shots: int | None = None,
) -> QAOAResult:
    """Search for a cheap answer to a problem with a diagonal cost.

    Args:
        cost: A :class:`~qcml.operators.PauliSum` with only ``I`` and ``Z``, for
            example from :func:`qcml.problems.maxcut`.
        layers: QAOA layers; more layers can reach better answers.
        backend: Name or :class:`~qcml.backends.Backend`.
        method: Optimizer, see :func:`qcml.optim.minimize` (not rotosolve: the
            parameters are used more than once).
        initial_params: Start here only.
        n_starts: Start points: first a slow-to-fast ramp, the rest random.
        seed: Seed of the random starts and of the sampling.
        shots: How many answers to sample at the end.
        max_iterations: Iteration limit per start.
        tol: Stop when an iteration improves by less than this.
        learning_rate: For ``"gradient_descent"``.
        noise: Errors to add while simulating.
        cost_shots: Estimate the average cost from this many runs while
            optimizing (default: exact).

    Example:
        >>> from qcml.algorithms import qaoa
        >>> from qcml.problems import maxcut
        >>> result = qaoa(maxcut([(0, 1), (1, 2), (2, 3), (3, 0)]))
        >>> result.best_cost
        -4.0
    """
    cost = as_pauli_sum(cost)
    circuit = qaoa_circuit(cost, layers)
    values = cost.diagonal()
    starts = start_points(2 * layers, initial_params, n_starts, seed, scale=1.0)
    if initial_params is None:
        steps = (np.arange(layers) + 0.5) / layers
        starts[0] = np.concatenate([0.5 * steps, -0.5 * (1 - steps)])
    backend = as_backend(backend)
    method, tol = settings(method, tol, cost_shots)
    best = best_of(
        circuit,
        backend.expectation_objective(circuit, cost, noise, cost_shots, seed),
        starts,
        method,
        max_iterations=max_iterations,
        tol=tol,
        learning_rate=learning_rate,
    )
    energy = best.value
    if cost_shots:
        bound = circuit.bind(best.x)
        energy = float(
            backend.expectation(bound, cost, None, noise, cost_shots, seed + 1)
        )
    bound = circuit.bind(best.x)
    bits = backend.sample(bound, shots=shots, seed=seed, noise=noise)
    indices = bits @ (1 << np.arange(cost.n_qubits - 1, -1, -1))
    cheapest = int(np.argmin(values[indices]))
    return QAOAResult(
        energy=energy,
        params=best.x,
        best_bits=bits[cheapest],
        best_cost=float(values[indices[cheapest]]),
        probabilities=np.asarray(backend.probabilities(bound, noise=noise)),
        circuit=bound,
        history=best.history,
        converged=best.converged,
    )
