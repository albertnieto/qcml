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

"""VQD: variational quantum deflation (Higgott, Wang and Brierley, 2019).

Source: Higgott, Wang and Brierley, arXiv:1805.08138v5, Eq. (2), followed exactly. Differs:
the overlaps on a backend with shots are measured with the circuit followed by the inverse
of the earlier one (the paper discusses this way and the SWAP test), and the default
``beta`` (twice the sum of the coefficients, plus 1) is own design.
"""

from __future__ import annotations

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
from qcml.backends.base import (
    Objective,
    WeightedForm,
    _one_set,
    shift_gradient,
)
from qcml.circuits import Circuit
from qcml.noise import NoiseModel


@dataclass
class VQDResult:
    """What :func:`vqd` found.

    Attributes:
        energies: One energy per level, in the order found (lowest first when
            every level converged).
        params: The values of the ansatz for each level.
        circuits: The ansatz with those values filled in.
        converged: Whether every level finished before the iteration limit.
    """

    energies: np.ndarray
    params: list[np.ndarray]
    circuits: list[Circuit]
    converged: bool


def vqd(
    hamiltonian,
    ansatz: Circuit | None = None,
    k: int = 2,
    *,
    beta: float | None = None,
    backend: str | Backend = "qcml",
    method: str | None = None,
    n_starts: int = 3,
    seed: int = 0,
    max_iterations: int = 500,
    tol: float | None = None,
    learning_rate: float = 0.1,
    noise: NoiseModel | None = None,
    shots: int | None = None,
) -> VQDResult:
    """The ``k`` lowest energy levels, one after the other.

    Level ``j`` minimizes ``<psi|H|psi> + beta * sum_{i<j} |<psi_i|psi>|^2``: the
    penalty pushes it away from the states already found. Without noise or shots
    the overlaps are computed from state vectors. Otherwise an overlap is the
    chance of reading all zeros after the circuit followed by the inverse of the
    earlier one, as on real hardware.

    Args:
        hamiltonian: A :class:`~qcml.operators.PauliSum` or ``(word,
            coefficient)`` pairs.
        ansatz: Circuit with parameters (default:
            :func:`~qcml.algorithms.hardware_efficient`).
        k: Number of levels.
        beta: Penalty; it must exceed the gap between the levels asked for. The
            default exceeds the distance between any two levels.
        backend: Name or :class:`~qcml.backends.Backend`.
        method: Optimizer, see :func:`qcml.optim.minimize`.
        n_starts: Random start points per level.
        seed: Seed of the start points.
        max_iterations: Iteration limit per start.
        tol: Stop when an iteration improves by less than this.
        learning_rate: For ``"gradient_descent"``.
        noise: Errors to add while simulating.
        shots: Estimate energies and overlaps from this many runs.

    Raises:
        ValueError: If ``k`` does not fit or the sizes differ.

    Example:
        >>> from qcml.algorithms import vqd
        >>> result = vqd([("Z", 1.0)], k=2)
        >>> result.energies.round(4).tolist()
        [-1.0, 1.0]
    """
    hamiltonian = as_pauli_sum(hamiltonian)
    n = hamiltonian.n_qubits
    ansatz = hardware_efficient(n) if ansatz is None else ansatz
    if ansatz.n_qubits != n:
        raise ValueError(f"the ansatz has {ansatz.n_qubits} qubits, not {n}")
    if not 1 <= k <= 2**n:
        raise ValueError(f"k must be between 1 and {2**n}, got {k}")
    if beta is None:
        beta = 2 * sum(abs(c) for word, c in hamiltonian if set(word) != {"I"}) + 1
    backend = as_backend(backend)
    exact = noise is None and shots is None and not ansatz.is_dynamic
    method, tol = settings(method, tol, shots)
    if tol == 1e-9:
        tol = 1e-10
    found: list[np.ndarray] = []
    undo: list[tuple] = []  # the inverse gates of the levels found so far
    energies, params, circuits, converged = [], [], [], True
    for level in range(k):
        if exact:
            objective = _exact(backend, ansatz, hamiltonian, beta, tuple(found))
        else:
            objective = _measured(
                backend, ansatz, hamiltonian, beta, tuple(undo), noise, shots, seed
            )
        best = best_of(
            ansatz,
            objective,
            start_points(ansatz.n_params, None, n_starts, seed + level),
            method,
            max_iterations=max_iterations,
            tol=tol,
            learning_rate=learning_rate,
        )
        circuit = ansatz.bind(best.x)
        if exact:
            found.append(np.asarray(backend.state(circuit)))
        elif level + 1 < k:
            undo.append(circuit.inverse().gates)
        energy = backend.expectation(circuit, hamiltonian, None, noise, shots, seed + 1)
        energies.append(float(energy))
        params.append(best.x)
        circuits.append(circuit)
        converged = converged and best.converged
    return VQDResult(np.array(energies), params, circuits, converged)


def _exact(backend, ansatz, hamiltonian, beta, found) -> Objective:
    """Energy plus penalties, from state vectors."""
    penalties = [(beta, other) for other in found]
    return backend.objective(ansatz, WeightedForm(list(hamiltonian), penalties))


def _measured(
    backend, ansatz, hamiltonian, beta, undo, noise, shots, seed
) -> Objective:
    """Energy plus penalties as they would be measured."""
    n = ansatz.n_qubits

    def overlap(bound: Circuit, inverse: tuple, number: int) -> float:
        both = Circuit(n, [*bound.gates, *inverse])
        chance = float(backend.probabilities(both, noise=noise)[0])
        if shots is None:
            return chance
        rng = np.random.default_rng([seed, number])
        return rng.binomial(shots, min(max(chance, 0.0), 1.0)) / shots

    def measure(bound: Circuit) -> float:
        total = float(backend.expectation(bound, hamiltonian, None, noise, shots, seed))
        for number, inverse in enumerate(undo):
            total += beta * overlap(bound, inverse, number)
        return total

    def value(params) -> float:
        return measure(ansatz.bind(_one_set(ansatz, params)))

    def value_and_grad(params):
        params = _one_set(ansatz, params)
        return value(params), shift_gradient(measure, ansatz, params)

    return Objective(value, value_and_grad)
