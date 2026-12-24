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

"""VQD: variational quantum deflation (Higgott, Wang and Brierley, 2019)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qcml.algorithms.ansatz import hardware_efficient
from qcml.algorithms.common import as_backend, as_pauli_sum, best_of, start_points
from qcml.backends import Backend
from qcml.backends.base import _array_module, expectation_of_state
from qcml.circuits import Circuit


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
    backend: str | Backend = "pennylane",
    method: str = "L-BFGS-B",
    n_starts: int = 3,
    seed: int = 0,
    max_iterations: int = 500,
    tol: float = 1e-10,
    learning_rate: float = 0.1,
) -> VQDResult:
    """The ``k`` lowest energy levels, one after the other.

    Level ``j`` minimizes ``<psi|H|psi> + beta * sum_{i<j} |<psi_i|psi>|^2``: the
    penalty pushes it away from the states already found. The overlaps are
    computed from state vectors.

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
    found: list[np.ndarray] = []
    energies, params, circuits, converged = [], [], [], True
    for level in range(k):

        def penalised(state, earlier=tuple(found)):
            xp = _array_module(state)
            total = expectation_of_state(state, hamiltonian, n)
            for other in earlier:
                total = total + beta * xp.abs(xp.vdot(other, state)) ** 2
            return total

        best = best_of(
            backend,
            ansatz,
            penalised,
            start_points(ansatz.n_params, None, n_starts, seed + level),
            method,
            max_iterations=max_iterations,
            tol=tol,
            learning_rate=learning_rate,
        )
        circuit = ansatz.bind(best.x)
        state = np.asarray(backend.state(circuit))
        found.append(state)
        energies.append(float(expectation_of_state(state, hamiltonian, n)))
        params.append(best.x)
        circuits.append(circuit)
        converged = converged and best.converged
    return VQDResult(np.array(energies), params, circuits, converged)
