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

"""VQE: the variational quantum eigensolver (Peruzzo et al., 2014)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qcml.algorithms.ansatz import hardware_efficient
from qcml.algorithms.common import as_backend, as_pauli_sum, best_of, start_points
from qcml.backends import Backend
from qcml.backends.base import expectation_of_state
from qcml.circuits import Circuit


@dataclass
class VQEResult:
    """What :func:`vqe` found.

    Attributes:
        energy: The lowest ``<psi|H|psi>`` reached.
        params: The values of the ansatz there.
        circuit: The ansatz with those values filled in.
        history: Best energy after each call of the cost.
        n_evaluations: Calls of the cost in the run that was kept.
        converged: Whether that run finished before the iteration limit.
    """

    energy: float
    params: np.ndarray
    circuit: Circuit
    history: list[float]
    n_evaluations: int
    converged: bool


def vqe(
    hamiltonian,
    ansatz: Circuit | None = None,
    *,
    backend: str | Backend = "pennylane",
    method: str = "L-BFGS-B",
    initial_params=None,
    n_starts: int = 3,
    seed: int = 0,
    max_iterations: int = 200,
    tol: float = 1e-9,
    learning_rate: float = 0.1,
) -> VQEResult:
    """Lowest energy of ``hamiltonian`` over the states the ansatz can make.

    Minimizes ``E(theta) = <psi(theta)|H|psi(theta)>``. The result is never below
    the true lowest energy; it equals it only if the ansatz can make that state
    and the optimizer finds it.

    Args:
        hamiltonian: A :class:`~qcml.operators.PauliSum` or ``(word,
            coefficient)`` pairs.
        ansatz: Circuit with parameters (default:
            :func:`~qcml.algorithms.hardware_efficient`).
        backend: Name or :class:`~qcml.backends.Backend`.
        method: Optimizer, see :func:`qcml.optim.minimize`.
        initial_params: Start here only, instead of ``n_starts`` random points.
        n_starts: Number of random start points.
        seed: Seed of the start points.
        max_iterations: Iteration limit per start.
        tol: Stop when an iteration improves by less than this.
        learning_rate: For ``"gradient_descent"``.

    Raises:
        ValueError: If the ansatz and the Hamiltonian have different sizes.

    Example:
        >>> from qcml.algorithms import vqe
        >>> from qcml.problems import transverse_field_ising
        >>> result = vqe(transverse_field_ising(2))
        >>> round(result.energy, 4)
        -2.2361
    """
    hamiltonian = as_pauli_sum(hamiltonian)
    n = hamiltonian.n_qubits
    ansatz = hardware_efficient(n) if ansatz is None else ansatz
    if ansatz.n_qubits != n:
        raise ValueError(f"the ansatz has {ansatz.n_qubits} qubits, not {n}")
    best = best_of(
        as_backend(backend),
        ansatz,
        lambda state: expectation_of_state(state, hamiltonian, n),
        start_points(ansatz.n_params, initial_params, n_starts, seed),
        method,
        max_iterations=max_iterations,
        tol=tol,
        learning_rate=learning_rate,
    )
    return VQEResult(
        energy=best.value,
        params=best.x,
        circuit=ansatz.bind(best.x),
        history=best.history,
        n_evaluations=best.n_evaluations,
        converged=best.converged,
    )
