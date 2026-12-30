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

"""VQE: the variational quantum eigensolver (Peruzzo et al., 2014).

Source: Peruzzo et al., arXiv:1304.3061v1, "Algorithm 1" (the expectation value as the
sum over the Pauli terms) and "Algorithm 2" (a classical optimizer moves the parameters),
Fig. 1. Differs: the paper uses a photonic processor and the Nelder-Mead optimizer; here
the ansatz and the optimizer are chosen by the caller.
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
from qcml.algorithms.natural_gradient import metric_tensor
from qcml.backends import Backend
from qcml.circuits import Circuit
from qcml.noise import NoiseModel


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
    backend: str | Backend = "qcml",
    method: str | None = None,
    initial_params=None,
    n_starts: int = 3,
    seed: int = 0,
    max_iterations: int = 200,
    tol: float | None = None,
    learning_rate: float = 0.1,
    noise: NoiseModel | None = None,
    shots: int | None = None,
    metric_approximation: str | None = None,
    perturbation: float = 0.1,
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
        method: Optimizer, see :func:`qcml.optim.minimize` (default:
            ``"L-BFGS-B"``, or ``"COBYLA"`` with ``shots``).
        initial_params: Start here only, instead of ``n_starts`` random points.
        n_starts: Number of random start points.
        seed: Seed of the start points.
        max_iterations: Iteration limit per start.
        tol: Stop when an iteration improves by less than this (default:
            ``1e-9``, or ``1e-3`` with ``shots``).
        learning_rate: For ``"gradient_descent"``, ``"natural_gradient"`` and
            ``"spsa"``.
        noise: Errors to add while simulating.
        shots: Estimate the energy from this many runs per group of words; the
            reported energy is then measured again with new random numbers.
        metric_approximation: For ``"natural_gradient"``, see
            :func:`~qcml.algorithms.metric_tensor`. The metric is computed
            without noise or shots.
        perturbation: For ``"spsa"``.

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
    backend = as_backend(backend)
    method, tol = settings(method, tol, shots)
    extra: dict = {}
    if method == "natural_gradient":
        extra["metric"] = lambda x: metric_tensor(
            ansatz, x, approximation=metric_approximation, backend=backend
        )
    elif method == "spsa":
        extra = {"perturbation": perturbation, "seed": seed}
    best = best_of(
        ansatz,
        backend.expectation_objective(ansatz, hamiltonian, noise, shots, seed),
        start_points(ansatz.n_params, initial_params, n_starts, seed),
        method,
        max_iterations=max_iterations,
        tol=tol,
        learning_rate=learning_rate,
        **extra,
    )
    energy = best.value
    if shots:  # the lowest of many noisy values is too low: measure once more
        energy = float(
            backend.expectation(
                ansatz.bind(best.x), hamiltonian, None, noise, shots, seed + 1
            )
        )
    return VQEResult(
        energy=energy,
        params=best.x,
        circuit=ansatz.bind(best.x),
        history=best.history,
        n_evaluations=best.n_evaluations,
        converged=best.converged,
    )
