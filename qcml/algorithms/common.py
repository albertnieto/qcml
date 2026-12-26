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

"""What VQE, QAOA and VQD share: several start points, keep the lowest."""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from qcml.backends import Backend, get_backend
from qcml.backends.base import Objective
from qcml.circuits import Circuit
from qcml.operators import PauliSum
from qcml.optim import OptimizeResult, check_rotosolve, minimize


def as_backend(backend: str | Backend) -> Backend:
    return get_backend(backend) if isinstance(backend, str) else backend


def as_pauli_sum(operator) -> PauliSum:
    return operator if isinstance(operator, PauliSum) else PauliSum(operator)


def start_points(
    n_params: int,
    initial_params,
    n_starts: int,
    seed: int,
    scale: float = np.pi,
) -> list[np.ndarray]:
    """``initial_params`` alone if given, else ``n_starts`` random points."""
    if initial_params is not None:
        point = np.asarray(initial_params, dtype=float)
        if point.shape != (n_params,):
            raise ValueError(
                f"initial_params must have {n_params} values, got shape {point.shape}"
            )
        return [point]
    if n_starts < 1:
        raise ValueError(f"n_starts must be at least 1, got {n_starts}")
    rng = np.random.default_rng(seed)
    return [rng.uniform(-scale, scale, n_params) for _ in range(n_starts)]


def settings(method: str | None, tol: float | None, shots: int | None):
    """Defaults: estimated costs are jumpy, so they need no gradient."""
    if method is None:
        method = "COBYLA" if shots else "L-BFGS-B"
    if tol is None:
        tol = 1e-3 if shots else 1e-9
    return method, tol


def best_of(
    circuit: Circuit,
    objective: Objective,
    starts: Sequence[np.ndarray],
    method: str,
    **options,
) -> OptimizeResult:
    """Minimize the objective of ``circuit`` from every start; keep the best."""
    if method == "rotosolve":
        check_rotosolve(circuit)
    last: dict = {}

    def both(x):
        key = x.tobytes()
        if key not in last:
            last.clear()
            last[key] = objective.value_and_grad(x)
        return last[key]

    needs_gradient = method not in (
        "rotosolve",
        "spsa",
        "Nelder-Mead",
        "Powell",
        "COBYLA",
        "COBYQA",
    )
    runs = [
        minimize(
            (lambda x: both(x)[0]) if needs_gradient else objective.value,
            start,
            method=method,
            jac=(lambda x: both(x)[1]) if needs_gradient else None,
            warn=False,
            **options,
        )
        for start in starts
    ]
    lowest = min(run.value for run in runs)
    # Among runs that reached the same value, take one that finished.
    best = min(
        (run for run in runs if run.value <= lowest + 1e-8),
        key=lambda run: (not run.converged, run.value),
    )
    if not best.converged:
        warnings.warn(
            f"{method} did not converge; increase max_iterations or n_starts",
            ConvergenceWarning,
            stacklevel=3,
        )
    return best
