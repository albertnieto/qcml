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

"""Minimize a function of real numbers."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize as scipy_minimize
from sklearn.exceptions import ConvergenceWarning

from qcml.circuits import Circuit, Parameter

__all__ = ["OptimizeResult", "check_rotosolve", "minimize"]

_SCIPY_WITHOUT_GRADIENT = ("Nelder-Mead", "Powell", "COBYLA", "COBYQA")
_SCIPY_WITH_GRADIENT = (
    "CG",
    "BFGS",
    "Newton-CG",
    "L-BFGS-B",
    "TNC",
    "SLSQP",
    "trust-constr",
)


@dataclass
class OptimizeResult:
    """What :func:`minimize` found.

    Attributes:
        x: The best point that was tried.
        value: The function there.
        history: The best value so far after each call of the function.
        n_evaluations: How often the function was called.
        converged: Whether the method finished before its iteration limit.
    """

    x: np.ndarray
    value: float
    history: list[float] = field(default_factory=list)
    n_evaluations: int = 0
    converged: bool = False


class _Tracked:
    """Calls ``fun`` and remembers the best point."""

    def __init__(self, fun: Callable) -> None:
        self.fun = fun
        self.x, self.value, self.history = None, np.inf, []

    def __call__(self, x) -> float:
        x = np.array(x, dtype=float)
        value = float(self.fun(x))
        if value < self.value or self.x is None:
            self.x, self.value = x, value
        self.history.append(self.value)
        return value

    def result(self, converged: bool) -> OptimizeResult:
        return OptimizeResult(
            self.x, self.value, self.history, len(self.history), bool(converged)
        )


def check_rotosolve(circuit: Circuit) -> None:
    """Raise if Rotosolve would give wrong answers for ``circuit``.

    Rotosolve needs the result to be a single sine wave in each parameter: the
    parameter is used once, with scale 1 or -1, in a gate without controls.

    Raises:
        ValueError: If that is not so.
    """
    seen = set()
    for gate in circuit.gates:
        for value in gate[2:]:
            if not isinstance(value, Parameter) or value.scale == 0:
                continue
            if (
                value.index in seen
                or abs(value.scale) != 1
                or gate[0] in ("crz", "cu", "controlled")
            ):
                raise ValueError(
                    "rotosolve needs each parameter once, with scale 1 or -1, in a "
                    f"gate without controls; parameter {value.index} is not"
                )
            seen.add(value.index)


def _rotosolve(f: _Tracked, x: np.ndarray, max_iterations: int, tol: float) -> bool:
    previous = f(x)
    for _ in range(max_iterations):
        for d in range(len(x)):
            step = np.zeros(len(x))
            step[d] = np.pi / 2
            here, plus, minus = f(x), f(x + step), f(x - step)
            # f = a sin(x_d + b) + c, so the lowest point follows from three values
            x[d] -= np.pi / 2 + np.arctan2(2 * here - plus - minus, plus - minus)
            x[d] = (x[d] + np.pi) % (2 * np.pi) - np.pi
        value = f(x)
        if previous - value < tol:
            return True
        previous = value
    return False


def _gradient_descent(
    f: _Tracked, jac, x, max_iterations: int, tol: float, rate: float
) -> bool:
    value = f(x)
    for _ in range(max_iterations):
        gradient = np.asarray(jac(x), dtype=float)
        if np.max(np.abs(gradient), initial=0.0) < 1e-6:
            return True
        candidate = x - rate * gradient
        new = f(candidate)
        if new > value:  # the step was too long
            rate /= 2
            continue
        flat = value - new < tol and np.max(np.abs(gradient)) < 1e-3
        x, value = candidate, new
        if flat:
            return True
    return False


def _natural_gradient(
    f: _Tracked, jac, metric, x, max_iterations: int, tol: float, rate: float
) -> bool:
    """Eq. 13 of Stokes et al.: ``x <- x - rate g^+ grad``, with a fixed rate."""
    value = f(x)
    for _ in range(max_iterations):
        gradient = np.asarray(jac(x), dtype=float)
        if np.max(np.abs(gradient), initial=0.0) < 1e-6:
            return True
        # Solve g step = grad (Eq. 12) without forming the inverse.
        g = np.asarray(metric(x), dtype=float)
        x = x - rate * np.linalg.lstsq(g, gradient, rcond=1e-6)[0]
        new = f(x)
        if 0 <= value - new < tol and np.max(np.abs(gradient)) < 1e-3:
            return True
        value = new
    return False


def _spsa(f: _Tracked, x, max_iterations: int, rate: float, size: float, seed: int):
    """Spall's method: a slope from two calls in one random direction.

    The gains of Spall (1998): ``a_k = a / (A + k + 1)**0.602`` and
    ``c_k = c / (k + 1)**0.101``, with ``A`` a tenth of the steps, ``c = size``
    and ``a`` such that the first gain ``a_0`` is ``rate``.
    """
    rng = np.random.default_rng(seed)
    stability = 0.1 * max_iterations
    for k in range(max_iterations):
        gain = rate * ((stability + 1) / (stability + k + 1)) ** 0.602
        reach = size / (k + 1) ** 0.101
        direction = rng.choice([-1.0, 1.0], size=len(x))
        rise = f(x + reach * direction) - f(x - reach * direction)
        x = x - gain * rise / (2 * reach) * direction
    f(x)


def minimize(
    fun: Callable,
    x0,
    *,
    method: str = "L-BFGS-B",
    jac: Callable | None = None,
    max_iterations: int = 200,
    tol: float = 1e-9,
    learning_rate: float = 0.1,
    warn: bool = True,
    metric: Callable | None = None,
    perturbation: float = 0.1,
    seed: int = 0,
) -> OptimizeResult:
    """Find a low point of ``fun``.

    Args:
        fun: ``fun(x) -> float``.
        x0: Start point.
        method: ``"gradient_descent"``, ``"natural_gradient"``, ``"spsa"``,
            ``"rotosolve"`` (only for functions that are a sine wave in each
            variable) or a SciPy method such as
            ``"L-BFGS-B"``, ``"BFGS"``, ``"COBYLA"`` or ``"Nelder-Mead"``.
        jac: ``jac(x)`` returns the gradient. Needed by gradient descent; SciPy
            estimates it if missing.
        max_iterations: Iteration limit.
        tol: Stop when an iteration improves by less than this.
        learning_rate: First step size of gradient descent, which is halved
            after a step that goes up; the fixed step size of
            ``"natural_gradient"``; the first step size of ``"spsa"``.
        warn: Raise a ``ConvergenceWarning`` if the limit was reached.
        metric: ``metric(x)`` returns the matrix of ``"natural_gradient"``, see
            :func:`~qcml.algorithms.metric_tensor`.
        perturbation: How far ``"spsa"`` first moves to measure a slope. With
            noisy functions, about the size of the noise.
        seed: Seed of the random directions of ``"spsa"``.

    ``"natural_gradient"`` is Eq. 13 of Stokes et al. (arXiv:1909.02108), who
    minimize half the energy: their step size is twice ``learning_rate``.
    ``"spsa"`` is Spall's method (IEEE Trans. Aerosp. Electron. Syst. 34, 817,
    1998): two calls per step whatever the number of variables, which suits
    noisy functions. Step and probe shrink as that paper advises. It always
    runs ``max_iterations`` steps and then counts as converged.

    Returns:
        An :class:`OptimizeResult`.

    Raises:
        ValueError: For an unknown method or a missing gradient.

    Example:
        >>> from qcml.optim import minimize
        >>> result = minimize(lambda x: float((x[0] - 3) ** 2), [0.0])
        >>> round(float(result.x[0]), 4)
        3.0
    """
    x = np.array(x0, dtype=float)
    f = _Tracked(fun)
    if not len(x):
        f(x)
        return f.result(True)
    if method == "rotosolve":
        converged = _rotosolve(f, x, max_iterations, tol)
    elif method == "spsa":
        _spsa(f, x, max_iterations, learning_rate, perturbation, seed)
        converged = True
    elif method == "natural_gradient":
        if jac is None or metric is None:
            raise ValueError("natural_gradient needs a gradient and a metric")
        converged = _natural_gradient(
            f, jac, metric, x, max_iterations, tol, learning_rate
        )
    elif method == "gradient_descent":
        if jac is None:
            raise ValueError("gradient_descent needs a gradient: give jac")
        converged = _gradient_descent(f, jac, x, max_iterations, tol, learning_rate)
    elif method in _SCIPY_WITH_GRADIENT + _SCIPY_WITHOUT_GRADIENT:
        found = scipy_minimize(
            f,
            x,
            method=method,
            jac=jac if method in _SCIPY_WITH_GRADIENT else None,
            tol=tol,
            options={"maxiter": max_iterations},
        )
        converged = found.success
        if not converged and jac is not None:
            # A line search can give up although the point is already flat.
            converged = np.max(np.abs(jac(f.x))) < 1e-6
    else:
        raise ValueError(f"unknown method {method!r}")
    if warn and not converged:
        warnings.warn(
            f"{method} did not converge in {max_iterations} iterations",
            ConvergenceWarning,
            stacklevel=2,
        )
    return f.result(converged)
