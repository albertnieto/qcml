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

"""Minimize a function of real numbers.

Versions read: arXiv:1909.02108v3 (Eq. 13) and arXiv:1909.09083v3 (iCANS1). SPSA
(Spall, 1998) and Rotosolve are named from the literature; those papers were not read.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize as scipy_minimize
from sklearn.exceptions import ConvergenceWarning

from qcml.backends import get_backend
from qcml.circuits import Circuit, Parameter
from qcml.measurement import basis_change, signs

__all__ = [
    "OptimizeResult",
    "ShotResult",
    "check_rotosolve",
    "circuit_fidelity",
    "icans",
    "minimize",
]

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


def _qnspsa(
    f: _Tracked,
    fidelity,
    x,
    max_iterations: int,
    rate: float,
    size: float,
    seed: int,
    regularization: float,
):
    """Gacon et al. (2021): SPSA, stepped along a random estimate of the metric.

    Per step, two calls of the function give a slope and four fidelities give
    one sample of the metric ``g`` (``F(x, x + d) = 1 - d.g.d + ...``). The
    samples are averaged over the steps, made positive with ``sqrt(g g)`` and
    shifted by ``regularization``.
    """
    rng = np.random.default_rng(seed)
    metric = np.eye(len(x))
    for k in range(max_iterations):
        first, second, direction = rng.choice([-1.0, 1.0], size=(3, len(x)))
        a, b = size * first, size * second
        change = (
            fidelity(x, x + a + b)
            - fidelity(x, x + a)
            - fidelity(x, x - a + b)
            + fidelity(x, x - a)
        )
        outer = np.outer(first, second)
        sample = -change / (4 * size**2) * (outer + outer.T) / 2
        metric = (k + 1) / (k + 2) * metric + sample / (k + 2)
        values, vectors = np.linalg.eigh(metric)
        positive = (vectors * (np.abs(values) + regularization)) @ vectors.T
        rise = f(x + size * direction) - f(x - size * direction)
        slope = rise / (2 * size) * direction
        x = x - rate * np.linalg.solve(positive, slope)
    f(x)


def circuit_fidelity(circuit: Circuit, backend="pennylane") -> Callable:
    r""":math:`F(x, y) = |\langle\psi(y)|\psi(x)\rangle|^2` for ``"qnspsa"``.

    Args:
        circuit: The circuit with parameters.
        backend: Name or backend; a hardware backend measures the overlap.

    Returns:
        ``fidelity(x, y) -> float``.
    """
    if isinstance(backend, str):
        backend = get_backend(backend)

    def fidelity(x, y) -> float:
        if getattr(backend, "counts_only", False):
            pair = ([circuit.bind(x)], [circuit.bind(y)])
            return float(backend.overlaps(*pair)[0, 0])
        a, b = np.asarray(backend.state(circuit, np.stack([x, y])))
        return float(np.abs(np.vdot(a, b)) ** 2)

    return fidelity


@dataclass
class ShotResult:
    """What :func:`icans` found.

    Attributes:
        x: The last point.
        shots_used: Shots spent in total.
        history: One ``(shots used so far, estimated value)`` per step. The
            estimate is noisy and is taken next to the point of that step.
        shots_per_parameter: The shots chosen for each parameter in the last
            step.
    """

    x: np.ndarray
    shots_used: int
    history: list[tuple[int, float]]
    shots_per_parameter: np.ndarray


def icans(
    circuit: Circuit,
    observable,
    x0,
    *,
    backend="pennylane",
    total_shots: int = 100_000,
    learning_rate: float | None = None,
    min_shots: int = 10,
    memory: float = 0.99,
    seed: int = 0,
) -> ShotResult:
    r"""Lower an expectation value, choosing the number of shots on the way.

    iCANS1 of Kuebler, Arrasmith, Cincio and Coles (Quantum 4, 263, 2020): each
    parameter gets as many shots as give the most expected progress per shot,
    estimated from the mean and spread of its slope. Each shot measures one
    Pauli word, drawn in proportion to the size of its weight (Arrasmith et
    al., 2020). Few shots are used far from the answer, more close to it.

    Args:
        circuit: Each parameter once, with scale 1 or -1, in a gate without
            controls (as for Rotosolve).
        observable: Pauli words with weights.
        x0: Start values.
        backend: Name or backend, also a hardware backend.
        total_shots: Stop before passing this many shots.
        learning_rate: Step size (default ``1 / L``, with ``L`` the sum of the
            sizes of the weights); must be below ``2 / L``.
        min_shots: Fewest shots for a slope, at least 2 (to see the spread).
        memory: How much of the earlier means and spreads is kept, below 1.
        seed: Seed of the draws and of the simulated measurements.

    Returns:
        A :class:`ShotResult`.

    Raises:
        ValueError: If the circuit or the settings do not fit.

    Example:
        >>> from qcml.circuits import Circuit, Parameter
        >>> from qcml.optim import icans
        >>> circuit = Circuit(1, [("ry", (0,), Parameter(0))])
        >>> result = icans(circuit, [("Z", 1.0)], [0.4], total_shots=5000)
        >>> bool(np.cos(result.x[0]) < -0.99), result.shots_used <= 5000
        (True, True)
    """
    check_rotosolve(circuit)
    if isinstance(backend, str):
        backend = get_backend(backend)
    terms = [(w, float(c)) for w, c in observable if set(w) - {"I"} and c != 0]
    x = np.array(x0, dtype=float)
    if not terms or x.shape != (circuit.n_params,) or not len(x):
        raise ValueError("needs parameters, x0 of their number and a Pauli word")
    weights = np.abs([c for _, c in terms])
    lipschitz = float(weights.sum())
    rate = 1 / lipschitz if learning_rate is None else learning_rate
    if not 0 < rate < 2 / lipschitz:
        raise ValueError(f"learning_rate must be in (0, {2 / lipschitz:.3g})")
    if min_shots < 2 or not 0 <= memory < 1:
        raise ValueError("min_shots must be at least 2 and memory in [0, 1)")
    constant = sum(float(c) for w, c in observable if not set(w) - {"I"})
    rng = np.random.default_rng(seed)

    def shots_of(point, count: int) -> np.ndarray:
        """``count`` single-shot estimates of the observable without constants."""
        out = []
        split = rng.multinomial(count, weights / lipschitz)
        for (word, coefficient), n in zip(terms, split, strict=True):
            if not n:
                continue
            rotated = Circuit(circuit.n_qubits, [*circuit.gates, *basis_change(word)])
            bits = np.asarray(
                backend.sample(
                    rotated, point, shots=int(n), seed=int(rng.integers(2**31))
                )
            )
            index = bits @ (1 << np.arange(circuit.n_qubits)[::-1])
            out.append(np.sign(coefficient) * lipschitz * signs(word)[index])
        return rng.permutation(np.concatenate(out))

    size = len(x)
    shots = np.full(size, min_shots)
    mean, spread = np.zeros(size), np.zeros(size)
    used, history, step = 0, [], 0
    factor = 2 * lipschitz * rate / (2 - lipschitz * rate)
    while used + 2 * shots.sum() <= total_shots:
        step += 1
        slope, variance, level = np.zeros(size), np.zeros(size), 0.0
        for i in range(size):
            move = np.zeros(size)
            move[i] = np.pi / 2
            up, down = shots_of(x + move, shots[i]), shots_of(x - move, shots[i])
            samples = (up - down) / 2
            slope[i], variance[i] = samples.mean(), samples.var(ddof=1)
            level += (up.mean() + down.mean()) / 2
        used += int(2 * shots.sum())
        history.append((used, constant + level / size))
        x = x - rate * slope
        mean = memory * mean + (1 - memory) * slope
        spread = memory * spread + (1 - memory) * variance
        chi, xi = mean / (1 - memory**step), spread / (1 - memory**step)
        square = np.maximum(chi**2, 1e-12)
        wanted = np.maximum(np.ceil(factor * xi / square), min_shots)
        gain = (
            (rate - lipschitz * rate**2 / 2) * square
            - lipschitz * rate**2 * xi / (2 * wanted)
        ) / (2 * wanted)
        shots = np.clip(wanted, min_shots, wanted[np.argmax(gain)]).astype(int)
    if not history:
        raise ValueError(f"total_shots={total_shots} is too few for one step")
    return ShotResult(x, used, history, shots)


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
    fidelity: Callable | None = None,
    regularization: float = 0.01,
) -> OptimizeResult:
    """Find a low point of ``fun``.

    Args:
        fun: ``fun(x) -> float``.
        x0: Start point.
        method: ``"gradient_descent"``, ``"natural_gradient"``, ``"spsa"``,
            ``"qnspsa"``,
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
        seed: Seed of the random directions of ``"spsa"`` and ``"qnspsa"``.
        fidelity: ``fidelity(x, y)`` for ``"qnspsa"``, see
            :func:`circuit_fidelity`.
        regularization: Added to the metric of ``"qnspsa"``; larger is safer
            and closer to plain SPSA.

    ``"natural_gradient"`` is Eq. 13 of Stokes et al. (arXiv:1909.02108), who
    minimize half the energy: their step size is twice ``learning_rate``.
    ``"spsa"`` is Spall's method (IEEE Trans. Aerosp. Electron. Syst. 34, 817,
    1998): two calls per step whatever the number of variables, which suits
    noisy functions. Step and probe shrink as that paper advises. It always
    runs ``max_iterations`` steps and then counts as converged.
    ``"qnspsa"`` (Gacon et al., Quantum 5, 567, 2021) is SPSA with a metric
    estimated from four fidelities per step, with fixed ``learning_rate`` and
    ``perturbation``.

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
    elif method == "qnspsa":
        if fidelity is None:
            raise ValueError("qnspsa needs fidelity(x, y): see circuit_fidelity")
        _qnspsa(
            f,
            fidelity,
            x,
            max_iterations,
            learning_rate,
            perturbation,
            seed,
            regularization,
        )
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
