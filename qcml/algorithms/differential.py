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
r"""Solve differential equations with quantum circuits and quantum kernels.

An ordinary differential equation describes a function :math:`f(x)` through its
slope: here any equation of the form ``residual(x, f, df) = 0`` with a start
value :math:`f(x_0) = f_0`. For example :math:`f' = -2f` is
``lambda x, f, df: df + 2 * f``.

Both solvers choose a function and adjust it until the residual is close to 0 at
a set of points:

* :class:`KernelODESolver`: :math:`f(x) = b + \sum_i \alpha_i\, k(x, x_i)` with a
  quantum kernel :math:`k` (Paine, Elfving and Kyriienko, 2023). Only the numbers
  :math:`\alpha, b` are fitted.
* :class:`CircuitODESolver`: :math:`f(x)` is the output of a trained circuit
  (Kyriienko, Paine and Elfving, 2021); also equations with :math:`f''`.

The points are mapped to ``[-0.9, 0.9]`` before they enter the encoding, and the
slopes are converted back.

Example:
    >>> import numpy as np
    >>> from qcml.algorithms.differential import KernelODESolver
    >>> solver = KernelODESolver().solve(
    ...     lambda x, f, df: df + 2 * f, x0=0.0, f0=1.0, points=np.linspace(0, 1, 15)
    ... )
    >>> bool(abs(solver.predict([0.5])[0] - np.exp(-1.0)) < 1e-3)
    True

Versions read: arXiv:2011.10395v2 (Kyriienko et al., the trained circuit) and
arXiv:2203.08884v1 (Paine et al., the quantum kernel). Differs: any residual is solved
by least squares, the start value included, and the circuit solver is fitted with
L-BFGS.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence

import numpy as np
from scipy.optimize import least_squares, minimize
from sklearn.exceptions import ConvergenceWarning

from qcml.encoding import ChebyshevEncoding, Encoding

__all__ = ["CircuitODESolver", "KernelODESolver"]

_EDGE = 0.9


class _Solver:
    def _set_interval(self, x0: float, points) -> np.ndarray:
        points = np.asarray(points, dtype=float)
        if points.ndim != 1 or len(points) < 2 or not np.isfinite(points).all():
            raise ValueError("points must be a list of at least two numbers")
        low, high = min(points.min(), x0), max(points.max(), x0)
        if low == high:
            raise ValueError("the points must span an interval")
        self.interval_ = (low, high)
        return points

    def _scale(self) -> float:
        low, high = self.interval_
        return 2 * _EDGE / (high - low)

    def _z(self, x):
        return (x - self.interval_[0]) * self._scale() - _EDGE

    def _inside(self, x) -> np.ndarray:
        if not hasattr(self, "interval_"):
            raise ValueError("call solve first")
        x = np.atleast_1d(np.asarray(x, dtype=float))
        low, high = self.interval_
        margin = (high - low) * 0.05
        if x.ndim != 1 or x.min() < low - margin or x.max() > high + margin:
            raise ValueError(f"the solution was found on [{low}, {high}] only")
        return x


class KernelODESolver(_Solver):
    """First-order equations with a quantum kernel.

    Args:
        encoding: The data encoding that defines the kernel (default: a
            Chebyshev encoding on 4 qubits).
        regularization: Keeps the weights small; larger gives a smoother, less
            exact solution.
        backend: A simulator backend (the derivatives need states).

    Attributes:
        residual_: Largest remaining ``|residual|`` over the points.
    """

    def __init__(
        self,
        encoding: Encoding | None = None,
        regularization: float = 1e-10,
        backend=None,
    ):
        self.encoding = encoding
        self.regularization = regularization
        self.backend = backend

    def solve(
        self, equation: Callable, x0: float, f0: float, points
    ) -> KernelODESolver:
        """Find ``f`` with ``equation(x, f, df) = 0`` and ``f(x0) = f0``.

        Args:
            equation: ``residual(x, f, df)`` on arrays, one value per point.
            x0: Where the start value holds.
            f0: The start value.
            points: Where the equation should hold.
        """
        points = self._set_interval(x0, points)
        self.encoding_ = self.encoding or ChebyshevEncoding(n_qubits=4)
        centres = self._z(points)[:, None]
        start = np.array([[self._z(x0)]])
        K = self.encoding_.gram_matrix(centres, centres, backend=self.backend)
        K0 = self.encoding_.gram_matrix(start, centres, backend=self.backend)[0]
        D = self.encoding_.kernel_derivative(centres, centres, backend=self.backend)
        D = D[:, :, 0] * self._scale()
        weight = np.sqrt(self.regularization)

        def residuals(v):
            alpha, b = v[:-1], v[-1]
            res = np.asarray(equation(points, K @ alpha + b, D @ alpha), dtype=float)
            if res.shape != points.shape:
                raise ValueError("equation must return one value per point")
            # the start value counts as much as all the points together
            begin = np.sqrt(len(points)) * (K0 @ alpha + b - f0)
            return np.concatenate([res, [begin], weight * alpha])

        fit = least_squares(residuals, np.zeros(len(points) + 1), x_scale="jac")
        if not fit.success:
            warnings.warn(
                f"the solver did not converge: {fit.message}",
                ConvergenceWarning,
                stacklevel=2,
            )
        self.centres_, self.weights_, self.offset_ = centres, fit.x[:-1], fit.x[-1]
        self.residual_ = float(np.abs(residuals(fit.x)[: len(points)]).max())
        return self

    def predict(self, x) -> np.ndarray:
        """The solution at ``x``."""
        z = self._z(self._inside(x))[:, None]
        K = self.encoding_.gram_matrix(z, self.centres_, backend=self.backend)
        return K @ self.weights_ + self.offset_

    def derivative(self, x) -> np.ndarray:
        """The slope of the solution at ``x``."""
        z = self._z(self._inside(x))[:, None]
        D = self.encoding_.kernel_derivative(z, self.centres_, backend=self.backend)
        return D[:, :, 0] @ self.weights_ * self._scale()


class CircuitODESolver(_Solver):
    r"""First- and second-order equations with a trained circuit.

    The solution is :math:`a \sum_q \langle Z_q\rangle(x) + b`: the encoding
    writes ``x``, trainable layers follow, and ``a``, ``b`` and the angles are
    fitted with L-BFGS. The circuit is simulated with PennyLane, which also
    gives the derivatives.

    Args:
        encoding: The data encoding (default: Chebyshev on 4 qubits).
        n_layers: Trainable layers after the encoding.
        max_steps: Most optimiser steps.
        seed: Seed of the start angles.

    Attributes:
        residual_: Largest remaining ``|residual|`` over the points.
    """

    def __init__(
        self,
        encoding: Encoding | None = None,
        n_layers: int = 3,
        max_steps: int = 1000,
        seed: int = 0,
    ):
        self.encoding = encoding
        self.n_layers = n_layers
        self.max_steps = max_steps
        self.seed = seed

    def solve(
        self,
        equation: Callable,
        x0: float,
        f0: float | Sequence[float],
        points,
    ) -> CircuitODESolver:
        """Find ``f`` with ``equation(x, f, df) = 0`` and its start values.

        Args:
            equation: ``residual(x, f, df)``, or ``residual(x, f, df, d2f)`` for
                a second-order equation, written with ``jax.numpy``.
            x0: Where the start values hold.
            f0: ``f(x0)``, or ``[f(x0), f'(x0)]`` for a second-order equation.
            points: Where the equation should hold.
        """
        import jax
        import jax.numpy as jnp
        import pennylane as qml

        jax.config.update("jax_enable_x64", True)
        points = self._set_interval(x0, points)
        initial = np.atleast_1d(np.asarray(f0, dtype=float))
        order = len(initial)
        if order not in (1, 2):
            raise ValueError("f0 must be one value, or a value and a slope")
        if self.n_layers < 1 or self.max_steps < 1:
            raise ValueError("n_layers and max_steps must be at least 1")
        encoding = self.encoding or ChebyshevEncoding(n_qubits=4)
        n = encoding.n_qubits(1)

        @qml.qnode(qml.device("default.qubit", wires=n), interface="jax")
        def circuit(weights, z):
            encoding.apply(jnp.stack([z]), range(n))
            qml.StronglyEntanglingLayers(weights, wires=range(n))
            return qml.expval(qml.sum(*[qml.PauliZ(q) for q in range(n)]))

        def value(params, x):
            return params["a"] * circuit(params["w"], self._z(x)) + params["b"]

        slope = jax.grad(value, argnums=1)
        functions = [value, slope, jax.grad(slope, argnums=1)][: order + 1]
        at_points = [jax.vmap(g, in_axes=(None, 0)) for g in functions]

        def residuals(params):
            values = [g(params, jnp.asarray(points)) for g in at_points]
            return equation(jnp.asarray(points), *values)

        def loss(params):
            start = sum(
                (g(params, float(x0)) - initial[k]) ** 2
                for k, g in enumerate(functions[:order])
            )
            return jnp.mean(residuals(params) ** 2) + start

        rng = np.random.default_rng(self.seed)
        shape = (self.n_layers, n, 3)
        size = int(np.prod(shape))

        def unpack(v):
            return {"w": v[:size].reshape(shape), "a": v[size], "b": v[size + 1]}

        value_and_grad = jax.jit(jax.value_and_grad(lambda v: loss(unpack(v))))

        def objective(v):
            out, gradient = value_and_grad(jnp.asarray(v))
            return float(out), np.asarray(gradient, dtype=float)

        start = np.concatenate([rng.uniform(0, 2 * np.pi, size), [1.0, initial[0]]])
        fit = minimize(
            objective,
            start,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_steps, "ftol": 1e-14, "gtol": 1e-10},
        )
        if fit.status == 1:  # ran out of steps
            warnings.warn(
                f"the solver did not converge in {self.max_steps} steps",
                ConvergenceWarning,
                stacklevel=2,
            )
        params = unpack(jnp.asarray(fit.x))
        self.params_, self.loss_ = params, float(fit.fun)
        self.residual_ = float(np.abs(residuals(params)).max())
        self._value_ = jax.jit(jax.vmap(value, in_axes=(None, 0)))
        self._slope_ = jax.jit(jax.vmap(slope, in_axes=(None, 0)))
        return self

    def predict(self, x) -> np.ndarray:
        """The solution at ``x``."""
        x = self._inside(x)
        return np.asarray(self._value_(self.params_, x))

    def derivative(self, x) -> np.ndarray:
        """The slope of the solution at ``x``."""
        x = self._inside(x)
        return np.asarray(self._slope_(self.params_, x))
