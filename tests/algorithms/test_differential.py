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
"""Differential equation solvers, checked against exact solutions."""

from __future__ import annotations

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from qcml.algorithms.differential import CircuitODESolver, KernelODESolver
from qcml.encoding import AngleEncoding

POINTS = np.linspace(0, 1, 15)
FINE = np.linspace(0, 1, 51)

# equation, f(0), exact f, exact f'
PROBLEMS = {
    "decay": (
        lambda x, f, df: df + 2 * f,
        1.0,
        lambda x: np.exp(-2 * x),
        lambda x: -2 * np.exp(-2 * x),
    ),
    "forced": (
        lambda x, f, df: df - jnp.cos(3 * x),
        0.0,
        lambda x: np.sin(3 * x) / 3,
        lambda x: np.cos(3 * x),
    ),
    "logistic": (  # not linear in f
        lambda x, f, df: df - 4 * f * (1 - f),
        0.1,
        lambda x: 1 / (1 + 9 * np.exp(-4 * x)),
        lambda x: 36 * np.exp(-4 * x) / (1 + 9 * np.exp(-4 * x)) ** 2,
    ),
}


@pytest.mark.parametrize("name", PROBLEMS)
def test_kernel_solver(name):
    equation, f0, exact, slope = PROBLEMS[name]
    solver = KernelODESolver().solve(equation, 0.0, f0, POINTS)
    np.testing.assert_allclose(solver.predict(FINE), exact(FINE), atol=0.01)
    np.testing.assert_allclose(solver.derivative(FINE), slope(FINE), atol=0.05)
    assert solver.residual_ < 0.01


@pytest.mark.slow
@pytest.mark.parametrize("name", PROBLEMS)
def test_circuit_solver(name):
    equation, f0, exact, slope = PROBLEMS[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver = CircuitODESolver().solve(equation, 0.0, f0, POINTS)
    np.testing.assert_allclose(solver.predict(FINE), exact(FINE), atol=0.01)
    np.testing.assert_allclose(solver.derivative(FINE), slope(FINE), atol=0.05)


@pytest.mark.slow
def test_second_order_equation():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver = CircuitODESolver().solve(
            lambda x, f, df, d2f: d2f + 4 * f, 0.0, [1.0, 0.0], np.linspace(0, 2, 20)
        )
    x = np.linspace(0, 2, 51)
    np.testing.assert_allclose(solver.predict(x), np.cos(2 * x), atol=0.03)


def test_a_start_value_in_the_middle_of_another_interval():
    solver = KernelODESolver().solve(
        lambda x, f, df: df - f, x0=2.0, f0=1.0, points=np.linspace(1.5, 2.5, 12)
    )
    x = np.linspace(1.5, 2.5, 21)
    np.testing.assert_allclose(solver.predict(x), np.exp(x - 2), atol=0.01)


def test_not_converging_warns():
    from sklearn.exceptions import ConvergenceWarning

    with pytest.warns(ConvergenceWarning):
        CircuitODESolver(AngleEncoding(), n_layers=1, max_steps=2).solve(
            lambda x, f, df: df + f, 0.0, 1.0, POINTS
        )


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda s: s.predict([0.0]), "solve first"),
        (lambda s: s.solve(PROBLEMS["decay"][0], 0.0, 1.0, [0.0]), "two numbers"),
        (lambda s: s.solve(lambda x, f, df: 0.0, 0.0, 1.0, POINTS), "per point"),
        (
            lambda s: s.solve(PROBLEMS["decay"][0], 0.0, 1.0, POINTS).predict([3.0]),
            "only",
        ),
    ],
)
def test_what_the_solvers_refuse(call, message):
    with pytest.raises(ValueError, match=message):
        call(KernelODESolver())
