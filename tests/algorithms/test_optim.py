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

"""Optimizers and circuit gradients."""

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from qcml.backends import get_backend
from qcml.circuits import Circuit, Parameter
from qcml.optim import check_rotosolve, minimize

# Every kind of value: plain, scaled, shared, and inside controlled gates.
CIRCUIT = Circuit(
    3,
    [
        ("ry", (0,), Parameter(0)),
        ("u", (1,), Parameter(1), Parameter(2), 0.3),
        ("h", (2,)),
        ("crz", (0, 2), Parameter(3, scale=1.5, offset=0.2)),
        ("cu", (1, 0), Parameter(4), Parameter(0), Parameter(5)),
        ("controlled", (2, 1), 1, "ry", Parameter(6)),
        ("pauli_rot", (0, 1, 2), Parameter(7, scale=-2.0), "XYZ"),
        ("rzz", (1, 2), Parameter(7)),
        ("gphase", (), Parameter(1)),
        ("cp", (0, 1), Parameter(2)),
    ],
)
OBSERVABLE = [("ZXI", 0.7), ("IYZ", -1.1), ("XIX", 0.4)]


def finite_difference(f, x, step=1e-6):
    return np.array(
        [(f(x + step * e) - f(x - step * e)) / (2 * step) for e in np.eye(len(x))]
    )


@pytest.mark.parametrize("backend", ["pennylane", "qiskit"])
def test_gradient_matches_small_steps(backend):
    b = get_backend(backend)
    x = np.random.default_rng(0).uniform(-3, 3, CIRCUIT.n_params)
    expected = finite_difference(
        lambda p: float(b.expectation(CIRCUIT, OBSERVABLE, p)), x
    )
    np.testing.assert_allclose(b.gradient(CIRCUIT, OBSERVABLE, x), expected, atol=1e-6)


def test_shift_rule_equals_jax():
    x = np.random.default_rng(1).uniform(-3, 3, CIRCUIT.n_params)
    np.testing.assert_allclose(
        get_backend("qiskit").gradient(CIRCUIT, OBSERVABLE, x),
        get_backend("pennylane").gradient(CIRCUIT, OBSERVABLE, x),
        atol=1e-10,
    )


def quadratic(x):
    return float(np.sum((x - np.array([1.0, -2.0])) ** 2))


def quadratic_grad(x):
    return 2 * (x - np.array([1.0, -2.0]))


@pytest.mark.parametrize(
    "method", ["gradient_descent", "L-BFGS-B", "BFGS", "COBYLA", "Nelder-Mead"]
)
def test_minimize_finds_the_minimum(method):
    result = minimize(
        quadratic, np.zeros(2), method=method, jac=quadratic_grad, tol=1e-10
    )
    np.testing.assert_allclose(result.x, [1, -2], atol=1e-3)
    assert result.converged
    assert result.value == pytest.approx(quadratic(result.x))
    assert result.n_evaluations > 0
    assert result.history[-1] == pytest.approx(result.value)


def test_rotosolve_solves_a_sum_of_sines_in_one_sweep():
    def f(x):
        return float(np.sin(x[0] + 0.4) + 2 * np.cos(x[1] - 1.0))

    result = minimize(f, np.zeros(2), method="rotosolve")
    assert result.value == pytest.approx(-3)
    assert result.converged


def test_not_finishing_warns():
    with pytest.warns(ConvergenceWarning):
        result = minimize(
            quadratic,
            np.zeros(2),
            method="gradient_descent",
            jac=quadratic_grad,
            max_iterations=1,
        )
    assert not result.converged


def test_minimize_mistakes():
    with pytest.raises(ValueError, match="gradient"):
        minimize(quadratic, np.zeros(2), method="gradient_descent")
    with pytest.raises(ValueError, match="unknown method"):
        minimize(quadratic, np.zeros(2), method="magic")


@pytest.mark.parametrize(
    "gates",
    [
        [("rx", (0,), Parameter(0)), ("ry", (0,), Parameter(0))],
        [("rx", (0,), Parameter(0, scale=2.0))],
        [("crz", (0, 1), Parameter(0))],
        [("controlled", (0, 1), 1, "rx", Parameter(0))],
    ],
)
def test_rotosolve_refuses_circuits_it_cannot_solve(gates):
    with pytest.raises(ValueError, match="rotosolve"):
        check_rotosolve(Circuit(2, gates))
