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

"""Quantum natural gradient and SPSA."""

import numpy as np
import pennylane as qml
import pytest

from qcml.algorithms import metric_tensor, vqe
from qcml.backends import get_backend
from qcml.circuits import Circuit, Parameter
from qcml.optim import minimize
from qcml.problems import transverse_field_ising


def layered():
    """Two layers of two parameters, with a CNOT between."""
    gates = [
        ("ry", (0,), Parameter(0)),
        ("rx", (1,), Parameter(1)),
        ("cx", (0, 1)),
        ("rz", (0,), Parameter(2)),
        ("ry", (1,), Parameter(3)),
    ]
    return Circuit(2, gates)


THETA = np.array([0.3, -1.1, 0.7, 2.0])


def test_metric_of_two_rotations_on_one_qubit():
    circuit = Circuit(1, [("ry", (0,), Parameter(0)), ("rz", (0,), Parameter(1))])
    g = metric_tensor(circuit, [0.8, 0.2])
    np.testing.assert_allclose(g, np.diag([0.25, np.sin(0.8) ** 2 / 4]), atol=1e-8)


def test_metric_agrees_with_pennylane():
    @qml.qnode(qml.device("default.qubit", wires=3))
    def node(t):
        qml.RY(t[0], 0)
        qml.RX(t[1], 1)
        qml.CNOT([0, 1])
        qml.RZ(t[2], 0)
        qml.RY(t[3], 1)
        return qml.expval(qml.PauliZ(0))

    expected = qml.metric_tensor(node, approx=None, aux_wire=2)(
        qml.numpy.array(THETA, requires_grad=True)
    )
    np.testing.assert_allclose(metric_tensor(layered(), THETA), expected, atol=1e-8)


def test_metric_gives_the_distance_between_states():
    # Eqs. 37-43: 1 - |<psi(t)|psi(t + d)>|^2 = d g d to second order.
    backend = get_backend("pennylane")
    step = 1e-3 * np.array([1.0, -0.5, 0.3, 0.8])
    near = backend.state(layered(), THETA + step)
    distance = 1 - abs(np.vdot(backend.state(layered(), THETA), near)) ** 2
    assert distance == pytest.approx(
        step @ metric_tensor(layered(), THETA) @ step, 1e-2
    )


def test_metric_approximations():
    full = metric_tensor(layered(), THETA)
    blocks = metric_tensor(layered(), THETA, approximation="block")
    expected = np.zeros_like(full)
    expected[:2, :2], expected[2:, 2:] = full[:2, :2], full[2:, 2:]
    np.testing.assert_allclose(blocks, expected, atol=1e-10)
    diagonal = metric_tensor(layered(), THETA, approximation="diag")
    np.testing.assert_allclose(diagonal, np.diag(np.diag(full)), atol=1e-10)


def test_natural_gradient_step_is_equation_13():
    matrix = np.array([[2.0, 0.5], [0.5, 1.0]])
    result = minimize(
        lambda x: float(x @ matrix @ x / 2),
        [1.0, -2.0],
        method="natural_gradient",
        jac=lambda x: matrix @ x,
        metric=lambda x: matrix,
        learning_rate=1.0,
    )
    np.testing.assert_allclose(result.history[1], 0, atol=1e-12)
    assert result.converged


def test_natural_gradient_needs_gradient_and_metric():
    with pytest.raises(ValueError, match="metric"):
        minimize(lambda x: 0.0, [0.0], method="natural_gradient", jac=lambda x: x)


@pytest.mark.parametrize("approximation", [None, "block", "diag"])
def test_vqe_with_natural_gradient(approximation):
    h = transverse_field_ising(2)
    result = vqe(
        h,
        method="natural_gradient",
        metric_approximation=approximation,
        n_starts=2,
        max_iterations=1000,
    )
    assert result.energy == pytest.approx(h.ground_energy(), abs=1e-4)


def test_spsa_step_is_equation_2():
    # On a line the two evaluations give the exact slope: x moves by rate * slope.
    seen = []

    def line(x):
        seen.append(float(x[0]))
        return 3 * float(x[0])

    minimize(line, [1.0], method="spsa", max_iterations=1, perturbation=0.5)
    assert sorted(seen[:2]) == [0.5, 1.5]
    assert seen[-1] == pytest.approx(1.0 - 0.1 * 3)


def test_spsa_steps_shrink_as_in_spall():
    # a_k = a / (A + k + 1)**0.602, c_k = c / (k + 1)**0.101, A = 10% of the steps.
    seen = []

    def line(x):
        seen.append(float(x[0]))
        return 3 * float(x[0])

    minimize(line, [1.0], method="spsa", max_iterations=2, perturbation=0.5)
    first = 0.1 * 3  # learning_rate is the size of the first step, a / (A + 1)**0.602
    second = first * (1.2 / 2.2) ** 0.602
    assert abs(seen[2] - seen[3]) / 2 == pytest.approx(0.5 / 2**0.101)
    assert (seen[2] + seen[3]) / 2 == pytest.approx(1 - first)
    assert seen[-1] == pytest.approx(1 - first - second)


def test_spsa_uses_two_calls_per_step_and_a_seed():
    def bowl(x):
        return float(np.sum((x - 1) ** 2))

    # A step must be below 1 / (number of variables) here, or it overshoots.
    options = {"method": "spsa", "max_iterations": 300, "learning_rate": 0.02}
    runs = [minimize(bowl, np.zeros(10), seed=s, **options) for s in (4, 4, 5)]
    assert runs[0].n_evaluations == 2 * 300 + 1
    assert runs[0].value < 0.01  # from 10 at the start
    np.testing.assert_array_equal(runs[0].x, runs[1].x)
    assert not np.array_equal(runs[0].x, runs[2].x)


def test_vqe_with_spsa():
    h = transverse_field_ising(2)
    result = vqe(h, method="spsa", max_iterations=400, n_starts=2)
    assert result.energy == pytest.approx(h.ground_energy(), abs=0.01)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: metric_tensor(layered(), [0.0]), "parameter"),
        (lambda: metric_tensor(layered(), THETA, approximation="x"), "approximation"),
    ],
)
def test_refuses_wrong_input(call, message):
    with pytest.raises(ValueError, match=message):
        call()
