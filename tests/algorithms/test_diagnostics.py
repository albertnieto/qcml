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

"""Circuit checks, against arXiv:1905.10876 and arXiv:1803.11173."""

import numpy as np
import pytest

from qcml.algorithms.diagnostics import (
    entangling_capability,
    expressibility,
    gradient_variance,
    meyer_wallach,
    random_layered_circuit,
)
from qcml.backends import get_backend
from qcml.circuits import Circuit, Parameter


def one_qubit(*rotations):
    gates = [(name, (0,), Parameter(i)) for i, name in enumerate(rotations)]
    return Circuit(1, [("h", (0,)), *gates])


@pytest.mark.parametrize(
    ("circuit", "value", "margin"),
    [
        (Circuit(1, []), np.log(75), 1e-9),  # idle circuit: ln(75) = 4.3
        (one_qubit("rz"), 0.22, 0.03),
        (one_qubit("rz", "rx"), 0.02, 0.01),
    ],
)
def test_expressibility_of_figure_1(circuit, value, margin):
    assert expressibility(circuit) == pytest.approx(value, abs=margin)


def test_expressibility_of_circuit_9():
    # Sec. III A: the least expressible of the 19, "approximately 0.68" with one
    # layer. We get 0.69 to 0.71 (depends on the seed).
    gates = [("h", (q,)) for q in range(4)]
    gates += [("cz", (q + 1, q)) for q in (2, 1, 0)]
    gates += [("rx", (q,), Parameter(q)) for q in range(4)]
    assert expressibility(Circuit(4, gates)) == pytest.approx(0.68, abs=0.05)


def test_expressibility_stays_finite_when_haar_chances_are_tiny():
    circuit = Circuit(10, [("ry", (0,), Parameter(0))])
    assert np.isfinite(expressibility(circuit, n_pairs=200))


def meyer_wallach_of_the_definition(state):
    """Equations 18 to 20."""
    n = len(state).bit_length() - 1
    tensor = state.reshape((2,) * n)
    total = 0
    for j in range(n):
        u = np.take(tensor, 0, axis=j).ravel()
        v = np.take(tensor, 1, axis=j).ravel()
        total += 0.5 * np.sum(np.abs(np.outer(u, v) - np.outer(v, u)) ** 2)
    return 4 * total / n


def test_meyer_wallach_is_equations_18_to_20():
    rng = np.random.default_rng(0)
    states = rng.normal(size=(5, 8)) + 1j * rng.normal(size=(5, 8))
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    expected = [meyer_wallach_of_the_definition(s) for s in states]
    np.testing.assert_allclose(meyer_wallach(states), expected)


def test_meyer_wallach_of_known_states():
    bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
    product = np.array([0, 1, 0, 0])
    np.testing.assert_allclose(meyer_wallach(np.stack([bell, product])), [1, 0])


def test_entangling_capability():
    rotations = [("ry", (q,), Parameter(q)) for q in range(2)]
    assert entangling_capability(Circuit(2, rotations)) == pytest.approx(0, abs=1e-12)
    bell = Circuit(2, [("h", (0,)), ("cx", (0, 1))])
    assert entangling_capability(bell) == pytest.approx(1)


def test_random_layered_circuit_is_figure_2():
    circuit = random_layered_circuit(3, 4, seed=0)
    assert circuit.n_params == 12
    assert [g[0] for g in circuit.gates[:3]] == ["ry"] * 3
    assert all(g[2] == pytest.approx(np.pi / 4) for g in circuit.gates[:3])
    assert [g[1] for g in circuit.gates if g[0] == "cz"] == [(0, 1), (1, 2)] * 4


def test_gradient_variance_matches_one_gradient_at_a_time():
    circuit = random_layered_circuit(2, 3, seed=1)
    observable = [("ZZ", 1.0)]
    mean, variance = gradient_variance(circuit, observable, n_samples=20, seed=5)
    rng = np.random.default_rng(5)
    backend = get_backend("pennylane")
    slopes = [
        backend.gradient(circuit, observable, rng.uniform(0, 2 * np.pi, 6))[0]
        for _ in range(20)
    ]
    assert mean == pytest.approx(np.mean(slopes))
    assert variance == pytest.approx(np.var(slopes))


@pytest.mark.parametrize(
    "n",
    [
        2,
        pytest.param(4, marks=pytest.mark.slow),
        pytest.param(6, marks=pytest.mark.slow),
    ],
)
def test_variance_of_deep_random_circuits_is_the_2_design_value(n):
    # Eq. 7, first case: the first rotation comes right after the fixed state
    # RY(pi/4)|0>, and what follows is a 2-design. For V = X, Y or Z over 2 and
    # H = ZZ this gives exactly N / (3 (N^2 - 1)), N = 2^n. It falls by 4 for
    # every 2 qubits: the slope -0.694 of Fig. 3.
    def circuits(rng):
        return random_layered_circuit(n, 10 * n, seed=rng)

    observable = [("ZZ" + "I" * (n - 2), 1.0)]
    mean, variance = gradient_variance(circuits, observable, n_samples=400, seed=2)
    size = 2**n
    assert variance == pytest.approx(size / (3 * (size**2 - 1)), rel=0.25)
    assert abs(mean) < 4 * np.sqrt(variance / 400)


@pytest.mark.parametrize(
    ("gates", "message"),
    [
        ([("ry", (0,), 0.5)], "no parameter"),
        ([("ry", (0,), Parameter(0)), ("rz", (0,), Parameter(0))], "once"),
        ([("ry", (0,), Parameter(0, 2.0))], "once"),
        ([("crz", (0, 1), Parameter(0))], "once"),
    ],
)
def test_gradient_variance_refuses_what_the_shift_rule_cannot_do(gates, message):
    with pytest.raises(ValueError, match=message):
        gradient_variance(Circuit(2, gates), [("ZZ", 1.0)])


def test_refuses_wrong_numbers():
    with pytest.raises(ValueError, match="n_pairs"):
        expressibility(Circuit(1, []), n_pairs=0)
    with pytest.raises(ValueError, match="bins"):
        expressibility(Circuit(1, []), bins=1)
    with pytest.raises(ValueError, match="n_samples"):
        entangling_capability(Circuit(2, []), n_samples=0)
