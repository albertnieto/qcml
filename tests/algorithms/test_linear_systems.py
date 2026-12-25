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

"""HHL and VQLS, against classical solutions and the papers' formulas."""

import numpy as np
import pytest

from qcml.algorithms.linear_systems import (
    hhl,
    ising_linear_system,
    layered_ansatz,
    vqls,
    vqls_hadamard_cost,
)
from qcml.backends import get_backend
from qcml.operators import PauliSum


def with_eigenvalues(values, seed):
    """A Hermitian matrix with these eigenvalues, and a random b."""
    rng = np.random.default_rng(seed)
    n = len(values)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    b = rng.normal(size=n) + 1j * rng.normal(size=n)
    return (q * values) @ q.conj().T, b


def test_hhl_is_exact_when_the_clock_holds_the_eigenvalues():
    # t0 = 2 pi: the clock value k is the eigenvalue k, negative ones included.
    a, b = with_eigenvalues([1, -2, 3, -4], seed=0)
    result = hhl(a, b, n_clock=4, time=2 * np.pi, clock_state="uniform")
    expected = np.linalg.solve(a, b)
    np.testing.assert_allclose(result.solution, expected, atol=1e-10)
    # The chance of reading 1 is C^2 |A^-1 b|^2 / |b|^2.
    chance = (np.linalg.norm(expected) / np.linalg.norm(b)) ** 2
    assert result.success_probability == pytest.approx(chance, abs=1e-10)


def test_hhl_amplitudes_are_the_sum_of_equation_3():
    # One eigenvalue between two clock values: the result is
    # sum_k |alpha_k|^2 C / lambda_k with alpha from the sine state.
    steps, value = 16, 2.3
    a = np.diag([value, value])
    result = hhl(a, [1, 0], n_clock=4, time=2 * np.pi)
    tau = np.arange(steps)
    sine = np.sqrt(2 / steps) * np.sin(np.pi * (tau + 0.5) / steps)
    signed = np.where(tau < steps / 2, tau, tau - steps)
    alpha = [
        np.sum(sine * np.exp(2j * np.pi * tau * (value - k) / steps)) / np.sqrt(steps)
        for k in tau
    ]
    expected = sum(
        abs(x) ** 2 / k for x, k in zip(alpha, signed, strict=True) if k != 0
    )
    assert result.solution[0] == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize(
    "clock_state", ["sine", pytest.param("uniform", marks=pytest.mark.slow)]
)
def test_hhl_gets_better_with_a_longer_clock(clock_state):
    a, b = with_eigenvalues([0.3, 0.55, 0.8, 1.0], seed=1)
    expected = np.linalg.solve(a, b)
    errors = [
        np.linalg.norm(hhl(a, b, t, clock_state=clock_state).solution - expected)
        for t in (4, 6, 8)
    ]
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 0.02 * np.linalg.norm(expected)


def test_hhl_of_a_matrix_that_is_not_hermitian():
    a = np.array([[1.0, 1.0], [0.0, 1.0]])
    result = hhl(a, [1, 2], n_clock=8)
    np.testing.assert_allclose(result.solution, [-1, 2], atol=0.05)


def test_layered_ansatz_of_figure_3():
    circuit = layered_ansatz(10, 4)
    assert circuit.n_params == 10 + 4 * (10 + 8)
    assert sum(g[0] == "cz" for g in circuit.gates) == 4 * (5 + 4)
    assert layered_ansatz(3, 1).n_params == 3 + 2 + 2
    assert layered_ansatz(1, 2).n_params == 1


def test_ising_system_of_equation_26():
    a, b = ising_linear_system(3, kappa=20)
    values = np.linalg.eigvalsh(a.matrix())
    assert values[-1] == pytest.approx(1)
    assert values[0] == pytest.approx(1 / 20)
    np.testing.assert_allclose(b, np.full(8, 8**-0.5))


@pytest.mark.parametrize("cost", ["local", "global"])
def test_vqls_solves_the_ising_problem(cost):
    a, b = ising_linear_system(3, kappa=10)
    result = vqls(a, b, cost=cost, n_layers=2, n_starts=2)
    expected = np.linalg.solve(a.matrix(), b)
    np.testing.assert_allclose(result.solution, expected, rtol=1e-2)
    assert result.cost < 1e-5
    # Eq. 9: the bound is above the true trace distance.
    state = result.solution / np.linalg.norm(result.solution)
    overlap = abs(np.vdot(expected, state)) / np.linalg.norm(expected)
    assert np.sqrt(max(0, 1 - overlap**2)) <= result.error_bound + 1e-7


def test_vqls_cost_is_equation_6():
    a, b = with_eigenvalues([0.25, 0.5, 0.75, 1.0], seed=2)
    ansatz = layered_ansatz(2, 1)
    params = np.random.default_rng(3).uniform(-3, 3, ansatz.n_params)
    result = vqls(a, b, ansatz, initial_params=params, max_iterations=0)
    x = get_backend("pennylane").state(ansatz, result.params)
    psi = a @ x
    # U = any unitary with U|0> = b; the cost does not depend on which.
    zero = np.diag([1, 0])
    local = (np.kron(zero, np.eye(2)) + np.kron(np.eye(2), zero)) / 2
    from qcml.algorithms.state_preparation import state_preparation_circuit
    from qcml.circuits import Circuit

    prepare = state_preparation_circuit(b)
    u = np.column_stack(
        [
            get_backend("pennylane").state(
                Circuit(
                    2,
                    [("x", (q,)) for q in (0, 1) if k >> (1 - q) & 1]
                    + list(prepare.gates),
                )
            )
            for k in range(4)
        ]
    )
    h = a.conj().T @ u @ (np.eye(4) - local) @ u.conj().T @ a
    expected = np.vdot(x, h @ x).real / np.vdot(psi, psi).real
    assert result.cost == pytest.approx(expected, abs=1e-10)


def test_hadamard_tests_give_the_same_cost():
    a, b = ising_linear_system(2, kappa=5)
    start = np.random.default_rng(0).uniform(-3, 3, layered_ansatz(2, 1).n_params)
    result = vqls(a, b, n_layers=1, initial_params=start, max_iterations=0)
    measured = vqls_hadamard_cost(a, b, result.circuit)
    assert measured == pytest.approx(result.cost, abs=1e-10)
    noisy = vqls_hadamard_cost(a, b, result.circuit, shots=20000)
    assert noisy == pytest.approx(result.cost, abs=0.05)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: hhl(np.ones((2, 2)), [1, 0]), "inverted"),
        (lambda: hhl(np.eye(3), [1, 0, 0]), "size"),
        (lambda: hhl(np.eye(2), [0, 0]), "not zero"),
        (lambda: hhl(np.eye(2), [1, 0], n_clock=1), "n_clock"),
        (lambda: hhl(np.eye(2), [1, 0], constant=100), "constant"),
        (lambda: hhl(np.eye(2), [1, 0], clock_state="x"), "clock_state"),
        (lambda: vqls(np.eye(2), [1, 0], cost="x"), "cost"),
        (lambda: vqls(np.eye(4), [1, 0, 0, 0], layered_ansatz(1)), "ansatz"),
        (lambda: vqls_hadamard_cost(np.eye(2), [1, 0], None), "PauliSum"),
        (lambda: ising_linear_system(2, kappa=1), "kappa"),
    ],
)
def test_refuses_wrong_input(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_matrix_can_be_a_pauli_sum():
    a = PauliSum([("I", 1.5), ("X", 0.5)])
    result = hhl(a, [1, 0], n_clock=3, time=2 * np.pi, clock_state="uniform")
    np.testing.assert_allclose(result.solution, [0.75, -0.25], atol=1e-10)
