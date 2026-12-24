"""Time evolution against the exact matrix exponential."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import expm

from qcml.algorithms import qdrift_circuit, trotter_circuit
from qcml.operators import PauliSum

# Terms that do not commute, plus an all-I term (a global phase).
HAMILTONIAN = PauliSum([("ZZ", 0.7), ("XI", -0.5), ("IY", 0.3), ("II", 0.4)])


def exact(hamiltonian, time):
    return expm(-1j * time * hamiltonian.matrix())


def error(circuit_matrix, circuit, hamiltonian=HAMILTONIAN, time=1.0):
    return np.linalg.norm(circuit_matrix(circuit) - exact(hamiltonian, time), 2)


def test_commuting_terms_are_exact(circuit_matrix):
    hamiltonian = PauliSum([("ZZI", 0.7), ("IZZ", -1.2), ("III", 0.3)])
    circuit = trotter_circuit(hamiltonian, 0.9)
    assert error(circuit_matrix, circuit, hamiltonian, 0.9) < 1e-10


@pytest.mark.parametrize("order", [1, 2, 4])
def test_trotter_error_shrinks_at_the_rate_of_its_order(circuit_matrix, order):
    errors = [
        error(circuit_matrix, trotter_circuit(HAMILTONIAN, 1.0, steps, order))
        for steps in (8, 16)
    ]
    assert np.log2(errors[0] / errors[1]) == pytest.approx(order, abs=0.15)


def test_trotter_converges(circuit_matrix):
    circuit = trotter_circuit(HAMILTONIAN, 1.0, steps=20, order=4)
    assert error(circuit_matrix, circuit) < 1e-6


def test_trotter_negative_time_undoes(circuit_matrix):
    forward = circuit_matrix(trotter_circuit(HAMILTONIAN, 0.8, 3, 2))
    backward = circuit_matrix(trotter_circuit(HAMILTONIAN, -0.8, 3, 2))
    np.testing.assert_allclose(backward @ forward, np.eye(4), atol=1e-10)


def test_trotter_accepts_pairs_and_runs_on_qiskit(circuit_matrix):
    pytest.importorskip("qiskit")
    circuit = trotter_circuit([("ZX", 0.5), ("II", 0.2)], 0.7)
    np.testing.assert_allclose(
        circuit_matrix(circuit, "qiskit"), circuit_matrix(circuit), atol=1e-10
    )


@pytest.mark.parametrize(("steps", "order"), [(0, 1), (1, 3), (1, 0), (1.5, 1)])
def test_trotter_rejects_bad_settings(steps, order):
    with pytest.raises(ValueError, match="must be"):
        trotter_circuit(HAMILTONIAN, 1.0, steps, order)


def channel(unitary):
    """The matrix that maps vec(rho) to vec(U rho U†)."""
    return np.kron(unitary, unitary.conj())


def test_qdrift_average_is_within_campbells_bound():
    """Campbell 2019: the error of the averaged channel is about 2 (lambda t)^2/N.

    The average over all random circuits is computed exactly: each step is drawn
    independently, so it is the N-th power of the average step.
    """
    time, n_samples = 0.6, 200
    terms = [(w, c) for w, c in HAMILTONIAN if set(w) != {"I"}]
    lam = sum(abs(c) for _, c in terms)
    step = sum(
        abs(c)
        / lam
        * channel(exact(PauliSum([(w, np.sign(c))]), lam * time / n_samples))
        for w, c in terms
    )
    average = np.linalg.matrix_power(step, n_samples)
    distance = np.linalg.norm(average - channel(exact(HAMILTONIAN, time)), 2)
    assert distance < 2 * (lam * time) ** 2 / n_samples


def test_qdrift_circuits_average_to_the_exact_evolution():
    """Seeded circuits from our code behave like the average computed above."""
    time = 0.6
    start = np.eye(4)[0]
    states = []
    from qcml.backends import get_backend

    backend = get_backend("pennylane")
    for seed in range(200):
        circuit = qdrift_circuit(HAMILTONIAN, time, n_samples=40, seed=seed)
        states.append(np.asarray(backend.state(circuit)))
    rho = sum(np.outer(s, s.conj()) for s in states) / len(states)
    target = exact(HAMILTONIAN, time) @ start
    assert np.linalg.norm(rho - np.outer(target, target.conj()), 2) < 0.03


def test_qdrift_draws_terms_by_the_size_of_their_coefficient():
    hamiltonian = PauliSum([("Z", 3.0), ("X", -1.0)])
    circuit = qdrift_circuit(hamiltonian, 1.0, n_samples=4000, seed=1)
    words = [gate[3] for gate in circuit.gates]
    assert words.count("Z") / 4000 == pytest.approx(0.75, abs=0.02)
    angles = {(gate[3], round(float(gate[2]), 12)) for gate in circuit.gates}
    assert angles == {("Z", round(8 / 4000, 12)), ("X", round(-8 / 4000, 12))}


def test_qdrift_is_repeatable_and_checks_input():
    one = qdrift_circuit(HAMILTONIAN, 1.0, 10, seed=3)
    assert one == qdrift_circuit(HAMILTONIAN, 1.0, 10, seed=3)
    with pytest.raises(ValueError, match="n_samples"):
        qdrift_circuit(HAMILTONIAN, 1.0, 0)
