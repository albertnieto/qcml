"""Phase estimation against its closed formula."""

from __future__ import annotations

import numpy as np
import pytest

from qcml.algorithms import (
    iterative_phase_estimation_circuit,
    phase_estimation,
    phase_estimation_circuit,
    qft,
)
from qcml.circuits import Circuit


def formula(phase, t):
    """Nielsen and Chuang, eq. 5.26: the chance of each t-bit answer."""
    size = 2**t
    k = np.arange(size)
    return np.array(
        [abs(np.exp(2j * np.pi * k * (phase - m / size)).sum() / size) ** 2 for m in k]
    )


def phase_gate(phase):
    return Circuit(1, [("p", (0,), 2 * np.pi * phase)])


ONE = Circuit(1, [("x", (0,))])


@pytest.mark.parametrize("n", [1, 2, 4])
def test_qft_is_the_fourier_matrix(circuit_matrix, n):
    size = 2**n
    k = np.arange(size)
    fourier = np.exp(2j * np.pi * np.outer(k, k) / size) / np.sqrt(size)
    np.testing.assert_allclose(circuit_matrix(qft(n)), fourier, atol=1e-10)


@pytest.mark.parametrize("iterative", [False, True])
def test_exact_phase_is_found_with_certainty(iterative):
    result = phase_estimation(phase_gate(5 / 8), 3, ONE, iterative=iterative)
    assert result.phase == 5 / 8
    np.testing.assert_allclose(result.probabilities, np.eye(8)[5], atol=1e-10)


@pytest.mark.parametrize("iterative", [False, True])
@pytest.mark.parametrize("phase", [0.3, 0.87])
def test_other_phases_follow_the_formula(phase, iterative):
    result = phase_estimation(phase_gate(phase), 4, ONE, iterative=iterative)
    np.testing.assert_allclose(result.probabilities, formula(phase, 4), atol=1e-10)
    assert abs(result.phase - phase) <= 1 / 2**5


def test_a_mix_of_eigenstates_gives_both_phases():
    unitary = Circuit(1, [("p", (0,), 2 * np.pi * 0.25)])
    plus = Circuit(1, [("h", (0,))])
    for iterative in (False, True):
        result = phase_estimation(unitary, 2, plus, iterative=iterative)
        np.testing.assert_allclose(result.probabilities, [0.5, 0.5, 0, 0], atol=1e-10)


@pytest.mark.parametrize("iterative", [False, True])
def test_a_matrix_with_a_global_phase(iterative):
    """A random 2-qubit unitary: the phases come from its eigenvalues."""
    rng = np.random.default_rng(0)
    unitary, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    values, vectors = np.linalg.eig(unitary)
    weights = abs(vectors.conj().T @ np.eye(4)[0]) ** 2
    expected = sum(
        w * formula(np.angle(v) / (2 * np.pi) % 1, 3)
        for v, w in zip(values, weights, strict=True)
    )
    result = phase_estimation(unitary, 3, iterative=iterative)
    np.testing.assert_allclose(result.probabilities, expected, atol=1e-8)


@pytest.mark.parametrize("iterative", [False, True])
def test_a_circuit_with_many_kinds_of_gate(circuit_matrix, iterative):
    """Controlled copies must be right for every gate, the global phase too."""
    unitary = Circuit(
        3,
        [
            ("h", (0,)),
            ("cx", (0, 1)),
            ("swap", (1, 2)),
            ("u", (2,), 0.3, 0.5, 0.7),
            ("cu", (0, 2), 0.2, 0.4, 0.6),
            ("pauli_rot", (0, 2), 0.9, "XY"),
            ("controlled", (1, 0), 1, "ry", 0.4),
            ("gphase", (), 1.1),
            ("unitary", (1,), np.diag([1, 1j])),
        ],
    )
    matrix = circuit_matrix(unitary)
    as_circuit = phase_estimation(unitary, 2, iterative=iterative)
    as_matrix = phase_estimation(matrix, 2, iterative=iterative)
    np.testing.assert_allclose(
        as_circuit.probabilities, as_matrix.probabilities, atol=1e-8
    )
    if not iterative:
        pytest.importorskip("qiskit")
        qiskit = phase_estimation(unitary, 2, backend="qiskit")
        np.testing.assert_allclose(
            qiskit.probabilities, as_matrix.probabilities, atol=1e-8
        )


def test_qiskit_agrees():
    pytest.importorskip("qiskit")
    unitary = Circuit(2, [("ry", (0,), 0.4), ("cx", (0, 1)), ("gphase", (), 0.7)])
    np.testing.assert_allclose(
        phase_estimation(unitary, 3, backend="qiskit").probabilities,
        phase_estimation(unitary, 3).probabilities,
        atol=1e-10,
    )


def test_shots_are_repeatable_frequencies():
    first = phase_estimation(phase_gate(0.3), 3, ONE, shots=100, seed=5)
    again = phase_estimation(phase_gate(0.3), 3, ONE, shots=100, seed=5)
    np.testing.assert_array_equal(first.probabilities, again.probabilities)
    assert first.probabilities.sum() == pytest.approx(1)
    np.testing.assert_allclose(first.probabilities * 100 % 1, 0, atol=1e-9)


def test_circuit_sizes():
    assert phase_estimation_circuit(phase_gate(0.1), 3).n_qubits == 4
    assert iterative_phase_estimation_circuit(phase_gate(0.1), 3).n_qubits == 2


def test_bad_input():
    with pytest.raises(ValueError, match="at least 1"):
        phase_estimation(phase_gate(0.1), 0)
    with pytest.raises(ValueError, match="not unitary"):
        phase_estimation(np.ones((2, 2)), 2)  # not unitary
    with pytest.raises(ValueError, match="state_preparation"):
        phase_estimation(phase_gate(0.1), 2, Circuit(2))  # wrong size
    with pytest.raises(ValueError, match="measurement"):
        phase_estimation(Circuit(1, [("measure", (0,), 0)]), 2)


@pytest.mark.parametrize("iterative", [False, True])
def test_a_batch_of_unitaries_is_refused(iterative):
    batch = np.stack([np.eye(2), np.diag([1, 1j])])
    in_circuit = Circuit(1, [("rz", (0,), np.array([0.1, 0.2]))])
    for unitary in (batch, in_circuit):
        with pytest.raises(ValueError, match="one circuit"):
            phase_estimation(unitary, 2, iterative=iterative)


@pytest.mark.parametrize("iterative", [False, True])
@pytest.mark.parametrize("extra", [("barrier", (0,)), ("delay", (0,), 1e-7)])
def test_waits_and_barriers_change_nothing(extra, iterative):
    """They have no controlled form: they stay in the circuit as they are."""
    with_extra = Circuit(1, [("t", (0,)), extra])
    result = phase_estimation(with_extra, 3, ONE, iterative=iterative)
    assert result.phase == 0.125
    assert extra[0] in {gate[0] for gate in result.circuit.gates}
