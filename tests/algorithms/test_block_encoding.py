"""Block encoding and qubitization, checked entry by entry."""

from __future__ import annotations

import numpy as np
import pytest

from qcml.algorithms import block_encode, phase_estimation, qubitization_walk
from qcml.algorithms.block_encoding import preparation_matrix
from qcml.operators import PauliSum

HAMILTONIAN = PauliSum([("ZZ", 0.7), ("XI", -0.5), ("IY", 0.3), ("II", -0.2)])


def random_matrix(dim, seed=0, hermitian=False):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    return (a + a.conj().T) / 2 if hermitian else a


def block(circuit_matrix, encoding, backend="pennylane"):
    """The top-left corner of the circuit's matrix: all extra qubits are 0."""
    size = 2**encoding.n_system
    return circuit_matrix(encoding.circuit, backend)[:size, :size]


@pytest.mark.parametrize(
    "hamiltonian",
    [
        HAMILTONIAN,
        PauliSum([("Z", -2.0)]),
        PauliSum([("XX", 1.0), ("ZI", 1.0), ("IZ", 1.0)]),
    ],
)
def test_pauli_sum(circuit_matrix, hamiltonian):
    encoding = block_encode(hamiltonian)
    assert encoding.alpha == pytest.approx(sum(abs(c) for _, c in hamiltonian))
    np.testing.assert_allclose(
        block(circuit_matrix, encoding) * encoding.alpha,
        hamiltonian.matrix(),
        atol=1e-10,
    )
    assert encoding.self_inverse
    full = circuit_matrix(encoding.circuit)
    np.testing.assert_allclose(full @ full, np.eye(len(full)), atol=1e-10)


@pytest.mark.parametrize("hermitian", [False, True])
def test_matrix(circuit_matrix, hermitian):
    matrix = random_matrix(4, hermitian=hermitian)
    encoding = block_encode(matrix)
    assert encoding.alpha == pytest.approx(np.linalg.norm(matrix, 2))
    assert (encoding.n_ancillas, encoding.n_system) == (1, 2)
    assert encoding.self_inverse is hermitian
    np.testing.assert_allclose(
        block(circuit_matrix, encoding) * encoding.alpha, matrix, atol=1e-8
    )


def test_given_alpha_and_qiskit(circuit_matrix):
    pytest.importorskip("qiskit")
    for operator in (HAMILTONIAN, random_matrix(2)):
        encoding = block_encode(operator, alpha=10.0)
        assert encoding.alpha == 10.0
        expected = operator.matrix() if isinstance(operator, PauliSum) else operator
        np.testing.assert_allclose(
            block(circuit_matrix, encoding, "qiskit") * 10.0, expected, atol=1e-8
        )


def test_bad_input():
    with pytest.raises(ValueError, match="alpha"):
        block_encode(np.eye(2), alpha=0.5)
    with pytest.raises(ValueError, match="alpha"):
        block_encode(HAMILTONIAN, alpha=1.0)
    with pytest.raises(ValueError, match="square"):
        block_encode(np.eye(3))
    with pytest.raises(ValueError, match="square"):
        block_encode(np.ones((2, 4)))
    with pytest.raises(ValueError, match="zero"):
        block_encode(np.zeros((2, 2)))


@pytest.mark.parametrize("operator", [HAMILTONIAN, random_matrix(4, 1, True)])
def test_walk_powers_are_chebyshev_polynomials(circuit_matrix, operator):
    """Low and Chuang 2019: the corner of W^k is T_k(A / alpha)."""
    encoding = block_encode(operator)
    walk = circuit_matrix(qubitization_walk(encoding))
    size = 2**encoding.n_system
    target = operator.matrix() if isinstance(operator, PauliSum) else operator
    values, vectors = np.linalg.eigh(target / encoding.alpha)
    for k in (1, 2, 5):
        cosines = np.cos(k * np.arccos(np.clip(values, -1, 1)))
        chebyshev = (vectors * cosines) @ vectors.conj().T
        np.testing.assert_allclose(
            np.linalg.matrix_power(walk, k)[:size, :size], chebyshev, atol=1e-8
        )


def test_walk_has_the_energies_in_its_phases():
    """Phase estimation on the walk reads E = alpha cos(2 pi phi)."""
    hamiltonian = PauliSum([("Z", 0.6), ("X", 0.8)])  # energies -1 and 1
    encoding = block_encode(hamiltonian)
    result = phase_estimation(qubitization_walk(encoding), 7)
    energy = encoding.alpha * np.cos(2 * np.pi * result.phase)
    assert min(abs(energy - 1), abs(energy + 1)) < 0.05


def test_walk_needs_an_encoding_that_is_its_own_inverse():
    with pytest.raises(ValueError, match="inverse"):
        qubitization_walk(block_encode(random_matrix(2)))


@pytest.mark.parametrize("angle", [1e-8, 3e-8, 1e-4, 1.0])
def test_preparation_matrix_is_exact_near_the_first_state(angle):
    amplitudes = np.array([np.cos(angle), np.sin(angle)])
    matrix = preparation_matrix(amplitudes)
    np.testing.assert_allclose(matrix[:, 0], amplitudes, rtol=0, atol=1e-14)
    np.testing.assert_allclose(matrix @ matrix, np.eye(2), atol=1e-14)
