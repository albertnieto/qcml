"""QSVT against polynomials computed with NumPy."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.polynomial import chebyshev
from scipy.linalg import expm
from sklearn.exceptions import ConvergenceWarning

from qcml.algorithms import block_encode, qsp_phases, qsvt_circuit
from qcml.operators import PauliSum

X = np.linspace(-1, 1, 41)


def qsp(phases, x):
    """The textbook product (Martyn et al. 2021), written out independently."""

    def z(phi):
        return np.diag([np.exp(1j * phi), np.exp(-1j * phi)])

    w = np.array([[x, 1j * np.sqrt(1 - x * x)], [1j * np.sqrt(1 - x * x), x]])
    out = z(phases[0])
    for phi in phases[1:]:
        out = out @ w @ z(phi)
    return out[0, 0]


@pytest.mark.parametrize(
    "coefficients",
    [
        [0, 1.0],  # x
        [0, 0, 0.5],  # half of T_2
        [0.3, 0, -0.4, 0, 0.2],
        [0, 0.5, 0, -0.3, 0, 0.1, 0, 0.05],
    ],
)
def test_phases_give_the_polynomial(coefficients):
    phases = qsp_phases(coefficients)
    assert len(phases) == len(coefficients)
    got = [qsp(phases, x).real for x in X]
    np.testing.assert_allclose(got, chebyshev.chebval(X, coefficients), atol=1e-8)


def test_phases_of_a_long_polynomial():
    """Jacobi-Anger: cos(t x) as Chebyshev polynomials, degree 30."""
    coefficients = chebyshev.chebinterpolate(lambda x: 0.9 * np.cos(12 * x), 30)
    coefficients[1::2] = 0
    phases = qsp_phases(coefficients)
    got = [qsp(phases, x).real for x in X]
    np.testing.assert_allclose(got, 0.9 * np.cos(12 * X), atol=1e-7)


@pytest.mark.parametrize(
    ("coefficients", "message"),
    [
        ([0.1, 0.2], "parity"),
        ([0, 1.5], "between -1 and 1"),
        ([0.0], "degree"),
        ([], "degree"),
    ],
)
def test_phases_reject_polynomials_that_cannot_be_done(coefficients, message):
    with pytest.raises(ValueError, match=message):
        qsp_phases(coefficients)


def test_phases_warn_when_not_exact():
    with pytest.warns(ConvergenceWarning):
        qsp_phases([0, 0.5, 0, 0.4], max_iterations=1)


def transform(matrix, coefficients):
    """P applied to the singular values (odd P) or right vectors (even P)."""
    u, s, vh = np.linalg.svd(matrix)
    values = np.diag(chebyshev.chebval(s, coefficients))
    degree = len(coefficients) - 1
    return (u if degree % 2 else vh.conj().T) @ values @ vh


def random_matrix(dim, hermitian=False):
    rng = np.random.default_rng(3)
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    return (a + a.conj().T) / 2 if hermitian else a


@pytest.mark.parametrize(
    "coefficients", [[0, 0.5, 0, -0.3], [0.2, 0, 0.5], [0, 0, 0, 0, 0.8]]
)
@pytest.mark.parametrize("hermitian", [False, True])
def test_qsvt_transforms_singular_values(circuit_matrix, coefficients, hermitian):
    matrix = random_matrix(4, hermitian)
    encoding = block_encode(matrix)
    circuit = qsvt_circuit(encoding, qsp_phases(coefficients))
    corner = circuit_matrix(circuit)[:4, :4]
    np.testing.assert_allclose(
        corner, transform(matrix / encoding.alpha, coefficients), atol=1e-7
    )


def test_qsvt_without_real_part_gives_the_complex_polynomial(circuit_matrix):
    matrix = np.diag([0.3, -0.7])
    phases = [0.4, -0.2, 1.1, 0.5]
    encoding = block_encode(matrix, alpha=1.0)
    circuit = qsvt_circuit(encoding, phases, real_part=False)
    assert circuit.n_qubits == 2
    np.testing.assert_allclose(
        np.diag(circuit_matrix(circuit)[:2, :2]),
        [qsp(phases, 0.3), qsp(phases, -0.7)],
        atol=1e-10,
    )


def test_qsvt_simulates_time_evolution(circuit_matrix):
    """cos(H t) and sin(H t) from a PauliSum with several extra qubits."""
    hamiltonian = PauliSum([("ZZ", 0.5), ("XI", 0.3), ("IX", 0.2)])
    encoding = block_encode(hamiltonian)
    time = 1.3
    blocks = []
    for wave, parity in ((np.cos, 0), (np.sin, 1)):
        coefficients = chebyshev.chebinterpolate(
            lambda x, wave=wave: 0.9 * wave(time * encoding.alpha * x), 12 + parity
        )
        coefficients[1 - parity :: 2] = 0
        circuit = qsvt_circuit(encoding, qsp_phases(coefficients))
        blocks.append(circuit_matrix(circuit)[:4, :4])
    evolution = (blocks[0] - 1j * blocks[1]) / 0.9
    np.testing.assert_allclose(
        evolution, expm(-1j * time * hamiltonian.matrix()), atol=1e-7
    )


def test_qsvt_on_qiskit(circuit_matrix):
    pytest.importorskip("qiskit")
    encoding = block_encode(PauliSum([("Z", 0.5), ("X", 0.25)]))
    circuit = qsvt_circuit(encoding, [0.1, 0.2, 0.3])
    np.testing.assert_allclose(
        circuit_matrix(circuit, "qiskit"), circuit_matrix(circuit), atol=1e-9
    )


def test_qsvt_needs_two_phases():
    with pytest.raises(ValueError, match="phases"):
        qsvt_circuit(block_encode(np.eye(2)), [0.1])
