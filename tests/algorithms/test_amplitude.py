"""Amplitude amplification and estimation against their closed formulas."""

from __future__ import annotations

import numpy as np
import pytest

from qcml.algorithms import (
    amplitude_amplification,
    amplitude_estimation,
    grover,
    phase_oracle,
)
from qcml.circuits import Circuit

# A start state with unequal chances.
PREPARE = Circuit(2, [("ry", (0,), 0.7), ("ry", (1,), 1.9), ("cx", (0, 1))])


def chance(marked):
    from qcml.backends import get_backend

    probabilities = np.asarray(get_backend("pennylane").probabilities(PREPARE))
    return sum(probabilities[int(bits, 2)] for bits in marked)


def test_phase_oracle_flips_the_sign_of_marked_states(circuit_matrix):
    matrix = circuit_matrix(phase_oracle(3, ["010", "111"]))
    signs = np.ones(8)
    signs[[2, 7]] = -1
    np.testing.assert_allclose(matrix, np.diag(signs), atol=1e-10)


@pytest.mark.parametrize("iterations", [0, 1, 2, 3])
def test_grover_follows_sin_squared(iterations):
    theta = np.arcsin(np.sqrt(2 / 16))
    result = grover(4, ["0110", "1011"], iterations=iterations)
    expected = np.sin((2 * iterations + 1) * theta) ** 2
    assert result.probability == pytest.approx(expected, abs=1e-10)
    assert result.probabilities[0b0110] == pytest.approx(expected / 2, abs=1e-10)


def test_grover_picks_the_number_of_iterations():
    result = grover(5, ["10101"])
    assert result.iterations == 4  # floor(pi / (4 arcsin(1/sqrt(32))))
    assert result.best_bits == "10101"
    assert result.probability > 0.99


def test_grover_on_one_qubit_and_all_marked():
    assert grover(1, ["1"], iterations=0).probability == pytest.approx(0.5)
    assert grover(1, ["0", "1"]).iterations == 0


@pytest.mark.parametrize("iterations", [0, 1, 2])
def test_amplification_of_any_preparation(iterations):
    """Brassard et al. 2000: the chance becomes sin^2((2m + 1) theta)."""
    theta = np.arcsin(np.sqrt(chance(["11"])))
    result = amplitude_amplification(PREPARE, ["11"], iterations=iterations)
    assert result.probability == pytest.approx(
        np.sin((2 * iterations + 1) * theta) ** 2, abs=1e-10
    )


def test_amplification_with_shots_is_repeatable():
    first = grover(3, ["101"], shots=200, seed=2)
    again = grover(3, ["101"], shots=200, seed=2)
    np.testing.assert_array_equal(first.probabilities, again.probabilities)
    assert first.best_bits == "101"


def test_amplification_rejects_bad_input():
    with pytest.raises(ValueError, match="bit strings"):
        grover(2, [])
    with pytest.raises(ValueError, match="bit strings"):
        grover(2, ["1"])
    with pytest.raises(ValueError, match="bit strings"):
        grover(2, ["12"])
    with pytest.raises(ValueError, match="iterations"):
        grover(2, ["01"], iterations=-1)
    with pytest.raises(ValueError, match="no chance"):
        amplitude_amplification(Circuit(1), ["1"])


@pytest.mark.parametrize("n_phase_qubits", [3, 5])
def test_estimation_follows_its_formula_and_error_bound(n_phase_qubits):
    """Brassard et al. 2000, Theorems 11 and 12."""
    marked = ["11", "01"]
    a = chance(marked)
    theta = np.arcsin(np.sqrt(a))
    size = 2**n_phase_qubits
    k = np.arange(size)

    def peak(phase):
        return np.array(
            [
                abs(np.exp(2j * np.pi * k * (phase - y / size)).sum() / size) ** 2
                for y in k
            ]
        )

    expected = (peak(theta / np.pi) + peak(1 - theta / np.pi)) / 2
    result = amplitude_estimation(PREPARE, marked, n_phase_qubits)
    np.testing.assert_allclose(result.probabilities, expected, atol=1e-10)
    bound = 2 * np.pi * np.sqrt(a * (1 - a)) / size + np.pi**2 / size**2
    assert abs(result.probability - a) <= bound


def test_estimation_is_exact_when_the_angle_fits():
    """With a = 1/2 the angle is pi/4, which two phase qubits hold exactly."""
    uniform = Circuit(2, [("h", (0,)), ("h", (1,))])
    result = amplitude_estimation(uniform, ["00", "11"], 2)  # a = 1/2
    assert result.probability == pytest.approx(0.5)
