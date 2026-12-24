"""Quantum walks against closed formulas and direct calculations."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import expm

from qcml.algorithms import (
    coined_walk,
    coined_walk_circuit,
    continuous_walk,
    szegedy_walk_circuit,
)
from qcml.noise import NoiseModel


def hypercube(n):
    size = 2**n
    adjacency = np.zeros((size, size))
    for v in range(size):
        for bit in range(n):
            adjacency[v, v ^ (1 << bit)] = 1
    return adjacency


@pytest.mark.parametrize("time", [0.3, np.pi / 2])
def test_continuous_walk_on_a_hypercube(time):
    """Each bit flips on its own: the far corner has chance sin^2n(t)."""
    probabilities = continuous_walk(hypercube(3), time).probabilities
    assert probabilities[7] == pytest.approx(np.sin(time) ** 6, abs=1e-10)
    assert probabilities[0] == pytest.approx(np.cos(time) ** 6, abs=1e-10)


def test_continuous_walk_on_a_graph_that_is_not_a_power_of_two():
    """A ring of 5: the extra basis states are never reached."""
    ring = np.roll(np.eye(5), 1, axis=0) + np.roll(np.eye(5), -1, axis=0)
    result = continuous_walk(ring, 1.7, start=2)
    assert result.probabilities.shape == (5,)
    expected = np.abs(expm(-1j * 1.7 * ring)[:, 2]) ** 2
    np.testing.assert_allclose(result.probabilities, expected, atol=1e-10)


@pytest.mark.parametrize(
    "adjacency", [np.array([[0, 1], [0, 0]]), np.ones((2, 3)), np.eye(1)]
)
def test_continuous_walk_rejects_what_is_not_a_graph(adjacency):
    with pytest.raises(ValueError, match="symmetric|at least two"):
        continuous_walk(adjacency, 1.0)


def test_continuous_walk_rejects_a_start_outside():
    with pytest.raises(ValueError, match="start"):
        continuous_walk(hypercube(2), 1.0, start=4)


def direct_coined_walk(size, steps, start, coin):
    """The same walk on a table of amplitudes, without circuits."""
    amplitudes = np.zeros((2, size), dtype=complex)
    amplitudes[:, start] = coin
    hadamard = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    for _ in range(steps):
        amplitudes = hadamard @ amplitudes
        amplitudes[0] = np.roll(amplitudes[0], 1)  # coin 0: one place up
        amplitudes[1] = np.roll(amplitudes[1], -1)  # coin 1: one place down
    return (np.abs(amplitudes) ** 2).sum(axis=0)


@pytest.mark.parametrize(("n", "steps", "start"), [(1, 3, 0), (2, 5, 1), (3, 7, 4)])
def test_coined_walk(n, steps, start):
    result = coined_walk(n, steps, start=start)
    expected = direct_coined_walk(2**n, steps, start, np.array([1, 0]))
    np.testing.assert_allclose(result.probabilities, expected, atol=1e-10)


def test_coined_walk_spreads_faster_than_a_random_walk():
    """After t steps the spread grows like t, not like sqrt(t)."""
    symmetric = [("h", (0,)), ("s", (0,))]
    result = coined_walk(6, 20, start=32, coin_state=symmetric)
    offsets = np.arange(64) - 32
    assert np.sqrt((result.probabilities * offsets**2).sum()) > 2 * np.sqrt(20)
    np.testing.assert_allclose(
        result.probabilities[32 - 10], result.probabilities[32 + 10], atol=1e-10
    )


def test_coined_walk_rejects_bad_input():
    with pytest.raises(ValueError, match="start"):
        coined_walk_circuit(2, 1, start=4)
    with pytest.raises(ValueError, match="steps"):
        coined_walk_circuit(2, -1)
    with pytest.raises(ValueError, match="qubit"):
        coined_walk_circuit(0, 1)


def test_szegedy_eigenphases_come_from_the_discriminant(circuit_matrix):
    """Szegedy 2004: the walk has phases +-arccos(lambda), lambda of D."""
    transition = np.array(
        [
            [0.1, 0.6, 0.2, 0.1],
            [0.3, 0.3, 0.2, 0.2],
            [0.25, 0.25, 0.25, 0.25],
            [0.0, 0.5, 0.0, 0.5],
        ]
    )  # row x holds the chances of the next place
    discriminant = np.sqrt(transition * transition.T)
    walk = circuit_matrix(szegedy_walk_circuit(transition))
    phases = np.angle(np.linalg.eigvals(walk))
    for value in np.linalg.eigvalsh(discriminant):
        expected = np.arccos(np.clip(value, -1, 1))
        for sign in (1, -1):
            gap = np.abs(np.angle(np.exp(1j * (phases - sign * expected))))
            assert gap.min() < 1e-7


def test_szegedy_step_moves_the_first_register_to_the_second(circuit_matrix):
    """On |x>|p_x> the walk only swaps: reflection leaves the state alone."""
    transition = np.array([[0.2, 0.8], [0.6, 0.4]])
    walk = circuit_matrix(szegedy_walk_circuit(transition))
    for x in range(2):
        state = np.kron(np.eye(2)[x], np.sqrt(transition[x]))
        swapped = np.kron(np.sqrt(transition[x]), np.eye(2)[x])
        np.testing.assert_allclose(walk @ state, swapped, atol=1e-10)


@pytest.mark.parametrize(
    "transition",
    [np.eye(3), np.array([[0.5, 0.4], [0.5, 0.5]]), np.array([[1.5, -0.5], [0, 1]])],
)
def test_szegedy_rejects_what_is_not_a_markov_chain(transition):
    with pytest.raises(ValueError, match="rows|power of two"):
        szegedy_walk_circuit(transition)


def test_noise_can_move_the_walker_off_a_graph_that_is_padded():
    """Three nodes need two qubits; noise can reach the fourth, unused state."""
    triangle = np.ones((3, 3)) - np.eye(3)
    result = continuous_walk(triangle, 1.0, noise=NoiseModel(depolarizing=0.1))
    assert result.probabilities.shape == (3,)
    assert 0.9 < result.probabilities.sum() < 1 - 1e-3
