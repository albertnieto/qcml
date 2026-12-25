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
"""Readout calibration, twirling, decoupling, PEC and CDR."""

from __future__ import annotations

import numpy as np
import pytest

from qcml.backends import get_backend
from qcml.circuits import Circuit, Parameter
from qcml.mitigation import (
    calibrate_readout,
    clifford_data_regression,
    correct_readout,
    dynamical_decoupling,
    pauli_twirl,
    probabilistic_error_cancellation,
    twirled_average,
)
from qcml.noise import NoiseModel

PI = np.pi
BACKEND = get_backend("pennylane")


def unitary(circuit):
    n = circuit.n_qubits
    columns = []
    for k in range(2**n):
        start = [("x", (q,)) for q in range(n) if k >> (n - 1 - q) & 1]
        columns.append(BACKEND.state(Circuit(n, [*start, *circuit.gates])))
    return np.stack(columns, axis=1)


def noisy(noise, observable):
    return lambda circuit: float(BACKEND.expectation(circuit, observable, noise=noise))


# ---- the two new errors of the noise model


def test_zz_error_after_two_qubit_gates():
    circuit = Circuit(2, [("h", (0,)), ("h", (1,)), ("cz", (0, 1))])
    with_error = Circuit(2, [*circuit.gates, ("rzz", (0, 1), 0.3)])
    np.testing.assert_allclose(
        BACKEND.density_matrix(circuit, noise=NoiseModel(two_qubit_zz=0.3)),
        BACKEND.density_matrix(with_error),
        atol=1e-12,
    )


def test_detuning_turns_waiting_qubits():
    circuit = Circuit(1, [("h", (0,)), ("delay", (0,), 2.0), ("h", (0,))])
    value = noisy(NoiseModel(detuning=0.4), [("Z", 1.0)])(circuit)
    assert value == pytest.approx(np.cos(0.8))


# ---- readout calibration


@pytest.mark.parametrize("full", [False, True])
def test_calibration_measures_the_readout_error(full):
    noise = NoiseModel(readout=0.07)

    def run(circuit):
        return BACKEND.probabilities(circuit, noise=noise)

    matrix = calibrate_readout(run, 2, full=full)
    single = np.array([[0.93, 0.07], [0.07, 0.93]])
    expected = np.kron(single, single) if full else np.stack([single, single])
    np.testing.assert_allclose(matrix, expected, atol=1e-12)
    circuit = Circuit(2, [("ry", (0,), 0.8), ("cx", (0, 1))])
    np.testing.assert_allclose(
        correct_readout(run(circuit), matrix),
        BACKEND.probabilities(circuit),
        atol=1e-9,
    )


def test_calibration_with_a_different_error_on_each_qubit():
    matrices = np.array([[[0.9, 0.2], [0.1, 0.8]], [[0.97, 0.05], [0.03, 0.95]]])
    ideal = np.array([0.1, 0.2, 0.3, 0.4])
    measured = np.kron(matrices[0], matrices[1]) @ ideal
    np.testing.assert_allclose(correct_readout(measured, matrices), ideal)


@pytest.mark.parametrize("matrix", [np.eye(3), np.zeros((2, 2, 2)), np.ones((4, 4))])
def test_bad_calibration_matrix(matrix):
    with pytest.raises(ValueError, match="calibration"):
        correct_readout(np.ones(4) / 4, matrix)


# ---- Pauli twirling


@pytest.mark.parametrize("seed", range(8))
def test_twirling_does_not_change_the_circuit(seed):
    circuit = Circuit(
        3, [("h", (0,)), ("cx", (0, 1)), ("cz", (1, 2)), ("t", (2,)), ("cx", (2, 0))]
    )
    twirled = pauli_twirl(circuit, seed=seed)
    assert len(twirled.gates) > len(circuit.gates)
    np.testing.assert_allclose(unitary(twirled), unitary(circuit), atol=1e-9)


def test_twirling_turns_a_zz_error_into_a_random_one():
    """The average of all 16 twirls of the error is ZZ with chance sin^2."""
    angle = 0.5
    noise = NoiseModel(two_qubit_zz=angle)
    circuit = Circuit(2, [("ry", (0,), 0.7), ("ry", (1,), 1.9), ("cx", (0, 1))])
    ideal = BACKEND.density_matrix(circuit)
    zz = np.diag([1, -1, -1, 1])
    chance = np.sin(angle / 2) ** 2
    expected = (1 - chance) * ideal + chance * zz @ ideal @ zz
    total = 0
    for seed in range(1600):
        total = total + BACKEND.density_matrix(pauli_twirl(circuit, seed), noise=noise)
    np.testing.assert_allclose(total / 1600, expected, atol=0.02)
    average = twirled_average(noisy(noise, [("XI", 1.0)]), circuit, copies=50, seed=1)
    assert average == twirled_average(
        noisy(noise, [("XI", 1.0)]), circuit, copies=50, seed=1
    )


def test_twirling_inside_blocks_and_bad_copies():
    circuit = Circuit(
        2, [("measure", (0,), 0), ("if", (), ("bit", 0), (("cx", (0, 1)),), ())]
    )
    (_, _, _, then, _) = pauli_twirl(circuit, seed=3).gates[1]
    assert ("cx", (0, 1)) in then
    with pytest.raises(ValueError, match="copies"):
        twirled_average(lambda c: 0.0, circuit, copies=0)


# ---- dynamical decoupling


@pytest.mark.parametrize("sequence", ["xx", "xy4"])
def test_decoupling_removes_a_constant_drift(sequence):
    circuit = Circuit(1, [("h", (0,)), ("delay", (0,), 3.0), ("h", (0,))])
    run = noisy(NoiseModel(detuning=0.7), [("Z", 1.0)])
    assert run(circuit) < 0
    decoupled = dynamical_decoupling(circuit, sequence)
    assert run(decoupled) == pytest.approx(1.0)
    np.testing.assert_allclose(unitary(decoupled), unitary(circuit), atol=1e-9)
    assert sum(g[2] for g in decoupled.gates if g[0] == "delay") == pytest.approx(3.0)


def test_unknown_sequence():
    with pytest.raises(ValueError, match="sequence"):
        dynamical_decoupling(Circuit(1), "zz")


# ---- probabilistic error cancellation


def test_cancellation_is_unbiased_and_close():
    noise = NoiseModel(depolarizing=0.05, two_qubit_depolarizing=0.08)
    circuit = Circuit(2, [("ry", (0,), 0.6), ("cx", (0, 1)), ("ry", (1,), 0.4)])
    observable = [("ZZ", 1.0), ("XI", 0.5)]
    ideal = float(BACKEND.expectation(circuit, observable))
    run = noisy(noise, observable)
    result = probabilistic_error_cancellation(run, circuit, noise, samples=3000)
    assert abs(run(circuit) - ideal) > 0.15
    assert abs(result.value - ideal) < 5 * result.standard_error
    assert result.standard_error < 0.06

    def gamma(p):  # one qubit: (3 / f - 1) / 2 with f = 1 - 4p/3
        return (3 / (1 - 4 * p / 3) - 1) / 2

    assert result.overhead == pytest.approx(gamma(0.05) ** 2 * gamma(0.08) ** 2)


def test_cancellation_of_one_gate_summed_exactly():
    """Temme et al., equation 7: the signed mixture is the ideal gate."""
    from qcml.mitigation import _insert_paulis, _quasi_probabilities

    p = 0.2
    noise = NoiseModel(depolarizing=p)
    gate = ("ry", (0,), 0.9)
    q = _quasi_probabilities(p)
    assert q.sum() == pytest.approx(1.0)
    total = sum(
        q[k]
        * BACKEND.density_matrix(Circuit(1, [_insert_paulis(gate, [k])]), noise=noise)
        for k in range(4)
    )
    np.testing.assert_allclose(
        total, BACKEND.density_matrix(Circuit(1, [gate])), atol=1e-12
    )


@pytest.mark.parametrize(
    ("noise", "message"),
    [
        (NoiseModel(amplitude_damping=0.1), "depolarizing"),
        (NoiseModel(two_qubit_zz=0.1), "depolarizing"),
        (NoiseModel(depolarizing=0.75), "cannot be undone"),
    ],
)
def test_cancellation_refuses_other_noise(noise, message):
    with pytest.raises(ValueError, match=message):
        probabilistic_error_cancellation(
            lambda c: 0.0, Circuit(1, [("h", (0,))]), noise
        )


# ---- Clifford data regression


def layered(rng, n=3, layers=3):
    gates = []
    for _ in range(layers):
        gates += [("ry", (q,), float(rng.uniform(0, PI))) for q in range(n)]
        gates += [("cx", (q, q + 1)) for q in range(n - 1)]
        gates += [("rz", (q,), float(rng.uniform(0, PI))) for q in range(n)]
    return Circuit(n, gates)


def test_regression_is_exact_for_depolarizing_noise_on_the_whole_state():
    """A noisy value that is a straight line of the exact one is fitted exactly."""
    circuit = layered(np.random.default_rng(0))
    observable = [("ZZI", 1.0), ("IXX", 0.7)]

    def exact(c):
        return float(BACKEND.expectation(c, observable))

    result = clifford_data_regression(
        lambda c: 0.6 * exact(c) + 0.1, exact, circuit, seed=0
    )
    assert result == pytest.approx(exact(circuit), abs=1e-9)


def test_regression_reduces_gate_noise_on_average():
    """One circuit can come out worse; the mean error over several falls."""
    observable = [("ZII", 1.0), ("IZI", 1.0), ("IIZ", 1.0)]
    run = noisy(NoiseModel(depolarizing=0.02, two_qubit_depolarizing=0.04), observable)

    def exact(c):
        return float(BACKEND.expectation(c, observable))

    raw, corrected = [], []
    for seed in range(8):
        circuit = layered(np.random.default_rng(seed))
        result = clifford_data_regression(run, exact, circuit, seed=seed)
        raw.append(abs(run(circuit) - exact(circuit)))
        corrected.append(abs(result - exact(circuit)))
    assert np.mean(corrected) < 0.5 * np.mean(raw)


def test_regression_bad_arguments():
    circuit = Circuit(1, [("rx", (0,), Parameter(0))])
    with pytest.raises(ValueError, match="bind"):
        clifford_data_regression(lambda c: 0.0, lambda c: 0.0, circuit)
    fixed = Circuit(1, [("rx", (0,), 0.3)])
    with pytest.raises(ValueError, match="same"):
        clifford_data_regression(lambda c: 0.5, lambda c: 0.5, fixed)
    with pytest.raises(ValueError, match="n_circuits"):
        clifford_data_regression(lambda c: 0.0, lambda c: 0.0, fixed, n_circuits=1)
