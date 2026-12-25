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
"""Randomized benchmarking, cross-entropy benchmarking and quantum volume."""

from __future__ import annotations

import numpy as np
import pytest

from qcml.backends import get_backend
from qcml.circuits import Circuit
from qcml.device_tests import (
    clifford_group,
    cross_entropy_benchmarking,
    linear_xeb,
    quantum_volume,
    quantum_volume_circuit,
    random_circuit,
    randomized_benchmarking,
    rb_circuit,
)
from qcml.noise import NoiseModel

BACKEND = get_backend("pennylane")


def runner(noise=None):
    return lambda circuit: BACKEND.probabilities(circuit, noise=noise)


@pytest.mark.parametrize(("n", "size"), [(1, 24), (2, 11520)])
def test_size_of_the_clifford_group(n, size):
    assert len(clifford_group(n)) == size


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("as_one_gate", [False, True])
def test_without_noise_every_sequence_returns_to_zero(n, as_one_gate):
    for seed in range(5):
        circuit = rb_circuit(n, 7, seed=seed, as_one_gate=as_one_gate)
        assert runner()(circuit)[0] == pytest.approx(1.0)
    if as_one_gate:
        assert [g[0] for g in circuit.gates] == ["unitary"] * 8


def test_one_qubit_decay_matches_the_noise():
    """Magesan et al., equations 5 and 6: here r = 2p/3 exactly."""
    p = 0.03
    result = randomized_benchmarking(
        runner(NoiseModel(depolarizing=p)),
        lengths=(1, 4, 8, 16),
        sequences=3,
        as_one_gate=True,
    )
    f = 1 - 4 * p / 3
    assert result.decay == pytest.approx(f, abs=1e-6)
    assert result.error_per_clifford == pytest.approx(2 * p / 3, abs=1e-6)
    np.testing.assert_allclose(
        result.survival, [0.5 + 0.5 * f ** (m + 1) for m in (1, 4, 8, 16)]
    )


def test_two_qubit_decay_matches_the_noise():
    p = 0.02
    result = randomized_benchmarking(
        runner(NoiseModel(depolarizing=p)),
        n_qubits=2,
        lengths=(1, 3, 6, 12, 20),
        sequences=40,
        as_one_gate=True,
    )
    f = 1 - 4 * p / 3
    decay = (6 * f + 9 * f**2) / 15  # average over the 15 Pauli words
    assert result.error_per_clifford == pytest.approx((1 - decay) * 3 / 4, rel=0.05)


def test_random_circuit_never_repeats_a_one_qubit_gate():
    circuit = random_circuit(4, depth=12, seed=0)
    previous = {}
    for name, qubits, *values in circuit.gates:
        if name != "cz":
            gate = values[0].round(6).tobytes()
            assert previous.get(qubits[0]) != gate
            previous[qubits[0]] = gate
    assert random_circuit(4, depth=12, seed=0).gates[0][1] == circuit.gates[0][1]


def test_linear_xeb_formula():
    ideal = np.array([0.5, 0.25, 0.25, 0.0])
    assert linear_xeb(ideal, ideal) == pytest.approx(4 * 0.375 - 1)
    assert linear_xeb(ideal, np.ones(4) / 4) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="length"):
        linear_xeb(ideal, np.ones(2) / 2)


def test_cross_entropy_benchmarking():
    perfect = cross_entropy_benchmarking(runner(), 4, depth=10, circuits=30)
    # Porter-Thomas: 2^n sum p^2 - 1 is (D - 1) / (D + 1) on average
    assert perfect.fidelity == pytest.approx(15 / 17, abs=0.12)
    noisy = cross_entropy_benchmarking(
        runner(NoiseModel(depolarizing=0.01)), 4, depth=10, circuits=30
    )
    assert 0.2 < noisy.fidelity < 0.85 * perfect.fidelity
    assert noisy.standard_error > 0
    useless = cross_entropy_benchmarking(
        lambda c: np.ones(16) / 16, 4, depth=10, circuits=30
    )
    assert useless.fidelity == pytest.approx(0.0, abs=1e-9)


def test_model_circuit_of_quantum_volume():
    circuit = quantum_volume_circuit(5, seed=1)
    assert [g[0] for g in circuit.gates] == ["unitary"] * 10  # 5 layers, 2 pairs
    for _, _, matrix in circuit.gates:
        assert np.linalg.det(matrix) == pytest.approx(1.0)


def test_quantum_volume_of_a_perfect_and_a_useless_device():
    perfect = quantum_volume(runner(), 3, circuits=100, shots=100)
    # Cross et al.: an ideal device gives about (1 + ln 2) / 2 = 0.85
    assert perfect.heavy_fraction == pytest.approx(0.85, abs=0.05)
    assert perfect.passed
    assert perfect.lower_bound < perfect.heavy_fraction
    n_heavy, shots, circuits = perfect.heavy_fraction * 1e4, 100, 100
    expected = (n_heavy - 2 * np.sqrt(n_heavy * (shots - n_heavy / circuits))) / 1e4
    assert perfect.lower_bound == pytest.approx(expected)
    useless = quantum_volume(lambda c: np.ones(8) / 8, 3, circuits=100, shots=100)
    assert useless.heavy_fraction == pytest.approx(0.5)
    assert not useless.passed


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: rb_circuit(3, 2), "1 or 2"),
        (lambda: rb_circuit(1, -1), "length"),
        (lambda: randomized_benchmarking(runner(), lengths=(1, 2)), "three"),
        (lambda: randomized_benchmarking(runner(), sequences=0), "sequences"),
        (lambda: random_circuit(1, 3), "qubits"),
        (lambda: quantum_volume(runner(), 1), "qubits"),
        (lambda: quantum_volume(runner(), 2, shots=0), "shots"),
        (lambda: cross_entropy_benchmarking(runner(), 2, 3, circuits=1), "circuits"),
    ],
)
def test_bad_arguments(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_no_decay_is_reported():
    result = randomized_benchmarking(runner(), lengths=(1, 2, 4), sequences=2)
    assert result.error_per_clifford == pytest.approx(0.0, abs=1e-9)
    assert isinstance(rb_circuit(1, 0), Circuit)
