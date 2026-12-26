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
"""Crosstalk (errors on other qubits) and leakage (a third level)."""

from __future__ import annotations

import numpy as np
import pytest

from qcml.backends import get_backend
from qcml.circuits import Circuit
from qcml.leakage import leakage_kraus, simulate_leakage
from qcml.noise import GateError, NoiseModel, pauli_channel
from qcml.trajectories import simulate_trajectories

FLIP = pauli_channel({"X": 1.0})


def probabilities(circuit, noise):
    return get_backend("pennylane").probabilities(circuit, noise=noise)


def test_a_gate_disturbs_its_neighbour_only():
    error = GateError(FLIP, ["x"], qubits=[0], on=[1])
    noise = NoiseModel(errors=[error])
    np.testing.assert_allclose(
        probabilities(Circuit(3, [("x", (0,))]), noise)[0b110], 1
    )
    # the same gate on another qubit does nothing to qubit 1
    np.testing.assert_allclose(
        probabilities(Circuit(3, [("x", (2,))]), noise)[0b001], 1
    )


def test_a_joint_error_on_two_neighbours():
    error = GateError(pauli_channel({"XX": 0.25}), ["cx"], on=[2, 3])
    probs = probabilities(Circuit(4, [("cx", (0, 1))]), NoiseModel(errors=[error]))
    assert probs[0b0011] == pytest.approx(0.25)
    # a gate that uses one of those qubits causes no crosstalk on the pair
    probs = probabilities(Circuit(4, [("cx", (2, 1))]), NoiseModel(errors=[error]))
    assert probs[0] == pytest.approx(1)


def test_crosstalk_happens_at_the_time_of_the_gate():
    """Qubit 1 decays while it waits, is flipped at second 5, decays again."""
    error = GateError(FLIP, ["z"], qubits=[0], on=[1])
    noise = NoiseModel(t1=10.0, durations={"x": 1.0}, errors=[error])
    gates = [("x", (1,)), ("delay", (0,), 5.0), ("z", (0,)), ("delay", (0,), 3.0)]
    probs = probabilities(Circuit(2, gates), noise)
    assert probs[0b01] + probs[0b11] == pytest.approx((1 - np.exp(-0.5)) * np.exp(-0.3))


def test_crosstalk_works_with_trajectories():
    noise = NoiseModel(errors=[GateError(FLIP, ["x"], on=[1])])
    result = simulate_trajectories(Circuit(2, [("x", (0,))]), noise, trajectories=5)
    assert (result.samples == 1).all()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"on": [1, 1]}, "different"),
        ({"on": [-1]}, "different"),
        ({"on": []}, "different"),
    ],
)
def test_bad_crosstalk(arguments, message):
    with pytest.raises(ValueError, match=message):
        GateError(FLIP, **arguments)


def test_crosstalk_outside_the_circuit():
    noise = NoiseModel(errors=[GateError(FLIP, on=[5])])
    with pytest.raises(ValueError, match="qubit 5"):
        probabilities(Circuit(2, [("x", (0,))]), noise)


# -- leakage ------------------------------------------------------------------


@pytest.mark.parametrize(("l1", "l2"), [(0.1, 0.0), (0.05, 0.2), (0.0, 0.3)])
def test_rates_are_those_of_wood_and_gambetta(l1, l2):
    """Eq. 2: average population that leaves, and that returns."""
    kraus = leakage_kraus(l1, l2)
    np.testing.assert_allclose(sum(k.T @ k for k in kraus), np.eye(3), atol=1e-12)

    def out(state):
        return sum(k @ state @ k.conj().T for k in kraus)

    computational = np.diag([0.5, 0.5, 0.0])
    leaked = np.diag([0.0, 0.0, 1.0])
    assert out(computational)[2, 2] == pytest.approx(l1)
    assert np.trace(out(leaked)[:2, :2]) == pytest.approx(l2)


@pytest.mark.parametrize("m", [1, 3, 10])
def test_leakage_builds_up_as_in_lemma_1(m):
    l1, l2 = 0.08, 0.15
    circuit = Circuit(1, [("ry", (0,), 0.7)] * m)
    result = simulate_leakage(circuit, NoiseModel(leakage=l1, seepage=l2))
    want = l1 / (l1 + l2) * (1 - (1 - l1 - l2) ** m)
    assert result.leaked[0] == pytest.approx(want)


def test_without_leakage_it_is_the_usual_simulation():
    rng = np.random.default_rng(1)
    state = rng.normal(size=4) + 1j * rng.normal(size=4)
    gates = [
        ("amplitudes", (2, 0), state / np.linalg.norm(state)),
        ("h", (1,)),
        ("cx", (1, 2)),
        ("ccx", (0, 1, 2)),
        ("measure", (0,), 0),
        ("if", (), ("bit", 0), (("x", (1,)),), ()),
        ("reset", (2,)),
        ("ry", (2,), 0.4),
        ("gphase", (), 0.3),
    ]
    circuit = Circuit(3, gates)
    noise = NoiseModel(depolarizing=0.05, amplitude_damping=0.02, readout=0.03)
    result = simulate_leakage(circuit, noise)
    np.testing.assert_allclose(
        result.probabilities, probabilities(circuit, noise), atol=1e-12
    )
    bits = get_backend("pennylane").bit_probabilities(circuit, noise=noise)
    assert result.bits == pytest.approx(bits)
    np.testing.assert_allclose(result.leaked, 0, atol=1e-12)


def test_a_leaked_qubit_is_read_as_1_blocks_gates_and_can_be_reset():
    noise = NoiseModel(leakage=1.0)
    gone = simulate_leakage(Circuit(2, [("h", (0,))]), noise)
    assert gone.leaked[0] == pytest.approx(1)
    np.testing.assert_allclose(gone.probabilities, [0, 0, 1, 0], atol=1e-12)
    # the control has leaked with chance 1/2; then cx leaves the target at 0,
    # which it reads unless it leaks itself
    half = NoiseModel(leakage=0.5)
    both = simulate_leakage(Circuit(2, [("x", (0,)), ("cx", (0, 1))]), half)
    assert both.probabilities[[0b00, 0b10]].sum() == pytest.approx(0.25)
    back = simulate_leakage(Circuit(1, [("x", (0,)), ("reset", (0,))]), noise)
    assert back.probabilities[0] == pytest.approx(1)


def test_other_simulators_refuse_leakage():
    noise = NoiseModel(leakage=0.1)
    with pytest.raises(ValueError, match="qcml.leakage"):
        probabilities(Circuit(1, []), noise)
    with pytest.raises(ValueError, match="qcml.leakage"):
        simulate_trajectories(Circuit(1, []), noise)


def test_too_many_qubits():
    with pytest.raises(ValueError, match="too many"):
        simulate_leakage(Circuit(8, []), NoiseModel(leakage=0.1))
