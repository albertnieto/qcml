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
"""Error channels, errors for chosen gates and qubits, and gate times."""

from __future__ import annotations

from math import exp

import numpy as np
import pytest

from qcml.backends import get_backend
from qcml.circuits import Circuit
from qcml.mitigation import probabilistic_error_cancellation
from qcml.noise import (
    Channel,
    GateError,
    NoiseModel,
    amplitude_damping_channel,
    depolarizing_channel,
    pauli_channel,
    thermal_relaxation_channel,
)

X = np.array([[0, 1], [1, 0]])
Z = np.diag([1, -1])


def rho_of(circuit, noise):
    return np.asarray(get_backend("pennylane").density_matrix(circuit, noise=noise))


def apply(channel, rho):
    return sum(k @ rho @ k.conj().T for k in channel.kraus)


def random_rho(n, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(2**n, 2**n)) + 1j * rng.normal(size=(2**n, 2**n))
    rho = a @ a.conj().T
    return rho / np.trace(rho)


# -- channels ----------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [np.eye(3)],
        [np.ones((2, 3))],
        [0.5 * np.eye(2)],  # loses probability
        [np.eye(2), X],  # creates probability
        [np.eye(2), np.eye(4)],
        [np.full((2, 2), np.nan)],
    ],
)
def test_invalid_channels_are_refused(bad):
    with pytest.raises(ValueError, match="matri|channel|probability"):
        Channel(bad)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_a_channel_is_valid_in_the_sense_of_wood_et_al(n):
    """Choi matrix positive (complete positivity) with partial trace 1 (Eq. 3.22)."""
    channel = depolarizing_channel(0.3, n)
    assert channel.n_qubits == n
    choi = channel.choi()
    assert np.linalg.eigvalsh(choi).min() > -1e-12
    d = 2**n
    kept = np.einsum("iaja->ij", choi.reshape(d, d, d, d))
    np.testing.assert_allclose(kept, np.eye(d), atol=1e-12)
    rho = random_rho(n)
    again = Channel.from_choi(choi)
    np.testing.assert_allclose(apply(again, rho), apply(channel, rho), atol=1e-12)


def test_a_map_that_is_not_completely_positive_is_refused():
    transpose = np.zeros((4, 4))  # rho -> rho^T keeps probability, but not physical
    for i in range(2):
        for j in range(2):
            transpose[2 * i + j, 2 * j + i] = 1
    with pytest.raises(ValueError, match="positive"):
        Channel.from_choi(transpose)


def test_depolarizing_and_pauli_channels():
    rho = random_rho(2)
    p = 0.2
    paulis = [np.eye(2), X, 1j * X @ Z, Z]
    words = [np.kron(a, b) for a in paulis for b in paulis][1:]
    want = (1 - p) * rho + p / 15 * sum(w @ rho @ w.conj().T for w in words)
    np.testing.assert_allclose(apply(depolarizing_channel(p, 2), rho), want)
    want = 0.7 * rho + 0.3 * np.kron(X, Z) @ rho @ np.kron(X, Z)
    np.testing.assert_allclose(apply(pauli_channel({"XZ": 0.3}), rho), want)


@pytest.mark.parametrize("probabilities", [{}, {"XA": 0.1}, {"X": 0.6, "Z": 0.6}])
def test_bad_pauli_channels(probabilities):
    with pytest.raises(ValueError, match="Pauli|between|add up"):
        pauli_channel(probabilities)


def test_thermal_relaxation_is_the_papers_channel():
    """Georgopoulos et al., Eq. 4: identity, Z and reset, when T2 <= T1."""
    t, t1, t2 = 0.3, 1.0, 0.8
    reset = 1 - exp(-t / t1)
    z = (1 - reset) * (1 - exp(-t / t2) * exp(t / t1)) / 2
    paper = Channel(
        [
            np.sqrt(1 - z - reset) * np.eye(2),
            np.sqrt(z) * Z,
            np.sqrt(reset) * np.array([[1, 0], [0, 0]]),
            np.sqrt(reset) * np.array([[0, 1], [0, 0]]),
        ]
    )
    rho = random_rho(1)
    ours = thermal_relaxation_channel(t, t1, t2)
    np.testing.assert_allclose(apply(ours, rho), apply(paper, rho), atol=1e-12)


@pytest.mark.parametrize("t2", [0.4, 1.0, 1.7, 2.0])
def test_thermal_relaxation_decays(t2):
    t, t1, excited = 0.5, 1.0, 0.1
    rho = random_rho(1, 3)
    out = apply(thermal_relaxation_channel(t, t1, t2, excited), rho)
    stays = exp(-t / t1)
    assert out[1, 1] == pytest.approx(excited + (rho[1, 1] - excited) * stays)
    assert out[0, 1] == pytest.approx(rho[0, 1] * exp(-t / t2))


# -- errors for chosen gates and qubits --------------------------------------


def test_an_error_only_on_the_chosen_gate_and_qubit():
    circuit = Circuit(2, [("x", (0,)), ("x", (1,)), ("h", (0,)), ("h", (0,))])
    noise = NoiseModel(errors=[GateError(pauli_channel({"X": 0.25}), ["x"], [1])])
    probs = get_backend("pennylane").probabilities(circuit, noise=noise)
    np.testing.assert_allclose(probs, [0, 0, 0.25, 0.75], atol=1e-12)


def test_a_two_qubit_error_on_one_pair_in_one_order():
    error = GateError(pauli_channel({"XI": 1.0}), ["cx"], [1, 2])
    noise = NoiseModel(errors=[error])
    hit = Circuit(3, [("cx", (1, 2))])
    assert rho_of(hit, noise)[0b010, 0b010] == pytest.approx(1)
    for qubits in [(2, 1), (0, 1)]:
        other = Circuit(3, [("cx", qubits)])
        assert rho_of(other, noise)[0, 0] == pytest.approx(1)


def test_general_errors_match_the_old_settings():
    circuit = Circuit(2, [("h", (0,)), ("cx", (0, 1)), ("ry", (1,), 0.3)])
    old = NoiseModel(depolarizing=0.05, amplitude_damping=0.1)
    new = NoiseModel(
        errors=[
            GateError(depolarizing_channel(0.05)),
            GateError(amplitude_damping_channel(0.1)),
        ]
    )
    # the old settings apply both to one qubit before the next one
    np.testing.assert_allclose(rho_of(circuit, new), rho_of(circuit, old), atol=1e-12)


def test_readout_errors_per_qubit_and_direction():
    circuit = Circuit(2, [("x", (1,))])  # true bits 0 1
    noise = NoiseModel(readout=[(0.1, 0.5), 0.2])
    probs = get_backend("pennylane").probabilities(circuit, noise=noise)
    np.testing.assert_allclose(probs, [0.9 * 0.2, 0.9 * 0.8, 0.1 * 0.2, 0.1 * 0.8])
    measured = Circuit(
        2,
        [("x", (1,)), ("measure", (0,), 0), ("measure", (1,), 1)],
    )
    bits = get_backend("pennylane").bit_probabilities(measured, noise=noise)
    assert bits["01"] == pytest.approx(0.9 * 0.8)
    assert bits["10"] == pytest.approx(0.1 * 0.2)


@pytest.mark.parametrize(
    "arguments",
    [
        {"errors": [depolarizing_channel(0.1)]},  # not a GateError
        {"readout": [0.1, 1.5]},
        {"t1": [1.0, -1.0]},
        {"t1": [1.0, 1.0], "t2": [1.0, 2.5]},
        {"durations": {"cnot": 1.0}},
        {"durations": {"cx": -1.0}},
    ],
)
def test_bad_noise_models(arguments):
    with pytest.raises(
        ValueError, match="between|positive|longer|GateError|gates|negative"
    ):
        NoiseModel(**arguments)


@pytest.mark.parametrize(
    "arguments",
    [
        {"channel": "x"},
        {"channel": depolarizing_channel(0.1), "gates": ["cnot"]},
        {"channel": depolarizing_channel(0.1, 2), "qubits": [0]},
    ],
)
def test_bad_gate_errors(arguments):
    with pytest.raises(ValueError, match="Channel|gates|qubits"):
        GateError(**arguments)


def test_too_few_per_qubit_values():
    noise = NoiseModel(readout=[0.1])
    with pytest.raises(ValueError, match="2 qubits"):
        get_backend("pennylane").probabilities(Circuit(2, []), noise=noise)


# -- gate times --------------------------------------------------------------


def excited(circuit, noise, qubit):
    probs = get_backend("pennylane").probabilities(circuit, qubits=[qubit], noise=noise)
    return float(probs[1])


def test_relaxation_during_gates_and_while_waiting():
    """Qubit 0 waits while qubit 1 runs three slow gates, and decays."""
    noise = NoiseModel(t1=10.0, durations={"x": 1.0, "h": 2.0})
    circuit = Circuit(2, [("x", (0,)), ("h", (1,)), ("h", (1,)), ("h", (1,))])
    # 1 s during its own gate, then 5 s of waiting until qubit 1 is done
    assert excited(circuit, noise, 0) == pytest.approx(exp(-6 / 10))


def test_a_qubit_waits_before_a_two_qubit_gate():
    noise = NoiseModel(t1=10.0, durations={"x": 1.0, "h": 4.0, "cz": 2.0})
    circuit = Circuit(2, [("x", (0,)), ("h", (1,)), ("cz", (0, 1))])
    assert excited(circuit, noise, 0) == pytest.approx(exp(-6 / 10))


def test_time_of_one_pair_wins_over_the_time_of_the_gate():
    noise = NoiseModel(t1=10.0, durations={"cx": 1.0, ("cx", (1, 0)): 3.0, "x": 0.0})
    circuit = Circuit(2, [("x", (0,)), ("cx", (1, 0))])
    assert excited(circuit, noise, 0) == pytest.approx(exp(-3 / 10))


def test_delay_and_barrier_keep_the_time():
    noise = NoiseModel(t1=10.0, durations={"h": 1.0})
    gates = [("x", (0,)), ("delay", (1,), 5.0), ("barrier", (0, 1)), ("h", (1,))]
    assert excited(Circuit(2, gates), noise, 0) == pytest.approx(exp(-6 / 10))


def test_detuning_turns_waiting_qubits_only():
    noise = NoiseModel(detuning=np.pi, durations={"h": 1.0})
    waits = Circuit(2, [("h", (0,)), ("h", (1,)), ("h", (1,))])
    # qubit 0 waits 1 s after its H, which turns it from + to -
    rho = rho_of(waits, noise).reshape(2, 2, 2, 2)
    zero = np.einsum("iaja->ij", rho)
    assert zero[0, 1] == pytest.approx(-0.5)


def test_times_per_qubit():
    noise = NoiseModel(t1=[10.0, 1.0], durations={"x": 1.0})
    circuit = Circuit(2, [("x", (0,)), ("x", (1,))])
    assert excited(circuit, noise, 0) == pytest.approx(exp(-0.1))
    assert excited(circuit, noise, 1) == pytest.approx(exp(-1))


def test_gates_take_no_time_without_durations():
    circuit = Circuit(1, [("x", (0,))])
    assert excited(circuit, NoiseModel(t1=1.0), 0) == pytest.approx(1)


def test_time_with_measurement_and_if():
    noise = NoiseModel(t1=10.0, durations={"x": 1.0, "measure": 4.0})
    gates = [
        ("x", (0,)),
        ("measure", (1,), 0),
        ("if", (), ("!=", ("bit", 0), ("const", 1)), (("x", (1,)),), ()),
    ]
    # the gate on qubit 0 (1 s) runs during the measurement (4 s), then the branch
    assert excited(Circuit(2, gates), noise, 0) == pytest.approx(exp(-5 / 10))


@pytest.mark.parametrize(
    "noise",
    [
        NoiseModel(errors=[GateError(amplitude_damping_channel(0.1))]),
        NoiseModel(depolarizing=0.1, durations={"x": 1.0}),
    ],
)
def test_error_cancellation_refuses_what_it_cannot_undo(noise):
    with pytest.raises(ValueError, match="only depolarizing"):
        probabilistic_error_cancellation(lambda c: 0.0, Circuit(1, []), noise)
