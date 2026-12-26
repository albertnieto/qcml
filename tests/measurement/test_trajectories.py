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
"""Trajectories must average to the exact density matrix."""

from __future__ import annotations

import numpy as np
import pytest

from qcml.backends import get_backend
from qcml.circuits import Circuit
from qcml.mps import simulate
from qcml.noise import Channel, GateError, NoiseModel, depolarizing_channel
from qcml.trajectories import simulate_trajectories

METHODS = ["statevector", "mps"]
OBSERVABLE = [("ZII", 1.0), ("XIX", 0.7), ("IYZ", -0.4), ("ZZI", 0.3)]


def _two_qubit_damping(p):
    """A two-qubit error whose chances depend on the state."""
    keep = np.diag([1, 1, 1, np.sqrt(1 - p)])
    jump = np.zeros((4, 4))
    jump[1, 3] = np.sqrt(p)  # |11> falls to |01>
    return Channel([keep, jump])


def _circuit():
    rng = np.random.default_rng(3)
    gates = [("ry", (q,), float(rng.uniform(0.5, 2.5))) for q in range(3)]
    gates += [("cx", (2, 0)), ("rz", (1,), 0.7), ("ry", (0,), 1.1)]
    gates += [("cx", (0, 1)), ("h", (2,)), ("ccx", (0, 2, 1)), ("delay", (2,), 1.0)]
    return Circuit(3, gates)


NOISE = NoiseModel(
    depolarizing=0.03,
    amplitude_damping=0.05,
    readout=[(0.02, 0.1), 0.0, 0.05],
    t1=8.0,
    durations={"cx": 1.0, "ry": 0.2},
    errors=[
        GateError(_two_qubit_damping(0.3), ["cx"]),
        GateError(depolarizing_channel(0.05, 2), ["cx"], [2, 0]),
    ],
)


@pytest.mark.parametrize("method", METHODS)
def test_average_is_near_the_exact_noisy_result(method):
    exact = get_backend("pennylane").expectation(_circuit(), OBSERVABLE, noise=NOISE)
    result = simulate_trajectories(
        _circuit(), NOISE, OBSERVABLE, trajectories=300, seed=2, method=method
    )
    assert abs(result.value - exact) < 4 * result.standard_error


@pytest.mark.slow
@pytest.mark.parametrize("method", METHODS)
def test_average_is_the_exact_noisy_result(method):
    backend, circuit = get_backend("pennylane"), _circuit()
    exact = backend.expectation(circuit, OBSERVABLE, noise=NOISE)
    result = simulate_trajectories(
        circuit, NOISE, OBSERVABLE, trajectories=4000, seed=5, method=method
    )
    assert 0 < result.standard_error < 0.03
    assert abs(result.value - exact) < 4 * result.standard_error
    probs = backend.probabilities(circuit, noise=NOISE)
    found = np.bincount(result.samples @ [4, 2, 1], minlength=8) / 4000
    np.testing.assert_allclose(found, probs, atol=0.025)


@pytest.mark.parametrize("method", METHODS)
def test_measurement_and_if(method):
    """A qubit is flipped back if a (sometimes wrong) measurement says 1."""
    gates = [
        ("ry", (0,), 1.3),
        ("measure", (0,), 0),
        ("if", (), ("bit", 0), (("x", (0,)),), ()),
        ("reset", (1,)),
    ]
    circuit, noise = Circuit(2, gates), NoiseModel(readout=0.2, depolarizing=0.05)
    backend = get_backend("pennylane")
    exact = backend.expectation(circuit, [("ZI", 1.0)], noise=noise)
    result = simulate_trajectories(
        circuit, noise, [("ZI", 1.0)], trajectories=4000, method=method
    )
    assert abs(result.value - exact) < 4 * result.standard_error


@pytest.mark.parametrize("method", METHODS)
def test_start_state_on_some_qubits(method):
    state = np.array([0.1, 0.7j, -0.5, 0.5])
    state = state / np.linalg.norm(state)
    circuit = Circuit(3, [("amplitudes", (2, 0), state)])
    exact = get_backend("pennylane").expectation(circuit, OBSERVABLE)
    result = simulate_trajectories(
        circuit, NoiseModel(), OBSERVABLE, trajectories=2, method=method
    )
    assert result.value == pytest.approx(exact)


def test_reduced_density_matrix():
    circuit = Circuit(4, [("ry", (q,), 0.4 + q) for q in range(4)])
    circuit = Circuit(4, [*circuit.gates, ("cx", (0, 2)), ("cx", (3, 1))])
    full = get_backend("pennylane").state(circuit).reshape((2,) * 4)
    mps = simulate(circuit)
    for a, b in [(0, 3), (3, 0), (1, 2)]:
        moved = np.moveaxis(full, (a, b), (0, 1)).reshape(4, -1)
        np.testing.assert_allclose(
            mps.reduced_density_matrix([a, b]), moved @ moved.conj().T, atol=1e-12
        )
    np.testing.assert_allclose(mps.state(), full.reshape(-1), atol=1e-12)


def test_many_qubits_with_matrix_product_states():
    n = 40
    gates = [("x", (0,))] + [("cx", (q, q + 1)) for q in range(n - 1)]
    noise = NoiseModel(readout=0.0, depolarizing=0.0)
    result = simulate_trajectories(
        Circuit(n, gates), noise, trajectories=3, method="mps"
    )
    assert (result.samples == 1).all()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"trajectories": 1}, "trajectories"),
        ({"method": "tensor"}, "method"),
        ({"observable": [("Z", 1.0)]}, "Z"),
    ],
)
def test_bad_arguments(arguments, message):
    with pytest.raises(ValueError, match=message):
        simulate_trajectories(Circuit(2, []), NoiseModel(), **arguments)


def test_too_many_qubits_for_state_vectors():
    with pytest.raises(ValueError, match="mps"):
        simulate_trajectories(Circuit(30, []), NoiseModel())
