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

"""Autoencoder, checked against Romero, Olson and Aspuru-Guzik, arXiv:1612.02806."""

import numpy as np
import pytest
from scipy.linalg import expm
from sklearn.base import clone

from qcml.algorithms.autoencoder import (
    QuantumAutoencoder,
    autoencoder_circuit,
    trash_fidelity,
    trash_fidelity_gradient,
)
from qcml.backends import get_backend
from qcml.circuits import Circuit

Z = np.diag([1.0, -1.0])
Y = np.array([[0, -1j], [1j, 0]])


def hydrogen_like(angles):
    """``cos a |1100> - sin a |0011>``, the form of the H2 ground states."""
    states = np.zeros((len(angles), 16))
    states[:, 0b1100] = np.cos(angles)
    states[:, 0b0011] = -np.sin(angles)
    return states


def matrix(circuit, params):
    backend = get_backend("pennylane")
    n = circuit.n_qubits
    columns = []
    for i in range(2**n):
        flips = [("x", (q,)) for q in range(n) if i >> (n - 1 - q) & 1]
        gates = [*flips, *circuit.gates]
        columns.append(np.asarray(backend.state(Circuit(n, gates), params)))
    return np.stack(columns, axis=1)


def random_states(count, n, seed):
    rng = np.random.default_rng(seed)
    states = rng.normal(size=(count, 2**n)) + 1j * rng.normal(size=(count, 2**n))
    return states / np.linalg.norm(states, axis=1, keepdims=True)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_parameter_counts_of_the_paper(n):
    assert autoencoder_circuit(n, "A").n_params == 15 * n * (n - 1) // 2
    assert autoencoder_circuit(n, "B").n_params == 3 * n * (n - 1) + 6 * n


def test_circuit_b_is_rotations_and_controlled_rotations():
    circuit = autoencoder_circuit(2, "B")
    params = np.random.default_rng(0).uniform(0, 4 * np.pi, circuit.n_params)

    def rotation(a, b, c):
        return expm(-0.5j * c * Z) @ expm(-0.5j * b * Y) @ expm(-0.5j * a * Z)

    zero, one = np.diag([1, 0]), np.diag([0, 1])
    first = np.kron(rotation(*params[0:3]), rotation(*params[3:6]))
    control_0 = np.kron(zero, np.eye(2)) + np.kron(one, rotation(*params[6:9]))
    control_1 = np.kron(np.eye(2), zero) + np.kron(rotation(*params[9:12]), one)
    last = np.kron(rotation(*params[12:15]), rotation(*params[15:18]))
    expected = last @ control_1 @ control_0 @ first
    np.testing.assert_allclose(matrix(circuit, params), expected, atol=1e-12)


@pytest.mark.parametrize("model", ["A", "B"])
def test_cost_is_equation_7(model):
    circuit = autoencoder_circuit(3, model)
    params = np.random.default_rng(1).uniform(0, 4 * np.pi, circuit.n_params)
    states = random_states(3, 3, seed=2)
    weights = np.array([0.5, 0.3, 0.2])
    u = matrix(circuit, params)
    expected = 0
    for weight, state in zip(weights, states, strict=True):
        out = u @ state
        # trace out qubit 0 (kept); the trash qubits 1 and 2 must be |00>
        rho = np.outer(out, out.conj()).reshape(2, 4, 2, 4)
        expected += weight * np.einsum("aiaj->ij", rho)[0, 0].real
    value = trash_fidelity("pennylane", circuit, params, states, [1, 2], weights)
    assert value == pytest.approx(expected)


@pytest.mark.parametrize("model", ["A", "B"])
def test_gradient_matches_finite_differences(model):
    circuit = autoencoder_circuit(3, model)
    params = np.random.default_rng(3).uniform(0, 4 * np.pi, circuit.n_params)
    states = random_states(2, 3, seed=4)

    def cost(values):
        return trash_fidelity("pennylane", circuit, values, states, [2])

    value, gradient = trash_fidelity_gradient("pennylane", circuit, params, states, [2])
    steps = np.eye(len(params)) * 1e-5
    numeric = [(cost(params + s) - cost(params - s)) / 2e-5 for s in steps]
    assert value == pytest.approx(cost(params))
    np.testing.assert_allclose(gradient, numeric, atol=1e-8)


@pytest.mark.slow
@pytest.mark.parametrize("latent", [1, 2])
def test_compresses_states_of_the_hydrogen_form(latent):
    # Table I of the paper: -log10(1 - F) is at least 3.5 on training and new data.
    model = QuantumAutoencoder(n_latent=latent, model="B", max_iterations=60)
    model.fit(hydrogen_like(np.linspace(0.1, 1.2, 6)))
    new = hydrogen_like(np.linspace(0.15, 1.15, 9))
    assert model.cost_ > 1 - 10**-3.5
    assert model.fidelities(new).min() > 1 - 10**-3.5


@pytest.mark.slow
def test_encode_and_decode():
    states = hydrogen_like(np.linspace(0.1, 1.2, 4))
    model = QuantumAutoencoder(n_latent=1, max_iterations=10).fit(states)
    compressed = model.encode(states)
    assert compressed.shape == (4, 2, 2)
    np.testing.assert_allclose(np.trace(compressed, axis1=1, axis2=2), 1, atol=1e-12)
    restored = model.decode(compressed)
    assert restored.shape == (4, 16, 16)
    fidelity = np.einsum("bi,bij,bj->b", states, restored, states).real
    np.testing.assert_allclose(fidelity, model.fidelities(states), atol=1e-12)


def test_full_fidelity_is_never_above_the_trash_fidelity():
    # Sec. II: C1 <= C2.
    states = random_states(5, 3, seed=5)
    model = QuantumAutoencoder(n_latent=1, max_iterations=5).fit(states)
    c2 = trash_fidelity(
        "pennylane", model.circuit_, model.params_, states, model.trash_
    )
    assert model.fidelities(states).mean() <= c2 + 1e-12
    assert model.cost_ == pytest.approx(c2)


def test_follows_the_scikit_learn_rules():
    model = QuantumAutoencoder(n_latent=2, model="A")
    assert clone(model).get_params() == model.get_params()


@pytest.mark.parametrize(
    ("settings", "states", "message"),
    [
        ({}, np.ones((2, 4)), "length 1"),
        ({}, np.eye(3), "power of 2"),
        ({}, np.eye(4)[0], "2-D"),
        ({"n_latent": 2}, np.eye(4), "n_latent"),
        ({"n_latent": 0}, np.eye(4), "n_latent"),
        ({"model": "C"}, np.eye(4), "model"),
    ],
)
def test_refuses_wrong_input(settings, states, message):
    with pytest.raises(ValueError, match=message):
        QuantumAutoencoder(**settings).fit(states)


def test_refuses_wrong_weights():
    circuit = autoencoder_circuit(2)
    params = np.zeros(circuit.n_params)
    with pytest.raises(ValueError, match="add up to 1"):
        trash_fidelity("pennylane", circuit, params, np.eye(4)[:2], [1], [1, 1])
    with pytest.raises(ValueError, match="one weight"):
        trash_fidelity("pennylane", circuit, params, np.eye(4)[:2], [1], [1])
