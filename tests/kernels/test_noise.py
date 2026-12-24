# Copyright 2024 Albert Nieto

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Simulated measurement shots and hardware noise."""

from __future__ import annotations

import numpy as np
import pennylane as qml
import pytest

from qcml.kernels import (
    depolarize_kernel,
    fidelity_kernel,
    noisy_fidelity_kernel,
    sample_kernel,
)


def one_rotation(x, wires):
    qml.RY(x[0], wires=wires[0])


def entangling(x, wires):
    qml.IQPEmbedding(x, wires=wires, n_repeats=1)


def trainable(x, wires, params):
    qml.AngleEmbedding(x, wires=wires)
    qml.CNOT(wires=wires[:2])
    qml.RY(params[0], wires=wires[0])
    qml.AngleEmbedding(x, wires=wires, rotation="Z")


@pytest.mark.parametrize("error", [0.0, 0.05])
@pytest.mark.parametrize("readout", [0.0, 0.1])
def test_one_qubit_noise_closed_form(rng, error, readout):
    X, Y = rng.uniform(-3, 3, (4, 1)), rng.uniform(-3, 3, (3, 1))
    kernel = noisy_fidelity_kernel(
        one_rotation, single_qubit_error=error, readout_error=readout
    )
    # each of the two gates shrinks the Bloch vector by 1 - 4p/3
    z = (1 - 4 * error / 3) ** 2 * np.cos(X - Y.T)
    expected = 0.5 + 0.5 * (1 - 2 * readout) * z
    np.testing.assert_allclose(kernel.gram_matrix(X, Y), expected, atol=1e-12)
    assert float(kernel(X[0], Y[1])) == pytest.approx(expected[0, 1])


@pytest.mark.parametrize("circuit", [entangling, trainable])
def test_without_noise_it_is_the_fidelity_kernel(rng, circuit):
    X = rng.uniform(-1, 1, (4, 3))
    params = {"params": np.array([0.3])} if circuit is trainable else {}
    got = noisy_fidelity_kernel(circuit).gram_matrix(X, X, **params)
    want = fidelity_kernel(circuit).gram_matrix(X, X, **params)
    np.testing.assert_allclose(got, want, atol=1e-12)


def test_templates_are_split_into_noisy_gates(rng):
    """Noise must follow every gate inside a template, not the template once."""
    X = rng.uniform(-1, 1, (1, 2))

    def by_hand(x, wires):
        for w in wires:
            qml.Hadamard(wires=w)
            qml.RZ(x[w], wires=w)
        qml.MultiRZ(x[0] * x[1], wires=wires)

    noise = {"single_qubit_error": 0.02, "two_qubit_error": 0.1}
    got = noisy_fidelity_kernel(entangling, **noise).gram_matrix(X, X)
    want = noisy_fidelity_kernel(by_hand, **noise).gram_matrix(X, X)
    np.testing.assert_allclose(got, want, atol=1e-12)
    assert float(got[0, 0]) < 0.9
    with pytest.raises(ValueError, match="between 0 and 1"):
        noisy_fidelity_kernel(entangling, readout_error=1.5)


def test_sample_kernel():
    K = np.array([[1.0, 0.3, 0.8], [0.3, 1.0, 0.0], [0.8, 0.0, 1.0]])
    samples = np.array([sample_kernel(K, shots=100, seed=s) for s in range(2000)])
    np.testing.assert_allclose(samples.mean(axis=0), K, atol=0.005)
    np.testing.assert_allclose(samples.std(axis=0), np.sqrt(K * (1 - K) / 100), 0.05)
    assert (samples == samples.transpose(0, 2, 1)).all()
    assert (samples[:, [0, 1, 2], [0, 1, 2]] == 1).all()
    np.testing.assert_array_equal(sample_kernel(K, 100, 7), samples[7])
    assert sample_kernel(K[:2], shots=10).shape == (2, 3)
    for bad in (0, 2.5):
        with pytest.raises(ValueError, match="shots"):
            sample_kernel(K, shots=bad)
    with pytest.raises(ValueError, match="probabilities"):
        sample_kernel(2 * K, shots=10)


def test_depolarize_kernel_matches_a_density_matrix(rng):
    n, noise = 2, 0.3
    states = rng.normal(size=(2, 4)) + 1j * rng.normal(size=(2, 4))
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    a, b = states
    rho = (1 - noise) * np.outer(a, a.conj()) + noise * np.eye(4) / 4
    exact = np.abs(b.conj() @ a) ** 2
    got = depolarize_kernel([[exact]], noise, n)[0, 0]
    assert got == pytest.approx(float(np.real(b.conj() @ rho @ b)))
    for bad in ((-0.1, 2), (0.1, 0)):
        with pytest.raises(ValueError, match="noise|n_qubits"):
            depolarize_kernel([[0.5]], *bad)
