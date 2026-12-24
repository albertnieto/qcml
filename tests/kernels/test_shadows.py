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
"""Classical shadows and the shadow kernel."""

from __future__ import annotations

import numpy as np
import pennylane as qml
import pytest

from qcml.kernels import classical_shadows, shadow_gram, shadow_kernel

PAULIS = [
    np.array([[0, 1], [1, 0]]),
    np.array([[0, -1j], [1j, 0]]),
    np.diag([1, -1]),
]
# sigma = 3|s><s| - 1 = (1 + 3 (+-P)) / 2 for the six snapshot codes
SIGMA = [(np.eye(2) + 3 * sign * P) / 2 for P in PAULIS for sign in (1, -1)]


def _random_states(rng, n, qubits):
    states = rng.normal(size=(n, 2**qubits)) + 1j * rng.normal(size=(n, 2**qubits))
    return states / np.linalg.norm(states, axis=1, keepdims=True)


def test_shadows_reconstruct_the_state(rng):
    """The average snapshot is the density matrix (Huang et al., 2020)."""
    state = _random_states(rng, 1, 2)[0]
    shadows = classical_shadows(state, shots=200_000, seed=1)[0]
    codes, counts = np.unique(shadows, axis=0, return_counts=True)
    estimate = sum(
        count * np.kron(SIGMA[a], SIGMA[b])
        for (a, b), count in zip(codes, counts, strict=True)
    ) / len(shadows)
    np.testing.assert_allclose(estimate, np.outer(state, state.conj()), atol=0.03)


def _brute_force(A, B, gamma, tau, skip=False):
    total, pairs = 0.0, 0
    for t, a in enumerate(A):
        for u, b in enumerate(B):
            if skip and t == u:
                continue
            overlap = sum(
                np.trace(SIGMA[i] @ SIGMA[j]).real for i, j in zip(a, b, strict=True)
            )
            total += np.exp(gamma * overlap / len(a))
            pairs += 1
    return np.exp(tau * total / pairs)


@pytest.mark.parametrize("skip", [False, True])
def test_shadow_gram_matches_the_formula(rng, skip):
    S = classical_shadows(_random_states(rng, 3, 3), shots=5, seed=2)
    gamma, tau = 0.7, 1.3
    raw = np.array(
        [
            [_brute_force(a, b, gamma, tau, skip and i == j) for j, b in enumerate(S)]
            for i, a in enumerate(S)
        ]
    )
    norm = np.sqrt(np.diag(raw))
    got = shadow_gram(S, S, gamma, tau, exclude_self_pairs=skip)
    np.testing.assert_allclose(got, raw / np.outer(norm, norm))
    np.testing.assert_allclose(
        shadow_gram(S[:2], S[2:], gamma, tau, exclude_self_pairs=skip), got[:2, 2:]
    )


def test_shadow_gram_is_a_valid_kernel(rng):
    S = classical_shadows(_random_states(rng, 8, 2), shots=50)
    K = shadow_gram(S, S)
    np.testing.assert_array_equal(K, K.T)
    np.testing.assert_allclose(np.diag(K), 1.0)
    assert np.linalg.eigvalsh(K).min() > -1e-10
    assert K.min() >= 0
    assert K.max() <= 1 + 1e-12


def circuit(x, wires):
    qml.AngleEmbedding(x, wires=wires)
    qml.CNOT(wires=wires[:2])


def test_shadow_kernel_is_seeded_per_point(rng):
    X = rng.uniform(-3, 3, (5, 3))
    kernel = shadow_kernel(circuit, shots=50, seed=3)
    K = kernel.gram_matrix(X, X)
    np.testing.assert_allclose(kernel.gram_matrix(X[3:], X[:2]), K[3:, :2])
    assert float(kernel(X[0], X[1])) == pytest.approx(float(K[0, 1]))
    other = shadow_kernel(circuit, shots=50, seed=4).gram_matrix(X, X)
    assert np.abs(np.asarray(other - K)).max() > 1e-3


def test_shadow_validation(rng):
    S = classical_shadows(_random_states(rng, 2, 2), shots=3)
    for bad, message in (
        (lambda: classical_shadows([1.0, 1.0], 5), "norm"),
        (lambda: classical_shadows([1.0, 0.0, 0.0], 5), "length"),
        (lambda: classical_shadows([1.0, 0.0], 0), "shots"),
        (lambda: shadow_gram(S, S[:, :2]), "shape"),
        (lambda: shadow_gram(S + 6, S), "0 to 5"),
        (lambda: shadow_gram(S[:, :1], S[:, :1], exclude_self_pairs=True), "2 shots"),
    ):
        with pytest.raises(ValueError, match=message):
            bad()
