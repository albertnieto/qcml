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
"""The quantum datasets are checked against independent computations."""

from __future__ import annotations

import numpy as np
import pennylane as qml
import pytest

from qcml.data import (
    discrete_log_kernel,
    engineered_labels,
    generate_adhoc,
    generate_discrete_log,
    generate_engineered,
    generate_ising_phases,
)
from qcml.data.quantum import _haar_unitary, _havlicek_states
from qcml.kernels.analysis import geometric_difference, normalize_trace
from qcml.kernels.quantum_kernels import iqp_embedding_kernel


@pytest.mark.parametrize("n", [2, 3])
def test_adhoc_states_are_the_havlicek_feature_map(n):
    X = np.random.default_rng(0).uniform(0, 2 * np.pi, size=(5, n))
    states = _havlicek_states(X)
    ours = np.abs(states.conj() @ states.T) ** 2
    kernel = iqp_embedding_kernel.gram_matrix(X, X, repeats=2, feature_map="havlicek")
    np.testing.assert_allclose(ours, np.asarray(kernel), atol=1e-10)


@pytest.mark.parametrize(("n", "gap"), [(2, 0.3), (3, 0.2)])
def test_adhoc_labels_match_a_pennylane_circuit(n, gap):
    V = _haar_unitary(2**n, np.random.RandomState(1))
    X, y = generate_adhoc(12, n_features=n, gap=gap, random_state=0, unitary=V)
    assert y.sum() == 0
    assert X.min() >= 0
    assert X.max() <= 2 * np.pi

    observable = qml.PauliZ(0)
    for i in range(1, n):
        observable = observable @ qml.PauliZ(i)

    @qml.qnode(qml.device("default.qubit", wires=n))
    def circuit(x):
        for _ in range(2):
            for i in range(n):
                qml.Hadamard(i)
            for i in range(n):
                qml.RZ(-2 * x[i], wires=i)  # exp(i x_i Z_i)
            for i in range(n):
                for j in range(i + 1, n):
                    angle = -2 * (np.pi - x[i]) * (np.pi - x[j])
                    qml.IsingZZ(angle, wires=[i, j])
        qml.QubitUnitary(V, wires=range(n))
        return qml.expval(observable)

    m = np.array([float(circuit(x)) for x in X])
    np.testing.assert_array_equal(y, np.sign(m))
    assert np.abs(m).min() >= gap - 1e-9


def test_haar_unitary_is_unitary():
    V = _haar_unitary(8, np.random.RandomState(0))
    np.testing.assert_allclose(V.conj().T @ V, np.eye(8), atol=1e-12)


def _logs(p, g):
    return {pow(g, e, p): e for e in range(p - 1)}


def test_discrete_log_labels_and_kernel():
    p, g, s = 31, 3, 7
    X, y = generate_discrete_log(60, p=p, generator=g, s=s, random_state=0)
    assert X.shape == (60, 5)
    x = X @ [16, 8, 4, 2, 1]
    log = _logs(p, g)
    half = {(s + i) % (p - 1) for i in range((p - 1) // 2)}
    np.testing.assert_array_equal(y, [1 if log[v] in half else -1 for v in x])

    # the kernel is the overlap of the explicit state vectors
    k = 3
    states = np.zeros((len(x), p))
    for row, value in enumerate(x):
        for i in range(2**k):
            states[row, value * pow(g, i, p) % p] = 2 ** (-k / 2)
    K = discrete_log_kernel(X, X, p=p, generator=g, k=k)
    np.testing.assert_allclose(K, (states @ states.T) ** 2, atol=1e-12)
    assert np.linalg.eigvalsh(K).min() > -1e-10


def test_discrete_log_checks_its_input():
    with pytest.raises(ValueError, match="prime"):
        generate_discrete_log(5, p=15, generator=2)
    with pytest.raises(ValueError, match="not a generator"):
        generate_discrete_log(5, p=31, generator=2)  # 2^5 = 1 mod 31
    X, _ = generate_discrete_log(5, random_state=0)  # the default group is valid
    assert X.shape == (5, 13)


def test_engineered_labels_reach_the_geometric_difference():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(2, 30, 3))

    def rbf(Z):
        return np.exp(-((Z[:, None] - Z[None]) ** 2).sum(-1))

    K_C, K_Q = rbf(A), rbf(B)
    y, info = engineered_labels(K_C, K_Q, regularization=0.0)
    assert info["g"] == pytest.approx(geometric_difference(K_C, K_Q), rel=1e-6)
    t = info["targets"]
    s_q = t @ np.linalg.solve(normalize_trace(K_Q), t)
    s_c = t @ np.linalg.solve(normalize_trace(K_C), t)
    assert s_q == pytest.approx(1.0, rel=1e-5)
    assert s_c == pytest.approx(info["g"] ** 2, rel=1e-5)
    assert y.sum() == 0
    # the classical kernel with the smallest g is the one used
    _, both = engineered_labels([K_C, K_Q], K_Q, regularization=0.0)
    assert both["kernel"] == 1
    assert both["g"] == pytest.approx(1.0, rel=1e-5)


def test_generate_engineered():
    X, y = generate_engineered(40, random_state=0)
    assert X.shape == (40, 4)
    assert y.sum() == 0
    noisy = generate_engineered(40, label_noise=1.0, random_state=0)[1]
    assert not np.array_equal(noisy, y)


def test_ising_phases_match_a_direct_calculation():
    X, y = generate_ising_phases(300, n_spins=4, random_state=0)
    x_mean, zz = X[:, :4].mean(1), X[:, 4:].mean(1)
    # ordered: neighbours agree; disordered: spins follow the field
    assert zz[y == -1].mean() > 0.8 > 0.4 > zz[y == 1].mean()
    assert x_mean[y == 1].mean() > 0.8 > 0.5 > x_mean[y == -1].mean()
    assert 100 < (y == 1).sum() < 200


def test_ising_ground_state_matches_pennylane():
    X, _ = generate_ising_phases(1, n_spins=3, disorder=0.3, random_state=5)
    rng = np.random.RandomState(5)
    delta = 0.0
    while abs(delta) <= 0.2:
        log_J = 0.3 * rng.normal(size=3)
        log_h = 0.3 * rng.normal(size=3) + rng.uniform(-1.5, 1.5)
        delta = np.mean(log_h - log_J)
    bonds = [qml.PauliZ(i) @ qml.PauliZ((i + 1) % 3) for i in range(3)]
    fields = [qml.PauliX(i) for i in range(3)]
    H = qml.dot(list(-np.exp(log_J)) + list(-np.exp(log_h)), bonds + fields)
    ground = np.linalg.eigh(qml.matrix(H, wire_order=range(3)))[1][:, 0]
    expected = [
        np.real(ground.conj() @ qml.matrix(op, wire_order=range(3)) @ ground)
        for op in fields + bonds
    ]
    np.testing.assert_allclose(X[0], expected, atol=1e-10)
