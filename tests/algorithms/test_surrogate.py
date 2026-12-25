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

"""Classical surrogates, against arXiv:2206.11740 and arXiv:2210.13200."""

import numpy as np
import pytest
from sklearn.base import clone

from qcml.algorithms.surrogate import (
    FourierSurrogate,
    RandomFourierSurrogate,
    circuit_frequencies,
    fourier_surrogate,
)
from qcml.backends import get_backend
from qcml.circuits import Circuit, Parameter

OBSERVABLE = [("ZI", 1.0), ("XX", 0.5)]


def reuploading(layers, seed=0, scale=1.0):
    """Eq. 2: trainable blocks between ``rx(x_i)`` encodings, weights fixed."""
    rng = np.random.default_rng(seed)

    def block():
        gates = [("ry", (q,), float(rng.uniform(0, 6))) for q in range(2)]
        gates += [("cx", (0, 1))]
        return gates + [("rz", (q,), float(rng.uniform(0, 6))) for q in range(2)]

    gates = block()
    for _ in range(layers):
        gates += [("rx", (q,), Parameter(q, scale)) for q in range(2)] + block()
    return Circuit(2, gates)


def model(circuit, X):
    return np.asarray(get_backend("pennylane").expectation(circuit, OBSERVABLE, X))


def points(n, seed=1):
    return np.random.default_rng(seed).uniform(0, 2 * np.pi, (n, 2))


def test_frequencies_of_a_circuit():
    assert circuit_frequencies(reuploading(3)) == (3, 3)
    assert circuit_frequencies(reuploading(2, scale=-2.0)) == (4, 4)


@pytest.mark.parametrize("layers", [1, 2, 3])
def test_surrogate_reproduces_the_quantum_model(layers):
    circuit = reuploading(layers)
    surrogate = fourier_surrogate(circuit, OBSERVABLE)
    X = points(50)
    np.testing.assert_allclose(surrogate.predict(X), model(circuit, X), atol=1e-10)


def test_coefficients_are_those_of_equation_4():
    # <Z> after rx(x) is cos(x); after ry(x) then measuring X it is sin(x).
    cosine = fourier_surrogate(Circuit(1, [("rx", (0,), Parameter(0))]), [("Z", 1.0)])
    np.testing.assert_allclose(cosine.frequencies_, [[0], [1]])
    np.testing.assert_allclose(cosine.coef_cos_, [0, 1], atol=1e-12)
    np.testing.assert_allclose(cosine.coef_sin_, [0, 0], atol=1e-12)


def test_surrogate_from_shots_is_close():
    circuit = reuploading(1)
    surrogate = fourier_surrogate(circuit, OBSERVABLE, shots=20000, seed=3)
    X = points(30)
    assert np.abs(surrogate.predict(X) - model(circuit, X)).max() < 0.05


def test_surrogate_trained_on_data():
    circuit = reuploading(2)
    X = points(200)
    surrogate = FourierSurrogate((2, 2), ridge=0).fit(X, model(circuit, X))
    test = points(40, seed=7)
    np.testing.assert_allclose(surrogate.predict(test), model(circuit, test), atol=1e-8)


@pytest.mark.parametrize("sampling", ["distinct", "tree", "grid"])
def test_random_features_learn_the_model(sampling):
    circuit = reuploading(2)
    X, test = points(200), points(40, seed=7)
    surrogate = RandomFourierSurrogate(
        (2, 2), n_frequencies=200, sampling=sampling, ridge=1e-8
    ).fit(X, model(circuit, X))
    np.testing.assert_allclose(surrogate.predict(test), model(circuit, test), atol=1e-5)


def test_all_distinct_frequencies_give_the_full_set():
    X = points(100)
    y = np.cos(X[:, 0] - 2 * X[:, 1])
    surrogate = RandomFourierSurrogate((2, 2), n_frequencies=1000).fit(X, y)
    # (5 * 5 - 1) / 2 frequencies up to sign, and the constant one
    assert len(surrogate.frequencies_) == 13
    assert len({tuple(f) for f in surrogate.frequencies_}) == 13


def test_tree_sampling_prefers_redundant_frequencies():
    # One rx gate per path gives differences -1, 0, 0, +1: with 4 gates the
    # frequency 4 has chance 1/256, frequency 0 has 70/256 (Algorithm 2).
    X = np.linspace(0, 6, 20)[:, None]
    surrogate = RandomFourierSurrogate(
        (4,), n_frequencies=20000, sampling="tree", ridge=1.0
    ).fit(X, np.cos(X[:, 0]))
    share = np.bincount(np.abs(surrogate.frequencies_[:, 0]).astype(int)) / 20000
    np.testing.assert_allclose(share, np.array([70, 112, 56, 16, 2]) / 256, atol=0.01)


def test_follows_the_scikit_learn_rules():
    surrogate = RandomFourierSurrogate((2,), n_frequencies=3)
    assert clone(surrogate).get_params() == surrogate.get_params()


@pytest.mark.parametrize(
    ("circuit", "message"),
    [
        (Circuit(1, [("rx", (0,), Parameter(0, 0.5))]), "whole number"),
        (Circuit(2, [("crz", (0, 1), Parameter(0))]), "rotation"),
        (Circuit(1, []), "no parameter"),
        (Circuit(1, [("rx", (0,), Parameter(1))]), "not used"),
    ],
)
def test_refuses_circuits_that_are_not_periodic_series(circuit, message):
    with pytest.raises(ValueError, match=message):
        circuit_frequencies(circuit)


@pytest.mark.parametrize(
    ("surrogate", "X", "message"),
    [
        (FourierSurrogate((1,)), points(4), "features"),
        (FourierSurrogate((-1, 1)), points(4), "frequencies"),
        (FourierSurrogate((1000, 1000)), points(4), "too many"),
        (RandomFourierSurrogate((1, 1), sampling="best"), points(4), "sampling"),
        (RandomFourierSurrogate((1, 1), n_frequencies=0), points(4), "n_frequencies"),
    ],
)
def test_refuses_wrong_input(surrogate, X, message):
    with pytest.raises(ValueError, match=message):
        surrogate.fit(X, np.zeros(len(X)))


def test_more_frequencies_than_points_gives_the_same_ridge_fit():
    rng = np.random.default_rng(0)
    X, y = points(10), rng.normal(size=10)
    surrogate = FourierSurrogate((3, 3), ridge=0.1).fit(X, y)
    angles = X @ surrogate.frequencies_.T
    A = np.hstack([np.cos(angles), np.sin(angles)])
    expected = np.linalg.solve(A.T @ A + 0.1 * np.eye(A.shape[1]), A.T @ y)
    weights = np.concatenate([surrogate.coef_cos_, surrogate.coef_sin_])
    np.testing.assert_allclose(weights, expected, atol=1e-10)
