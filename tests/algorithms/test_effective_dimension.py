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
"""Fisher information and effective dimension, against cases solved by hand."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pennylane as qml
import pytest

from qcml.algorithms.diagnostics import effective_dimension, fisher_information


def one_angle(theta, x):
    p = jnp.cos(theta[0] * x[0] / 2) ** 2
    return jnp.array([p, 1 - p])


def used_twice(theta, x):
    return one_angle(jnp.array([theta[0] + theta[1]]), x)


X = np.array([[0.5], [1.5]])


def test_fisher_information_of_one_angle():
    # for p = cos^2(theta x / 2) it is x^2, whatever theta is
    np.testing.assert_allclose(
        fisher_information(one_angle, [0.7], X), [[np.mean(X**2)]]
    )
    both = fisher_information(used_twice, [[0.1, 0.2], [1.0, 2.0]], X)
    np.testing.assert_allclose(both, np.full((2, 2, 2), np.mean(X**2)))


def test_effective_dimension_by_hand():
    sizes = [100, 10_000]
    kappa = np.array([n / (2 * np.pi * np.log(n)) for n in sizes])
    np.testing.assert_allclose(
        effective_dimension(one_angle, X, n_params=1, n_data=sizes),
        np.log1p(kappa) / np.log(kappa),
    )
    # one direction of two: its eigenvalue is the whole trace, 2
    np.testing.assert_allclose(
        effective_dimension(used_twice, X, n_params=2, n_data=sizes),
        np.log1p(2 * kappa) / np.log(kappa),
    )


def test_a_quantum_circuit():
    @qml.qnode(qml.device("default.qubit", wires=2), interface="jax")
    def circuit(theta, x):
        qml.AngleEmbedding(x, wires=[0, 1])
        qml.RY(theta[0], wires=0)
        qml.RY(theta[1], wires=1)
        qml.CNOT(wires=[0, 1])
        qml.RY(theta[2], wires=0)
        qml.RZ(theta[3], wires=0)  # just before measuring: it changes nothing
        return qml.probs(wires=[0, 1])

    inputs = np.random.default_rng(0).uniform(-1, 1, (20, 2))
    F = fisher_information(circuit, [0.3, 0.4, 0.5, 0.6], inputs)
    np.testing.assert_allclose(F[3], 0, atol=1e-12)
    np.testing.assert_allclose(F, F.T)
    d = effective_dimension(circuit, inputs, n_params=4, n_data=10_000)
    assert 1 < d < 3.5
    near = effective_dimension(
        circuit, inputs, params=[0.3, 0.4, 0.5, 0.6], n_data=10_000
    )
    assert 1 < near < 4


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({}, "n_params or params"),
        ({"n_params": 1, "gamma": 2}, "gamma"),
        ({"n_params": 1, "n_data": 5}, "too small"),
        ({"params": [[0.0]]}, "do not depend"),
    ],
)
def test_bad_arguments(settings, message):
    model = one_angle if message != "do not depend" else lambda t, x: jnp.ones(2) / 2
    with pytest.raises(ValueError, match=message):
        effective_dimension(model, X, **settings)
