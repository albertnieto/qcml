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
"""Data encodings and their derivatives."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pennylane as qml
import pytest

from qcml.backends import get_backend
from qcml.encoding import (
    AngleEncoding,
    ChebyshevEncoding,
    Encoding,
    HardwareEfficientEncoding,
    IQPEncoding,
)
from qcml.hardware import HardwareBackend, SimulatedDevice
from qcml.kernels import quantum_kernels
from qcml.models import QuantumKernelRidge, QuantumNeuralNetworkRegressor, SVCCustom


class Mixed(Encoding):
    """Uses the other rotations, with angles that are not linear in x."""

    def __repr__(self):  # a test name with a memory address differs between processes
        return "Mixed()"

    def gates(self, x):
        return [
            ("h", (0,)),
            ("rx", (0,), jnp.sin(x[0])),
            ("ry", (1,), x[1] ** 2),
            ("rxx", (0, 1), x[0] * x[1]),
            ("ryy", (0, 1), 0.3),
            ("pauli_rot", (0, 1), x[0] - x[1], "XY"),
            ("cz", (0, 1)),
            ("rz", (1,), jnp.exp(x[0])),
        ]


ENCODINGS = [
    AngleEncoding(),
    AngleEncoding("X", n_qubits=3, layers=2),
    ChebyshevEncoding(n_qubits=3),
    IQPEncoding(layers=2),
    HardwareEfficientEncoding(),
    Mixed(),
]
jax.config.update("jax_enable_x64", True)  # the values are compared to 1e-12

X = np.array([[0.3, -0.5], [0.7, 0.2], [-0.1, 0.9]])
OBSERVABLE = [("Z", 1.0), ("X", 0.5)]


def _observable(encoding):
    n = encoding.n_qubits(2)
    return [(word + "I" * (n - 1), c) for word, c in OBSERVABLE]


def _numeric(f, x, step=1e-5):
    return np.stack(
        [(f(x + step * e) - f(x - step * e)) / (2 * step) for e in np.eye(len(x))]
    )


@pytest.mark.parametrize("encoding", ENCODINGS, ids=repr)
def test_derivatives_match_small_differences(encoding):
    x, y = X[0], X[1]
    backend = get_backend()
    np.testing.assert_allclose(
        encoding.state_derivative(x),
        _numeric(lambda z: backend.state(encoding.circuit(z)), x),
        atol=1e-8,
    )
    observable = _observable(encoding)
    np.testing.assert_allclose(
        encoding.expectation_derivative(x, observable),
        _numeric(lambda z: encoding.expectation(z, observable), x),
        atol=1e-8,
    )
    np.testing.assert_allclose(
        encoding.kernel_derivative([x], [y])[0, 0],
        _numeric(lambda z: encoding(z, y), x),
        atol=1e-8,
    )


@pytest.mark.parametrize("encoding", ENCODINGS, ids=repr)
def test_apply_gives_the_same_state_in_pennylane(encoding):
    n = encoding.n_qubits(2)

    @qml.qnode(qml.device("default.qubit", wires=n), interface="jax")
    def state(x):
        encoding.apply(x)
        return qml.state()

    np.testing.assert_allclose(
        jax.jit(state)(jnp.asarray(X[0])),
        get_backend().state(encoding.circuit(X[0])),
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("encoding", "kernel"),
    [
        (AngleEncoding(), quantum_kernels.angle_embedding_kernel),
        (IQPEncoding(), quantum_kernels.iqp_embedding_kernel),
    ],
    ids=["angle", "iqp"],
)
def test_same_values_as_the_built_in_kernels(encoding, kernel):
    np.testing.assert_allclose(
        encoding.gram_matrix(X, X), kernel.gram_matrix(X, X), atol=1e-10
    )


def test_kernel_models_take_an_encoding():
    y = np.array([0, 1, 0])
    for model in (
        SVCCustom(kernel=AngleEncoding()),
        QuantumKernelRidge(kernel=HardwareEfficientEncoding()),
    ):
        assert model.fit(X, y).predict(X).shape == (3,)


def test_an_encoding_kernel_on_a_device():
    encoding = IQPEncoding()
    backend = HardwareBackend(SimulatedDevice(), shots=20_000, max_total_shots=10**9)
    np.testing.assert_allclose(
        encoding.gram_matrix(X, X, backend=backend),
        encoding.gram_matrix(X, X),
        atol=0.02,
    )


@pytest.mark.slow
def test_the_neural_network_takes_an_encoding():
    x = np.linspace(-0.9, 0.9, 20).reshape(-1, 1)
    y = 4 * x[:, 0] ** 3 - 3 * x[:, 0]
    model = QuantumNeuralNetworkRegressor(
        encoding=ChebyshevEncoding(n_qubits=3),
        n_layers=2,
        max_steps=150,
        convergence_interval=None,
    ).fit(x, y)
    assert model.score(x, y) > 0.9


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: AngleEncoding(n_qubits=1).circuit([1, 2]), "at least 2 qubits"),
        (lambda: AngleEncoding("W"), "rotation"),
        (lambda: IQPEncoding(layers=0), "at least 1"),
        (lambda: ChebyshevEncoding().circuit([2.0]), "not defined"),
        (lambda: ChebyshevEncoding().state_derivative([1.0]), "derivative"),
        (lambda: AngleEncoding().gram_matrix([[1.0]], [[1.0, 2.0]]), "features"),
    ],
)
def test_what_an_encoding_refuses(call, message):
    with pytest.raises(ValueError, match=message):
        call()


@pytest.mark.parametrize("encoding", ENCODINGS, ids=repr)
def test_slopes_of_the_angles_match_jax(encoding):
    """The encodings of qcml find them without JAX, encodings of users with it."""

    class Own(type(encoding)):
        def gates(self, x):
            return super().gates(x)

    own = Own.__new__(Own)
    vars(own).update(vars(encoding))
    for x in X:
        np.testing.assert_allclose(encoding.angles(x), own.angles(x), atol=1e-15)
        np.testing.assert_allclose(
            encoding.angle_jacobian(x), own.angle_jacobian(x), rtol=1e-14
        )


@pytest.mark.parametrize("edge", [1.0, -1.0])
def test_no_slope_where_arccos_ends(edge):
    with pytest.raises(ValueError, match="no derivative"):
        ChebyshevEncoding().angle_jacobian([edge])
    assert np.isfinite(
        ChebyshevEncoding().angle_jacobian([np.nextafter(edge, 0)])
    ).all()
