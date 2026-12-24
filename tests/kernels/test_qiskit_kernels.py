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
"""Kernels of Qiskit circuits, compared with PennyLane and the built-in ones."""

from __future__ import annotations

import numpy as np
import pennylane as qml
import pytest

from qcml.kernels import (
    qiskit_fidelity_kernel,
    qiskit_projected_kernel,
    qiskit_states,
    quantum_kernels,
)
from qcml.kernels.custom import fidelity_kernel, projected_kernel
from qcml.models.classical import SVCCustom

qiskit = pytest.importorskip("qiskit")


def _circuit():
    """A two-layer circuit with 12 data angles and 2 trainable ones."""
    x = qiskit.circuit.ParameterVector("x", 12)  # x[10] must come after x[2]
    w = qiskit.circuit.ParameterVector("w", 2)
    qc = qiskit.QuantumCircuit(3)
    for i in range(12):
        qc.ry(x[i], i % 3)
        if i % 3 == 2:
            qc.cx(0, 1)
            qc.rz(x[i] * x[i - 1], 2)
            qc.cx(2, 0)
    qc.rx(w[0], 0)
    qc.crz(w[1], 0, 1)
    qc.ry(x[0], 1)
    return qc, x, w


def _same_in_pennylane(x, wires, params):
    for i in range(12):
        qml.RY(x[i], wires=i % 3)
        if i % 3 == 2:
            qml.CNOT(wires=[0, 1])
            qml.RZ(x[i] * x[i - 1], wires=2)
            qml.CNOT(wires=[2, 0])
    qml.RX(params[0], wires=0)
    qml.CRZ(params[1], wires=[0, 1])
    qml.RY(x[0], wires=1)


@pytest.fixture
def data(rng):
    return rng.uniform(-2, 2, (4, 12)), rng.uniform(-2, 2, (3, 12))


def test_fidelity_matches_pennylane(data):
    X, Y = data
    circuit, x, w = _circuit()
    weights = np.array([0.4, -1.1])
    got = qiskit_fidelity_kernel(circuit, data_parameters=x).gram_matrix(
        X, Y, params=weights
    )
    want = fidelity_kernel(_same_in_pennylane, n_qubits=3).gram_matrix(
        X, Y, params=weights
    )
    np.testing.assert_allclose(got, want, atol=1e-12)


def test_projected_matches_pennylane(data):
    X, Y = data
    circuit, x, _ = _circuit()
    weights = np.array([0.4, -1.1])
    for gamma in (None, 0.3):
        got = qiskit_projected_kernel(circuit, x, gamma=gamma).gram_matrix(
            X, Y, params=weights
        )
        want = projected_kernel(_same_in_pennylane, n_qubits=3, gamma=gamma)
        np.testing.assert_allclose(
            got, want.gram_matrix(X, Y, params=weights), atol=1e-12
        )


def test_library_map_matches_the_built_in_kernel(rng):
    X = rng.uniform(0, 3, (6, 3))
    circuit = qiskit.circuit.library.zz_feature_map(3, reps=2)
    kernel = qiskit_fidelity_kernel(circuit)
    np.testing.assert_allclose(
        kernel.gram_matrix(X, X),
        quantum_kernels.zz_feature_map_kernel.gram_matrix(X, X),
        atol=1e-10,
    )
    assert kernel(X[0], X[1]) == pytest.approx(kernel.gram_matrix(X, X)[0, 1])
    y = np.array([1, -1, 1, -1, 1, -1])
    assert SVCCustom(kernel=kernel).fit(X, y).predict(X).shape == (6,)


def test_qiskit_input_validation(data):
    X, _ = data
    circuit, x, _ = _circuit()
    other = qiskit.circuit.Parameter("other")
    for bad, message in (
        (lambda: qiskit_fidelity_kernel(qiskit.QuantumCircuit(1)), "free parameter"),
        (lambda: qiskit_fidelity_kernel(circuit, [other]), "Not parameters"),
        (lambda: qiskit_states(circuit, X[:, :5], x, [0, 0]), "shape"),
        (lambda: qiskit_states(circuit, X, x), "2 trainable"),
        (lambda: qiskit_projected_kernel(circuit, x)(X[0], X[1]), "gamma"),
    ):
        with pytest.raises(ValueError, match=message):
            bad()
