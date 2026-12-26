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
"""The PennyLane device that runs circuits on a qcml backend."""

from __future__ import annotations

import jax
import numpy as np
import pennylane as qml
import pytest

from qcml.backends.pennylane_device import BackendDevice, make_device, qnode_settings

jax.config.update("jax_enable_x64", True)


@pytest.fixture(
    scope="module", params=["pennylane", "qiskit", "cirq", "qutip", "qulacs"]
)
def backend(request):
    if request.param != "pennylane":
        pytest.importorskip(request.param)
    return request.param


def _gates(weights, x):
    qml.AmplitudeEmbedding(x, wires=[0, 1, 2], pad_with=0.0, normalize=True)
    qml.IQPEmbedding(x[:3], wires=[0, 1, 2])
    qml.StronglyEntanglingLayers(weights, wires=[0, 1, 2])
    qml.adjoint(qml.CRZ)(0.3, wires=[2, 0])
    qml.GlobalPhase(0.4)
    qml.PauliRot(0.7, "XY", wires=[1, 2])


MEASUREMENTS = {
    "pauli": lambda: qml.expval(qml.PauliZ(0) @ qml.PauliX(2)),
    "sum": lambda: qml.expval(0.5 * qml.PauliY(1) + 2.0 * qml.Identity(0)),
    "projector": lambda: qml.expval(qml.Projector(np.array([1, 0]), wires=[2, 0])),
    "probs": lambda: qml.probs(wires=[2, 0]),
    "state": qml.state,
}
WEIGHTS = np.random.default_rng(0).uniform(0, 6, (2, 3, 3))
X = np.array([0.3, -0.2, 0.5, 0.9, 0.1, -0.7])


def _circuit(device, measurement, **kwargs):
    @qml.qnode(device, **kwargs)
    def run(weights, x):
        _gates(weights, x)
        return MEASUREMENTS[measurement]()

    return run


@pytest.mark.parametrize("measurement", MEASUREMENTS)
def test_same_value_as_default_qubit(backend, measurement):
    want = _circuit(qml.device("default.qubit", wires=3), measurement)(WEIGHTS, X)
    got = _circuit(BackendDevice(backend, 3), measurement)(WEIGHTS, X)
    np.testing.assert_allclose(got, want, atol=1e-10)


@pytest.mark.parametrize("measurement", ["pauli", "projector"])
def test_parameter_shift_gradient(backend, measurement):
    weights = jax.numpy.asarray(WEIGHTS)
    settings = qnode_settings({"interface": "jax"}, backend)
    assert settings == {"interface": "jax-jit", "diff_method": "parameter-shift"}
    reference = _circuit(qml.device("default.qubit", wires=3), measurement)
    mine = _circuit(BackendDevice(backend, 3), measurement, **settings)
    np.testing.assert_allclose(
        jax.grad(mine)(weights, X), jax.grad(reference)(weights, X), atol=1e-8
    )


def test_shots_give_seeded_samples():
    def sample(seed):
        @qml.set_shots(20)
        @qml.qnode(make_device("default.qubit", 2, "pennylane", seed=seed))
        def run():
            qml.Hadamard(0)
            qml.CNOT([0, 1])
            return qml.sample(wires=[0, 1])

        return np.asarray(run())

    bits = sample(3)
    assert bits.shape == (20, 2)
    np.testing.assert_array_equal(bits[:, 0], bits[:, 1])
    np.testing.assert_array_equal(bits, sample(3))


def test_shots_without_sample_are_refused():
    @qml.set_shots(10)
    @qml.qnode(BackendDevice("pennylane", 1))
    def run():
        return qml.expval(qml.PauliZ(0))

    with pytest.raises(ValueError, match="shots"):
        run()


def test_no_backend_keeps_pennylane():
    assert make_device("default.qubit", 2).name == "default.qubit"
    settings = {"interface": "jax"}
    assert qnode_settings(settings) is settings
