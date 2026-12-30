# Copyright 2026 Albert Nieto

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Circuits recorded once and then run on a backend (issue #28)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pennylane as qml
import pytest

import qcml.models as M
from qcml.backends import Backend, get_backend
from qcml.backends.pennylane_device import BackendDevice
from qcml.backends.recorded import model_qnode
from qcml.models import VanillaQNN
from qcml.models.quantum._base import QuantumClassifier
from qcml.utils.model import _PrecomputedProbabilitySVC

jax.config.update("jax_enable_x64", True)


class Mine(Backend):
    """A backend of a user's own: PennyLane's states under another name."""

    name = "mine"
    calls = 0

    def state(self, circuit, params=None):
        self.calls += 1
        return get_backend("pennylane").state(circuit, params)


def _both(fn, n_wires, params, x):
    """Value and gradient on a recorded circuit and on PennyLane itself."""
    results = []
    for device in (BackendDevice(Mine(), n_wires), qml.device("default.qubit")):
        node = model_qnode(device, interface="jax-jit")(fn)
        if isinstance(device, BackendDevice):
            assert node.recorded(params, x[0]) is True
        forward = jax.vmap(node, in_axes=(None, 0))

        def cost(p, forward=forward):
            out = forward(p, x)
            return jnp.sum(jnp.asarray(out) ** 2)

        results.append((cost(params), jax.grad(cost)(params)))
    return results


def _controlled(w, x):
    qml.RY(x[0], wires=0)
    qml.Hadamard(wires=1)
    qml.CRZ(w[0] * x[1], wires=[0, 1])
    qml.CRX(w[1], wires=[1, 0])
    qml.Rot(w[2], w[3], w[0], wires=1)
    return qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliX(1))


def _probabilities(w, x):
    qml.RX(x[0], wires=0)
    qml.RY(w[0], wires=1)
    qml.CNOT(wires=[0, 1])
    qml.RY(w[1] + x[1], wires=0)
    return qml.probs(wires=[1, 0])


def _projector(w, x):
    qml.RX(x[0], wires=0)
    qml.CRY(w[0], wires=[0, 1])
    qml.RY(w[1] + x[1], wires=2)
    qml.CNOT(wires=[2, 0])
    return (
        qml.expval(qml.Projector([1, 0], wires=[2, 1])),
        qml.expval(qml.PauliZ(1)),
    )


def test_the_mean_of_a_projector_is_recorded():
    """It is one probability. Through PennyLane, training on it took minutes."""
    node = model_qnode(BackendDevice(Mine(), 3), interface="jax-jit")(_projector)
    assert node.recorded(jnp.ones(4), jnp.ones(2))


@pytest.mark.parametrize("fn", [_controlled, _probabilities, _projector])
def test_values_and_gradients_match_pennylane(fn):
    rng = np.random.default_rng(0)
    w, x = jnp.asarray(rng.normal(size=4)), jnp.asarray(rng.normal(size=(3, 2)))
    (value, gradient), (expected, expected_gradient) = _both(fn, 3, w, x)
    np.testing.assert_allclose(value, expected, atol=1e-10)
    np.testing.assert_allclose(gradient, expected_gradient, atol=1e-10)


def test_a_gradient_for_the_data_is_an_error():
    node = model_qnode(BackendDevice(Mine(), 2), interface="jax-jit")(_probabilities)
    w, x = jnp.ones(4), jnp.ones(2)
    with pytest.raises(NotImplementedError, match="first argument"):
        jax.grad(lambda x: node(w, x)[0])(x)


def test_the_data_can_have_a_gradient_when_asked():
    w, x = jnp.asarray([0.3, 0.7]), jnp.asarray([0.2, 0.5])
    device = BackendDevice(Mine(), 2)
    node = model_qnode(device, data_gradient=True, interface="jax-jit")(_probabilities)
    plain = qml.QNode(_probabilities, qml.device("default.qubit"))
    np.testing.assert_allclose(
        jax.grad(lambda x: node(w, x)[0])(x),
        jax.grad(lambda x: plain(w, x)[0])(x),
        atol=1e-10,
    )


def test_a_circuit_that_cannot_be_recorded_runs_as_before():
    def embedded(w, x):
        qml.AmplitudeEmbedding(x, wires=[0, 1], normalize=True)
        qml.RY(w[0], wires=0)
        return qml.expval(qml.PauliZ(0))

    node = model_qnode(
        BackendDevice(Mine(), 2), interface="jax-jit", diff_method="parameter-shift"
    )(embedded)
    w, x = jnp.ones(1), jnp.asarray([1.0, 2.0, 3.0, 4.0])
    assert node.recorded(w, x) is False
    plain = qml.QNode(embedded, qml.device("default.qubit"))
    np.testing.assert_allclose(node(w, x), plain(w, x))
    np.testing.assert_allclose(jax.grad(node)(w, x), jax.grad(plain)(w, x))


def test_without_a_backend_it_is_a_qnode():
    node = model_qnode(qml.device("default.qubit"), interface="jax")(_probabilities)
    assert isinstance(node, qml.QNode)


def test_training_on_a_backend_gives_the_same_model(monkeypatch):
    rng = np.random.default_rng(0)
    X, y = rng.uniform(-1, 1, (12, 3)), np.tile([-1, 1], 6)
    settings = {"max_steps": 3, "batch_size": 4, "convergence_threshold": 0}
    expected = VanillaQNN(**settings).fit(X, y)

    def fail(*args, **kwargs):
        raise AssertionError("the circuit went through PennyLane's device")

    monkeypatch.setattr(BackendDevice, "execute", fail)
    mine = Mine()
    model = VanillaQNN(backend=mine, **settings).fit(X, y)
    assert mine.calls > 0
    np.testing.assert_allclose(
        model.params_["weights"], expected.params_["weights"], atol=1e-8
    )
    np.testing.assert_allclose(
        model.predict_proba(X), expected.predict_proba(X), atol=1e-8
    )


@pytest.mark.slow
@pytest.mark.parametrize("name", M.__all__)
def test_every_quantum_model_gives_the_same_results_on_a_backend(name, monkeypatch):
    if not issubclass(getattr(M, name), QuantumClassifier):
        pytest.skip("not a quantum model")
    if name == "QuantumKitchenSinks":
        pytest.skip("it samples, and each simulator draws its own samples")
    # The SVC of the kernel models stops early by default, and where it stops depends
    # on the last digit of the kernel. Here it calculates to the end.
    rough = _PrecomputedProbabilitySVC._svc
    monkeypatch.setattr(
        _PrecomputedProbabilitySVC,
        "_svc",
        lambda self: rough(self).set_params(tol=1e-9),
    )
    images = name in ("ConvolutionalNeuralNetwork", "WeiNet",
                      "QuanvolutionalNeuralNetwork")  # fmt: skip
    rng = np.random.default_rng(0)
    X, y = rng.uniform(-1, 1, (8, 16 if images else 3)), np.tile([-1, 1], 4)
    settings = {"max_steps": 2, "batch_size": 4, "convergence_threshold": 0}
    known = getattr(M, name)().get_params()
    settings = {k: v for k, v in settings.items() if k in known}
    expected = getattr(M, name)(**settings).fit(X, y).predict_proba(X)
    mine = Mine()
    model = getattr(M, name)(**settings, backend=mine) if "backend" in known else None
    if model is None:
        pytest.skip("the model takes no backend")
    np.testing.assert_allclose(model.fit(X, y).predict_proba(X), expected, atol=1e-5)
