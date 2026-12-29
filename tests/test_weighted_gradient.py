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

"""``Backend.weighted_gradient``: gradients of many weighted results at once."""

import numpy as np
import pytest

from qcml.backends import get_backend
from qcml.backends.pennylane_device import BackendDevice
from qcml.circuits import Circuit, Parameter

MEASURED = [
    ("expectation", [("ZIX", 0.7), ("IYI", -0.4)]),
    ("probabilities", [2, 0]),
]


def _circuit():
    """Shared, scaled and shifted parameters, also on a controlled gate."""
    gates = [
        ("h", (0,)),
        ("ry", (0,), Parameter(0)),
        ("cu", (0, 1), Parameter(1, 0.5), 0.3, Parameter(0, -1.0, 0.2)),
        ("pauli_rot", (0, 1, 2), Parameter(2, 2.0), "XYZ"),
        ("rx", (2,), Parameter(1)),
        ("ry", (1,), 0.4),
    ]
    return Circuit(3, gates)


def _weighted(backend, circuit, params, weights):
    value = weights[0] * backend.expectation(circuit, MEASURED[0][1], params)
    return value + weights[1:] @ backend.probabilities(circuit, params, qubits=[2, 0])


def test_matches_small_differences():
    backend, circuit = get_backend("pennylane"), _circuit()
    rng = np.random.default_rng(0)
    params, weights = rng.uniform(-3, 3, (4, 3)), rng.normal(size=(4, 5))
    found = backend.weighted_gradient(circuit, params, MEASURED, weights)
    expected = np.zeros((4, 3))
    for row in range(4):
        for i in range(3):
            step = np.eye(3)[i] * 1e-5
            up = _weighted(backend, circuit, params[row] + step, weights[row])
            down = _weighted(backend, circuit, params[row] - step, weights[row])
            expected[row, i] = (up - down) / 2e-5
    np.testing.assert_allclose(found, expected, atol=1e-7)


def test_only_the_wanted_parameters_are_computed():
    backend, circuit = get_backend("pennylane"), _circuit()
    params, weights = np.ones((2, 3)), np.ones((2, 5))
    everything = backend.weighted_gradient(circuit, params, MEASURED, weights)
    some = backend.weighted_gradient(circuit, params, MEASURED, weights, wanted=[1])
    np.testing.assert_allclose(some[:, 1], everything[:, 1], atol=1e-12)
    assert not some[:, [0, 2]].any()


def test_no_parameters_and_no_rows():
    backend = get_backend("pennylane")
    fixed = Circuit(3, [("h", (0,))])
    empty = backend.weighted_gradient(fixed, np.ones((2, 0)), MEASURED, np.ones((2, 5)))
    assert empty.shape == (2, 0)
    none = backend.weighted_gradient(
        _circuit(), np.ones((0, 3)), MEASURED, np.ones((0, 5))
    )
    assert none.shape == (0, 3)


@pytest.mark.parametrize(
    ("params", "weights", "measured", "message"),
    [
        (np.ones(3), np.ones((1, 5)), MEASURED, "one row"),
        (np.ones((2, 3)), np.ones((2, 4)), MEASURED, "weights"),
        (np.ones((2, 3)), np.ones((2, 1)), [("state", None)], "measured"),
    ],
)
def test_wrong_input_is_an_error(params, weights, measured, message):
    with pytest.raises(ValueError, match=message):
        get_backend("pennylane").weighted_gradient(
            _circuit(), params, measured, weights
        )


def test_a_parameter_inside_an_if_block_is_an_error():
    circuit = Circuit(
        2,
        [
            ("h", (0,)),
            ("measure", (0,), 0),
            ("if", (), ("bit", 0), (("rx", (1,), Parameter(0)),), ()),
        ],
    )
    with pytest.raises(ValueError, match="if or while"):
        get_backend("pennylane").weighted_gradient(
            circuit, np.ones((1, 1)), [("probabilities", [1])], np.ones((1, 2))
        )


def test_training_uses_the_gradient_of_the_backend(monkeypatch):
    import jax
    import pennylane as qml

    from qcml.backends.recorded import model_qnode

    backend = get_backend("pennylane")
    calls = []
    original = type(backend).weighted_gradient

    def counted(self, circuit, params, measured, weights, wanted=None):
        calls.append(np.shape(params))
        return original(self, circuit, params, measured, weights, wanted)

    monkeypatch.setattr(type(backend), "weighted_gradient", counted)

    @model_qnode(BackendDevice(backend, wires=1))
    def circuit(angle):
        qml.RY(angle, wires=0)
        return qml.expval(qml.PauliZ(0))

    slope = jax.grad(circuit)(0.3)
    assert float(slope) == pytest.approx(-np.sin(0.3), abs=1e-6)
    assert calls == [(1, 1)]
