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

"""Quantum reservoir, against Fujii and Nakajima, arXiv:1602.08159."""

import numpy as np
import pytest
from scipy.linalg import expm
from sklearn.base import clone

from qcml.algorithms.reservoir import QuantumReservoir, narma, nmse
from qcml.backends import get_backend
from qcml.circuits import Circuit

X = np.array([[0, 1], [1, 0]])
Z = np.diag([1, -1])


def on(qubit, matrix, n):
    return np.kron(np.kron(np.eye(2**qubit), matrix), np.eye(2 ** (n - qubit - 1)))


def paper_input(steps=5000):
    """The superimposed sine wave of Appendix A 2, in [0, 0.2]."""
    k = np.arange(steps)
    waves = [np.sin(2 * np.pi * f * k / 100) for f in (2.11, 3.73, 4.11)]
    return 0.1 * (np.prod(waves, axis=0) + 1)


def test_hamiltonian_is_equation_16():
    model = QuantumReservoir(n_qubits=3, coupling=2.0, field=0.7, random_state=1)
    rng = np.random.default_rng(1)
    expected = sum(0.7 * on(q, Z, 3) for q in range(3))
    for i in range(3):
        for j in range(i + 1, 3):
            expected = expected + rng.uniform(-1, 1) * on(i, X, 3) @ on(j, X, 3)
    np.testing.assert_allclose(model.hamiltonian(), expected, atol=1e-12)


def test_signals_match_a_circuit_with_reset():
    model = QuantumReservoir(n_qubits=3, virtual_nodes=2, tau=1.3)
    inputs = [0.2, 0.9, 0.4]
    step = expm(-1j * model.hamiltonian() * 1.3 / 2)
    backend = get_backend("pennylane")
    signals = model.signals(inputs)
    gates = []
    for k, value in enumerate(inputs):
        gates += [("reset", (0,)), ("ry", (0,), 2 * np.arcsin(np.sqrt(value)))]
        for v in range(2):
            gates.append(("unitary", (0, 1, 2), step))
            rho = backend.density_matrix(Circuit(3, gates))
            expected = [(np.trace(rho @ on(q, Z, 3)).real + 1) / 2 for q in range(3)]
            np.testing.assert_allclose(signals[k, 3 * v : 3 * v + 3], expected)


def test_narma_is_equations_17_and_18():
    s = np.random.default_rng(0).uniform(0, 0.2, 30)
    two, five = [0.0], [0.0]
    for k in range(30):
        before = two[k - 1] if k else 0
        two.append(0.4 * two[k] + 0.4 * two[k] * before + 0.6 * s[k] ** 3 + 0.1)
        past = sum(five[k - j] for j in range(5) if k - j >= 0)
        delayed = s[k - 4] if k >= 4 else 0
        five.append(0.3 * five[k] + 0.05 * five[k] * past + 1.5 * delayed * s[k] + 0.1)
    np.testing.assert_allclose(narma(s, 2), two[1:])
    np.testing.assert_allclose(narma(s, 5), five[1:])


@pytest.mark.parametrize(
    ("order", "value"), [(2, 1.7e-5), (5, 3.0e-3), (10, 2.6e-3), (20, 2.3e-3)]
)
def test_data_and_error_measure_of_table_1(order, value):
    # The paper's straight-line fit has no randomness: the same data and the
    # same error measure give its numbers.
    s = paper_input()
    target = narma(s, order)
    line = np.stack([np.ones_like(s), s], axis=1)
    weights = np.linalg.lstsq(line[1000:4000], target[1000:4000], rcond=None)[0]
    assert nmse(target[4000:], line[4000:] @ weights) == pytest.approx(value, rel=0.05)


def test_reservoir_reaches_the_errors_of_table_1():
    # NARMA10, 6 qubits, V = 5: the paper reports 3.0e-5 for its random couplings.
    s = paper_input()
    target = narma(s, 10)
    model = QuantumReservoir(virtual_nodes=5).fit(s[:4000] / 0.2, target[:4000])
    error = nmse(target[4000:], model.predict(s / 0.2)[4000:])
    assert error < 1.5e-4  # the straight line: 2.6e-3


def test_remembers_as_in_figure_5():
    # Short-term memory task: 5 qubits, V = 5, inputs 0 or 1. Five steps back
    # the capacity is still high.
    s = np.random.default_rng(0).integers(0, 2, 3000).astype(float)
    target = np.roll(s, 5)
    model = QuantumReservoir(n_qubits=5, virtual_nodes=5, washout=500)
    prediction = model.fit(s[:2000], target[:2000]).predict(s)
    assert np.corrcoef(prediction[2000:], target[2000:])[0, 1] ** 2 > 0.8


def test_several_targets_at_once():
    s = np.random.default_rng(1).uniform(0, 1, 120)
    targets = np.stack([s, 1 - s], axis=1)
    model = QuantumReservoir(n_qubits=2, virtual_nodes=3, washout=20)
    assert model.fit(s, targets).predict(s).shape == (120, 2)
    assert model.score(s, targets) > 0.9


def test_follows_the_scikit_learn_rules():
    model = QuantumReservoir(n_qubits=3, tau=2.0)
    assert clone(model).get_params() == model.get_params()


@pytest.mark.parametrize(
    ("settings", "inputs", "message"),
    [
        ({}, [0.5, 1.5], r"\[0, 1\]"),
        ({}, [[0.5]], "1-D"),
        ({"n_qubits": 0}, [0.5], "n_qubits"),
        ({"virtual_nodes": 0}, [0.5], "virtual_nodes"),
        ({"washout": 2}, [0.5, 0.5], "washout"),
    ],
)
def test_refuses_wrong_input(settings, inputs, message):
    with pytest.raises(ValueError, match=message):
        QuantumReservoir(**settings).fit(inputs, np.zeros(len(inputs)))


def test_refuses_a_series_that_grows_without_bound():
    with pytest.raises(ValueError, match="diverges"):
        narma(np.ones(200), 10)
    with pytest.raises(ValueError, match="order"):
        narma([0.1], 1)
