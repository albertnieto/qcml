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
"""Fourier spectrum and Lie algebra, against known results."""

from __future__ import annotations

import numpy as np
import pytest

from qcml.algorithms import hardware_efficient
from qcml.algorithms.spectrum import (
    fourier_coefficients,
    frequencies,
    lie_algebra_dimension,
)
from qcml.backends import get_backend
from qcml.circuits import Circuit, Parameter


def _reuploading(layers: int) -> Circuit:
    """Parameter 0 is the data; the others are trainable."""
    gates, index = [], 1
    for _ in range(layers):
        gates += [("ry", (0,), Parameter(index)), ("rz", (0,), Parameter(index + 1))]
        gates += [("rx", (0,), Parameter(0))]
        index += 2
    gates += [("ry", (0,), Parameter(index)), ("rz", (0,), Parameter(index + 1))]
    return Circuit(1, gates)


@pytest.mark.parametrize("layers", [1, 2, 3])
def test_a_circuit_has_exactly_the_predicted_frequencies(layers):
    circuit = _reuploading(layers)
    (found,) = frequencies(circuit, [0])
    np.testing.assert_allclose(found, np.arange(-layers, layers + 1))
    weights = np.random.default_rng(0).uniform(0, 6, circuit.n_params - 1)

    def f(x):
        params = np.concatenate([x, weights])
        return float(get_backend().expectation(circuit, [("Z", 1.0)], params))

    degree = layers + 2  # two frequencies more than possible
    c = fourier_coefficients(f, 1, degree)
    np.testing.assert_allclose(c[layers + 1 : -layers], 0, atol=1e-12)
    assert abs(c[layers]) > 1e-4  # the highest one is there
    x = 0.7
    waves = sum(c[k] * np.exp(1j * k * x) for k in range(-degree, degree + 1))
    assert f(np.array([x])) == pytest.approx(waves.real)


def test_frequencies_add_up_with_scales():
    circuit = Circuit(
        2,
        [
            ("ry", (0,), Parameter(0, scale=3.0)),
            ("crz", (0, 1), Parameter(1)),
            ("p", (1,), Parameter(0)),
        ],
    )
    data, other = frequencies(circuit, [0, 1])
    assert data.tolist() == [-4, -3, -2, -1, 0, 1, 2, 3, 4]
    assert other.tolist() == [-1, -0.5, 0, 0.5, 1]


def test_two_inputs():
    c = fourier_coefficients(lambda x: np.cos(x[0] - 2 * x[1]), 2, 2)
    assert c[1, -2] == pytest.approx(0.5)
    assert c[-1, 2] == pytest.approx(0.5)
    assert np.abs(c).sum() == pytest.approx(1)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_the_ising_chain_algebra_is_so_2n(n):
    def word(letters, at):
        return "I" * at + letters + "I" * (n - at - len(letters))

    words = [word("X", q) for q in range(n)] + [word("ZZ", q) for q in range(n - 1)]
    assert lie_algebra_dimension(words) == n * (2 * n - 1)
    # the same from a circuit
    gates = [("rx", (q,), Parameter(q)) for q in range(n)]
    gates += [("rzz", (q, q + 1), Parameter(n + q)) for q in range(n - 1)]
    assert lie_algebra_dimension(Circuit(n, gates)) == n * (2 * n - 1)


@pytest.mark.parametrize("n", [2, 3])
def test_a_hardware_efficient_ansatz_reaches_everything(n):
    assert lie_algebra_dimension(hardware_efficient(n, layers=3)) == 4**n - 1


def test_fixed_gates_move_the_generators():
    # ry alone on two qubits: two commuting directions
    ry = [("ry", (0,), Parameter(0)), ("ry", (1,), Parameter(1))]
    assert lie_algebra_dimension(Circuit(2, ry)) == 2
    # with a cx in between, the later rotations point elsewhere
    moved = Circuit(2, [*ry, ("cx", (0, 1)), ("ry", (0,), Parameter(2))])
    assert lie_algebra_dimension(moved) > 2


def test_limit_and_nothing_to_train():
    assert lie_algebra_dimension(["XI", "ZI", "IX", "IZ", "ZZ"], max_dimension=5) == 5
    assert lie_algebra_dimension(Circuit(1, [("h", (0,))])) == 0


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: lie_algebra_dimension(["X" * 7]), "at most"),
        (lambda: lie_algebra_dimension(["X", "XX"]), "one size"),
        (lambda: frequencies(_reuploading(1), [9]), "no parameter"),
        (lambda: fourier_coefficients(lambda x: 0.0, 9, 9), "too many"),
    ],
)
def test_what_is_refused(call, message):
    with pytest.raises(ValueError, match=message):
        call()
