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

"""State preparation circuits, against the states they must produce."""

from math import comb

import numpy as np
import pytest

from qcml.algorithms.state_preparation import (
    dicke_circuit,
    ghz_circuit,
    state_preparation_circuit,
    uniform_circuit,
    w_circuit,
)
from qcml.backends import get_backend
from qcml.circuits import Circuit


def state(circuit):
    return np.asarray(get_backend("pennylane").state(circuit))


def dicke(n, k):
    ones = np.array([i.bit_count() for i in range(2**n)])
    return (ones == k) / np.sqrt(comb(n, k))


@pytest.mark.parametrize("n", [1, 2, 5])
def test_ghz(n):
    expected = np.zeros(2**n)
    expected[[0, -1]] = 1 / np.sqrt(2)
    np.testing.assert_allclose(state(ghz_circuit(n)), expected, atol=1e-12)


@pytest.mark.parametrize("n", [1, 2, 3, 6])
def test_w(n):
    np.testing.assert_allclose(state(w_circuit(n)), dicke(n, 1), atol=1e-12)


@pytest.mark.parametrize("n", range(1, 7))
def test_dicke(n):
    for k in range(n + 1):
        np.testing.assert_allclose(state(dicke_circuit(n, k)), dicke(n, k), atol=1e-12)


@pytest.mark.parametrize(("n", "k"), [(4, 2), (5, 3), (4, 4), (6, 2)])
def test_dicke_unitary_of_definition_2(n, k):
    # U_{n,k} must build |D^n_l> from |0..0 1..1> (l ones) for every l <= k.
    unitary = dicke_circuit(n, k).gates[k:]
    for ones in range(k + 1):
        start = [("x", (q,)) for q in range(n - ones, n)]
        np.testing.assert_allclose(
            state(Circuit(n, [*start, *unitary])), dicke(n, ones), atol=1e-12
        )


def test_uniform_on_every_size():
    for n in range(1, 7):
        for m in range(1, 2**n + 1):
            expected = (np.arange(2**n) < m) / np.sqrt(m)
            np.testing.assert_allclose(
                state(uniform_circuit(m, n)), expected, atol=1e-12, err_msg=f"M={m}"
            )
    assert uniform_circuit(5).n_qubits == 3
    assert uniform_circuit(8).n_qubits == 3


@pytest.mark.parametrize("n", [1, 2, 3, 5])
def test_any_vector(n):
    rng = np.random.default_rng(n)
    for vector in (
        rng.normal(size=2**n) + 1j * rng.normal(size=2**n),
        rng.normal(size=2**n),
        np.eye(2**n)[-1] * 1j,
        np.where(np.arange(2**n) % 3 == 0, -2.0, 0.0),
    ):
        np.testing.assert_allclose(
            state(state_preparation_circuit(vector)),
            vector / np.linalg.norm(vector),
            atol=1e-12,
        )


@pytest.mark.parametrize("n", [2, 3, 4, 6])
def test_cnot_count_of_the_paper(n):
    # Half of the 2^(n+2) - 4n - 4 of Mottonen et al., from a basis state.
    rng = np.random.default_rng(0)
    vector = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    circuit = state_preparation_circuit(vector)
    assert sum(g[0] == "cx" for g in circuit.gates) == 2 ** (n + 1) - 2 * n - 2


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: ghz_circuit(0), "at least 1"),
        (lambda: dicke_circuit(3, 4), "from 0 to 3"),
        (lambda: uniform_circuit(0), "at least 1"),
        (lambda: uniform_circuit(5, 2), "do not fit"),
        (lambda: state_preparation_circuit([1, 0, 0]), "power of 2"),
        (lambda: state_preparation_circuit([0, 0]), "all zeros"),
        (lambda: state_preparation_circuit([1, np.nan]), "finite"),
    ],
)
def test_refuses_wrong_input(call, message):
    with pytest.raises(ValueError, match=message):
        call()
