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

"""Chemistry, against Seeley et al. (arXiv:1208.5986) and exact matrices."""

import numpy as np
import pytest
from scipy.linalg import expm

from qcml.algorithms.chemistry import (
    _encoding,
    _ladders,
    _words,
    excitations,
    hartree_fock_circuit,
    hydrogen_integrals,
    molecular_hamiltonian,
    qubit_operator,
    uccsd_circuit,
)
from qcml.algorithms.vqe import vqe
from qcml.backends import get_backend
from qcml.operators import PauliSum

MAPPINGS = ("jordan_wigner", "parity", "bravyi_kitaev")
# Table III of the paper: H2 at 1.401 bohr.
R = 1.401


def dense(operator, n):
    """The matrix of a {(x, z): value} operator."""
    paulis = {
        "I": np.eye(2),
        "X": np.array([[0, 1], [1, 0]]),
        "Y": np.array([[0, -1j], [1j, 0]]),
        "Z": np.diag([1, -1]),
    }
    total = np.zeros((2**n, 2**n), dtype=complex)
    for word, value in _words(operator, n).items():
        matrix = np.eye(1)
        for letter in word:
            matrix = np.kron(matrix, paulis[letter])
        total += value * matrix
    return total


@pytest.fixture(scope="module")
def h2():
    return hydrogen_integrals([(0, 0, 0), (0, 0, R)])


@pytest.mark.parametrize("mapping", MAPPINGS)
@pytest.mark.parametrize("n", [1, 3, 5])
def test_fermion_rules(mapping, n):
    ladders = _ladders(n, mapping)
    a = [dense(pair[0], n) for pair in ladders]
    adag = [dense(pair[1], n) for pair in ladders]
    for i in range(n):
        np.testing.assert_allclose(adag[i], a[i].conj().T, atol=1e-12)
        for j in range(n):
            np.testing.assert_allclose(
                a[i] @ adag[j] + adag[j] @ a[i], (i == j) * np.eye(2**n), atol=1e-12
            )
            np.testing.assert_allclose(a[i] @ a[j] + a[j] @ a[i], 0, atol=1e-12)


@pytest.mark.parametrize("mapping", MAPPINGS)
def test_filled_orbitals_are_the_hartree_fock_state(mapping):
    # Creating three electrons on the empty state gives the circuit's state.
    n = 5
    state = np.zeros(2**n)
    state[0] = 1
    for j in (2, 1, 0):
        state = dense(_ladders(n, mapping)[j][1], n) @ state
    circuit = hartree_fock_circuit(3, n, mapping)
    np.testing.assert_allclose(
        state, get_backend("pennylane").state(circuit), atol=1e-12
    )


def test_bravyi_kitaev_matrix_of_the_paper():
    # beta_8 of Figure 2 (rows and columns here start at orbital 0).
    rows = [
        "10000000",
        "11000000",
        "00100000",
        "11110000",
        "00001000",
        "00001100",
        "00000010",
        "11111111",
    ]
    expected = np.array([[int(b) for b in row] for row in rows])
    np.testing.assert_array_equal(_encoding(8, "bravyi_kitaev"), expected)


def test_number_operator_of_equation_45():
    # a+_i a_i = (1 - Z on i and its flip set) / 2.
    flip_sets = {0: [0], 1: [0, 1], 2: [2], 3: [1, 2, 3]}
    for i, qubits in flip_sets.items():
        number = qubit_operator([(1.0, [(i, True), (i, False)])], 4, "bravyi_kitaev")
        word = "".join("Z" if q in qubits else "I" for q in range(4))
        assert dict(number) == {"IIII": 0.5, word: -0.5}


def test_integrals_of_table_3(h2):
    h, g = h2.one_body, h2.two_body
    found = [h[0, 0], h[1, 1], g[0, 0, 0, 0], g[1, 1, 1, 1], g[0, 0, 1, 1]]
    # h00, h22, h0110, h2332, h0220 of the paper.
    paper = [-1.252477, -0.475934, 0.674493, 0.697397, 0.663472]
    np.testing.assert_allclose(found, paper, atol=2e-5)
    assert abs(g[0, 1, 0, 1]) == pytest.approx(0.181287, abs=2e-5)
    assert abs(h[0, 1]) < 1e-10


def test_szabo_and_ostlund_values():
    # Modern Quantum Chemistry, H2 at 1.4 bohr: HF -1.1167, full CI -1.1373.
    h2 = hydrogen_integrals([(0, 0, 0), (0, 0, 1.4)])
    exact = molecular_hamiltonian(h2.one_body, h2.two_body, h2.nuclear_repulsion)
    assert h2.hartree_fock_energy == pytest.approx(-1.1167, abs=1e-4)
    assert exact.ground_energy() == pytest.approx(-1.1373, abs=1e-4)


def test_all_mappings_have_the_same_energies(h2):
    spectra = [
        np.linalg.eigvalsh(
            molecular_hamiltonian(h2.one_body, h2.two_body, mapping=m).matrix()
        )
        for m in MAPPINGS
    ]
    np.testing.assert_allclose(spectra[1], spectra[0], atol=1e-10)
    np.testing.assert_allclose(spectra[2], spectra[0], atol=1e-10)


@pytest.mark.parametrize("mapping", MAPPINGS)
def test_hartree_fock_energy_of_the_circuit(h2, mapping):
    operator = molecular_hamiltonian(
        h2.one_body, h2.two_body, h2.nuclear_repulsion, mapping
    )
    circuit = hartree_fock_circuit(2, 4, mapping)
    energy = get_backend("pennylane").expectation(circuit, operator)
    assert float(energy) == pytest.approx(h2.hartree_fock_energy, abs=1e-8)


@pytest.mark.parametrize("mapping", MAPPINGS)
def test_uccsd_is_the_product_of_exponentials(mapping):
    n, electrons = 4, 2
    circuit = uccsd_circuit(electrons, n, mapping)
    values = np.array([0.3, -0.7, 0.5])
    backend = get_backend("pennylane")
    state = np.asarray(backend.state(hartree_fock_circuit(electrons, n, mapping)))
    ladders = _ladders(n, mapping)
    for t, (old, new) in zip(values, excitations(electrons, n), strict=True):
        tau = np.eye(2**n)
        for j in new:
            tau = tau @ dense(ladders[j][1], n)
        for j in old:
            tau = tau @ dense(ladders[j][0], n)
        state = expm(t * (tau - tau.conj().T)) @ state
    np.testing.assert_allclose(backend.state(circuit, values), state, atol=1e-10)


def test_uccsd_reaches_the_exact_energy_of_h2(h2):
    operator = molecular_hamiltonian(h2.one_body, h2.two_body, h2.nuclear_repulsion)
    result = vqe(operator, uccsd_circuit(2, 4), initial_params=np.zeros(3))
    assert result.energy == pytest.approx(operator.ground_energy(), abs=1e-7)


def test_excitations_keep_the_spin():
    assert excitations(2, 4) == [((0,), (2,)), ((1,), (3,)), ((0, 1), (2, 3))]


def test_qubit_operator_adds_terms():
    hop = [(0.5, [(0, True), (1, False)]), (0.5, [(1, True), (0, False)])]
    assert isinstance(qubit_operator(hop, 2), PauliSum)
    assert sorted(qubit_operator(hop, 2)) == [("XX", 0.25), ("YY", 0.25)]


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: qubit_operator([(1, [(0, True)])], 2), "Hermitian"),
        (lambda: qubit_operator([(1, [(2, True)])], 2), "not in"),
        (lambda: qubit_operator([], 2, "other"), "unknown mapping"),
        (lambda: molecular_hamiltonian(np.eye(2), np.zeros(2)), "shapes"),
        (lambda: hydrogen_integrals([(0, 0, 0)]), "even number"),
        (lambda: hydrogen_integrals([(0, 0, 0), (0, 0, 0)]), "on top"),
        (lambda: hydrogen_integrals([0, 0, 0]), "points"),
        (lambda: hartree_fock_circuit(5, 4), "cannot put"),
    ],
)
def test_refuses_wrong_input(call, message):
    with pytest.raises(ValueError, match=message):
        call()
