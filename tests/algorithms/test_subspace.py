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

"""Subspace methods, against exact diagonalization."""

import numpy as np
import pytest

from qcml.algorithms.chemistry import (
    hartree_fock_circuit,
    hydrogen_integrals,
    molecular_hamiltonian,
)
from qcml.algorithms.state_preparation import state_preparation_circuit
from qcml.algorithms.subspace import (
    _apply_word,
    excitation_operators,
    krylov_overlap_circuit,
    qsci,
    quantum_krylov,
    solve_subspace,
    subspace_expansion,
)
from qcml.backends import get_backend
from qcml.circuits import Circuit
from qcml.operators import PauliSum


def chain(n_atoms, distance=1.4):
    mol = hydrogen_integrals([(0, 0, distance * k) for k in range(n_atoms)])
    return molecular_hamiltonian(mol.one_body, mol.two_body, mol.nuclear_repulsion)


@pytest.fixture(scope="module")
def h2():
    return chain(2)


def sector(operator, electrons):
    """Eigenvalues with this number of electrons (Jordan-Wigner)."""
    n = operator.n_qubits
    keep = [i for i in range(2**n) if i.bit_count() == electrons]
    return np.linalg.eigvalsh(operator.matrix()[np.ix_(keep, keep)])


@pytest.mark.parametrize("word", ["XYZ", "YIY", "IZX", "III"])
def test_applying_a_pauli_word(word):
    rng = np.random.default_rng(0)
    state = rng.normal(size=8) + 1j * rng.normal(size=8)
    expected = PauliSum([(word, 1.0)]).matrix() @ state
    np.testing.assert_allclose(_apply_word(word, state), expected)


def test_solve_drops_dependent_states():
    result = solve_subspace(
        [[1, 0, 1], [0, 2, 0], [1, 0, 1]], [[1, 0, 1], [0, 1, 0], [1, 0, 1]]
    )
    np.testing.assert_allclose(result.energies, [1, 2])
    c, s = result.coefficients, result.overlap
    np.testing.assert_allclose(c.conj().T @ s @ c, np.eye(2), atol=1e-12)


def test_figure_2_circuit_gives_the_overlap():
    backend = get_backend("pennylane")
    rng = np.random.default_rng(1)
    a, b = (
        state_preparation_circuit(rng.normal(size=4) + 1j * rng.normal(size=4))
        for _ in range(2)
    )
    circuit = krylov_overlap_circuit(a, b)
    x = backend.expectation(circuit, [("XII", 1.0)])
    y = backend.expectation(circuit, [("YII", 1.0)])
    expected = np.vdot(backend.state(a), backend.state(b))
    assert x + 1j * y == pytest.approx(expected, abs=1e-10)


def test_krylov_finds_the_ground_energy(h2):
    reference = hartree_fock_circuit(2, 4)
    result = quantum_krylov(h2, reference, n_steps=2, time_step=0.5)
    assert result.energies[0] == pytest.approx(h2.ground_energy(), abs=1e-9)


def test_krylov_is_never_below_the_truth_and_improves():
    h4 = chain(4)
    reference = hartree_fock_circuit(4, 8)
    energies = [
        quantum_krylov(h4, reference, n_steps=s, time_step=0.5).energies[0]
        for s in (0, 2, 5)
    ]
    exact = h4.ground_energy()
    assert energies[0] > energies[1] > energies[2] > exact - 1e-9
    assert energies[2] - exact < 2e-3


def test_krylov_with_trotter_steps_and_two_references(h2):
    references = [
        hartree_fock_circuit(2, 4),
        Circuit(4, [("x", (2,)), ("x", (3,))]),
    ]
    result = quantum_krylov(h2, references, 1, 0.5, trotter_steps=4)
    assert result.overlap.shape == (4, 4)
    assert result.energies[0] == pytest.approx(h2.ground_energy(), abs=1e-6)


def test_krylov_with_shots(h2):
    result = quantum_krylov(
        h2, hartree_fock_circuit(2, 4), 2, 1.0, shots=1_000_000, seed=3
    )
    assert result.energies[0] == pytest.approx(h2.ground_energy(), abs=0.01)


def test_linear_response_gives_the_excited_states_of_h2(h2):
    # Figure 4 of the paper: from the exact ground state, a+_i a_j reaches the
    # exact levels with two electrons.
    values, vectors = np.linalg.eigh(h2.matrix())
    two = [i for i in range(16) if values[i] == pytest.approx(values[0])]
    ground = state_preparation_circuit(vectors[:, two[0]])
    result = subspace_expansion(h2, ground, excitation_operators(4))
    exact = sector(h2, 2)
    assert result.energies[0] == pytest.approx(exact[0], abs=1e-8)
    for energy in result.energies:
        assert np.min(np.abs(exact - energy)) < 1e-7
    assert len(result.energies) >= len(np.unique(exact.round(6)))


@pytest.mark.parametrize("mapping", ["jordan_wigner", "bravyi_kitaev"])
def test_expansion_improves_on_hartree_fock(mapping):
    mol = hydrogen_integrals([(0, 0, 0), (0, 0, 1.4)])
    h = molecular_hamiltonian(
        mol.one_body, mol.two_body, mol.nuclear_repulsion, mapping
    )
    start = hartree_fock_circuit(2, 4, mapping)
    result = subspace_expansion(h, start, excitation_operators(4, mapping, level=2))
    assert result.energies[0] == pytest.approx(h.ground_energy(), abs=1e-8)


def test_expansion_elements_are_equation_7(h2):
    start = hartree_fock_circuit(2, 4)
    operators = [PauliSum([("IIII", 1.0)]), PauliSum([("XXII", 1.0), ("IZZI", 0.5)])]
    result = subspace_expansion(h2, start, operators)
    psi = get_backend("pennylane").state(start)
    kets = [o.matrix() @ psi for o in operators]
    h = np.array([[np.vdot(a, h2.matrix() @ b) for b in kets] for a in kets])
    s = np.array([[np.vdot(a, b) for b in kets] for a in kets])
    np.testing.assert_allclose(result.hamiltonian, h, atol=1e-10)
    np.testing.assert_allclose(result.overlap, s, atol=1e-10)


def test_expansion_with_shots(h2):
    result = subspace_expansion(
        h2, hartree_fock_circuit(2, 4), excitation_operators(4), shots=100_000
    )
    assert result.energies[0] == pytest.approx(-1.1167, abs=0.02)


def test_qsci_matches_the_exact_energy_with_all_configurations(h2):
    # Every configuration with two electrons and S_z = 0.
    everything = Circuit(4, [("h", (q,)) for q in range(4)])
    result = qsci(h2, everything, 16, n_electrons=2, spin=0)
    assert len(result.configurations) == 4
    assert result.energy == pytest.approx(h2.ground_energy(), abs=1e-10)


def test_qsci_matrix_and_bound():
    h4 = chain(4)
    rng = np.random.default_rng(0)
    trial = state_preparation_circuit(rng.normal(size=256))
    result = qsci(h4, trial, 20)
    keep = result.configurations
    values = np.linalg.eigvalsh(h4.matrix()[np.ix_(keep, keep)])
    assert result.energy == pytest.approx(values[0], abs=1e-10)
    # Eq. 6: an upper bound that improves with R.
    energies = [qsci(h4, trial, r).energy for r in (5, 50, 256)]
    assert energies[0] >= energies[1] >= energies[2]
    assert energies[2] == pytest.approx(h4.ground_energy(), abs=1e-8)


def test_qsci_takes_the_most_likely_states():
    trial = state_preparation_circuit(np.sqrt([0.1, 0.5, 0.15, 0.25]))
    h = PauliSum([("ZZ", 1.0), ("XI", 0.3)])
    assert qsci(h, trial, 3).configurations.tolist() == [1, 3, 2]
    assert len(qsci(h, Circuit(2, []), 3, shots=50).configurations) == 1


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda h: solve_subspace(np.eye(2), np.zeros((2, 2))), "no eigenvalue"),
        (lambda h: quantum_krylov(h, [], 1, 0.1), "reference"),
        (lambda h: quantum_krylov(h, Circuit(4, []), 1, 0), "time_step"),
        (lambda h: subspace_expansion(h, Circuit(4, []), []), "at least one"),
        (lambda h: subspace_expansion(h, Circuit(2, []), []), "4 qubits"),
        (lambda h: qsci(h, Circuit(4, []), 0), "at least 1"),
        (lambda h: qsci(h, Circuit(4, []), 2, n_electrons=2), "electrons"),
        (lambda h: excitation_operators(0), "n_orbitals"),
        (lambda h: krylov_overlap_circuit(Circuit(1, []), Circuit(2, [])), "same"),
    ],
)
def test_refuses_wrong_input(h2, call, message):
    with pytest.raises(ValueError, match=message):
        call(h2)
