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
"""Molecule integrals (against PySCF values) and qubit tapering."""

from __future__ import annotations

import numpy as np
import pytest

from qcml.algorithms.chemistry import hydrogen_integrals, molecular_hamiltonian
from qcml.algorithms.integrals import molecule_integrals
from qcml.algorithms.tapering import symmetries, taper
from qcml.operators import PauliSum

H2 = [("H", (0, 0, 0)), ("H", (0, 0, 1.4))]
LIH = [("Li", (0, 0, 0)), ("H", (0.3, -0.2, 3.0))]
WATER = [("O", (0, 0, 0)), ("H", (0, 1.43, 1.1)), ("H", (0, -1.43, 1.1))]
BEH2 = [("Be", (0, 0, 0)), ("H", (0, 0, 2.5)), ("H", (0, 0, -2.5))]
N2 = [("N", (0, 0, 0)), ("N", (0, 0, 2.07))]

# RHF/STO-3G energies from PySCF 2.x for the same positions (in bohr)
REFERENCE = [
    (H2, -1.11671433),
    (LIH, -7.86189865),
    (WATER, -74.96244165),
    (BEH2, -15.56049974),
]


@pytest.mark.parametrize(
    ("atoms", "energy"), REFERENCE, ids=["H2", "LiH", "H2O", "BeH2"]
)
def test_hartree_fock_energies(atoms, energy):
    got = molecule_integrals(atoms).hartree_fock_energy
    assert got == pytest.approx(energy, abs=1e-6)


def test_the_start_guess_does_not_trap_nitrogen():
    # from the core Hamiltonian alone the iteration ends 0.7 hartree higher
    energy = molecule_integrals(N2).hartree_fock_energy
    assert energy == pytest.approx(-107.4935, abs=1e-2)


def test_agrees_with_the_hydrogen_code():
    old = hydrogen_integrals([(0, 0, 0), (0, 0, 1.4)])
    new = molecule_integrals(H2)
    assert new.hartree_fock_energy == pytest.approx(old.hartree_fock_energy)
    a = molecular_hamiltonian(old.one_body, old.two_body, old.nuclear_repulsion)
    b = molecular_hamiltonian(new.one_body, new.two_body, new.nuclear_repulsion)
    np.testing.assert_allclose(a.eigenvalues(), b.eigenvalues(), atol=1e-7)


def test_active_space_of_water():
    # CASCI(4 electrons, 3 orbitals) from PySCF: -74.96675375
    got = molecule_integrals(WATER, active_electrons=4, active_orbitals=3)
    h = molecular_hamiltonian(got.one_body, got.two_body, got.nuclear_repulsion)
    matrix = h.matrix()
    four = np.flatnonzero([bin(i).count("1") == 4 for i in range(len(matrix))])
    lowest = np.linalg.eigvalsh(matrix[np.ix_(four, four)])[0]
    assert lowest == pytest.approx(-74.96675375, abs=1e-6)


def test_another_basis_with_d_functions():
    pytest.importorskip("basis_set_exchange")
    # RHF/6-31G** (cartesian d) from PySCF
    got = molecule_integrals(H2, basis="6-31g**").hartree_fock_energy
    assert got == pytest.approx(-1.13128435, abs=1e-6)


@pytest.mark.parametrize("mapping", ["jordan_wigner", "parity", "bravyi_kitaev"])
def test_tapering_keeps_the_energies(mapping):
    m = molecule_integrals(LIH, active_electrons=2, active_orbitals=3)
    full = molecular_hamiltonian(
        m.one_body, m.two_body, m.nuclear_repulsion, mapping=mapping
    )
    small = taper(full)  # tries every sector
    assert small.hamiltonian.n_qubits <= full.n_qubits - 2
    assert small.hamiltonian.ground_energy() == pytest.approx(full.ground_energy())
    # the sectors together have all the levels of the full problem
    levels = [
        taper(
            full, sector=[1 - 2 * ((i >> k) & 1) for k in range(len(small.sector))]
        ).hamiltonian.eigenvalues()
        for i in range(2 ** len(small.sector))
    ]
    np.testing.assert_allclose(
        np.sort(np.concatenate(levels)), full.eigenvalues(), atol=1e-8
    )


def test_tapered_states_and_observables():
    m = molecule_integrals(H2)
    full = molecular_hamiltonian(m.one_body, m.two_body, m.nuclear_repulsion)
    small = taper(full, occupied=[0, 1])
    # the Hartree-Fock state has the Hartree-Fock energy in both forms
    bits = small.bits("1100")
    matrix = small.hamiltonian.matrix()
    energy = matrix[int(bits, 2), int(bits, 2)].real
    assert energy == pytest.approx(m.hartree_fock_energy, abs=1e-8)
    number = PauliSum(
        [("IIII", 2.0)] + [("I" * q + "Z" + "I" * (3 - q), -0.5) for q in range(4)]
    )
    np.testing.assert_allclose(small.operator(number).eigenvalues(), [2, 2])
    with pytest.raises(ValueError, match="sector"):
        small.bits("1000")


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: molecule_integrals([("Xx", (0, 0, 0))]), "unknown"),
        (lambda: molecule_integrals([("H", (0, 0, 0))]), "even"),
        (lambda: molecule_integrals(H2 + H2), "on top"),
        (lambda: molecule_integrals(LIH, active_electrons=3), "cannot keep"),
        (lambda: molecule_integrals(LIH, active_orbitals=99), "do not fit"),
        (
            lambda: taper(
                PauliSum([("XI", 1.0), ("ZI", 1.0), ("IX", 1.0), ("IZ", 1.0)])
            ),
            "no Z symmetry",
        ),
        (lambda: taper(PauliSum([("ZZ", 1.0)])), "diagonal"),
    ],
)
def test_what_is_refused(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_symmetry_words_commute():
    h = PauliSum([("XXI", 1.0), ("ZZI", 0.5), ("IIX", 1.0)])
    assert symmetries(h) == ["ZZI"]
