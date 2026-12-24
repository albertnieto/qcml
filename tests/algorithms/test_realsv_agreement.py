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

"""qcml and realsv implement the same algorithms; they must agree.

Runs only where realsv is installed. realsv writes qubit 0 as the rightmost
letter, so a qcml word used unchanged as a realsv label describes the same matrix
and the same order of basis states.
"""

import numpy as np
import pytest

from qcml.algorithms import qaoa_circuit, vqd, vqe
from qcml.backends import get_backend
from qcml.circuits import Circuit, Parameter
from qcml.problems import maxcut

pytest.importorskip("realsv.algorithms.vqd")

from realsv.algorithms.vqd import run_vqd
from realsv.algorithms.vqe import minimize_energy
from realsv.observables import SparsePauliOp
from realsv.qaoa.simulate import qaoa_state

TERMS = [("ZI", 1.0), ("IZ", 0.4), ("XX", 0.5)]
# Two states, |00> and |11>, are all that exp(-i t XY / 2) reaches from |00>.
ANSATZ = Circuit(2, [("pauli_rot", (0, 1), Parameter(0), "XY")])


def realsv_problem():
    hamiltonian = SparsePauliOp([(word, c) for word, c in TERMS], n_qubits=2)
    generators = list(SparsePauliOp([("XY", 1.0)], n_qubits=2).terms)
    reference = np.array([1, 0, 0, 0], dtype=np.complex128)
    return hamiltonian, reference, generators


def test_vqe_energies_agree():
    ours = vqe(TERMS, ANSATZ, n_starts=3)
    theirs = minimize_energy(*realsv_problem(), initial_params=np.array([0.1]))
    assert ours.energy == pytest.approx(theirs.energy, abs=1e-8)


def test_vqd_energies_agree():
    ours = vqd(TERMS, ANSATZ, k=2)
    theirs = run_vqd(*realsv_problem(), n_states=2)
    np.testing.assert_allclose(ours.energies, theirs.energies, atol=1e-6)


def test_qaoa_states_agree():
    cost = maxcut([(0, 1), (1, 2, 0.7), (2, 3), (0, 3, 1.3), (0, 2)])
    gammas, betas = [0.4, -0.9], [0.3, 0.7]
    ours = np.asarray(
        get_backend("pennylane").state(qaoa_circuit(cost, 2), gammas + betas)
    )
    theirs = qaoa_state(cost.diagonal(), gammas, betas, symmetry="none")
    # qcml leaves out the constant part of the cost: only the overall phase differs.
    assert abs(np.vdot(theirs, ours)) == pytest.approx(1, abs=1e-10)
    np.testing.assert_allclose(np.abs(ours), np.abs(theirs), atol=1e-10)
