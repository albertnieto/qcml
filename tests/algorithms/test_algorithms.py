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

"""VQE, QAOA and VQD against the exact answers from the full matrix."""

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from qcml.algorithms import hardware_efficient, qaoa, qaoa_circuit, vqd, vqe
from qcml.backends import get_backend
from qcml.circuits import Circuit, Parameter
from qcml.operators import PauliSum
from qcml.problems import heisenberg, maxcut, transverse_field_ising

TFIM = transverse_field_ising(3, field=0.7)


def test_hardware_efficient_is_a_backend_free_circuit():
    circuit = hardware_efficient(3, layers=2)
    assert circuit.n_qubits == 3
    assert circuit.n_params == 3 * 2 * 3
    assert {gate[0] for gate in circuit.gates} == {"ry", "rz", "cx"}
    assert hardware_efficient(1, layers=1, rotations=("ry",)).n_params == 2


@pytest.mark.parametrize("hamiltonian", [TFIM, heisenberg(3, field=0.3)])
def test_vqe_finds_the_ground_energy(hamiltonian):
    result = vqe(hamiltonian, hardware_efficient(3, layers=3), n_starts=4)
    assert result.energy == pytest.approx(hamiltonian.ground_energy(), abs=1e-5)
    assert result.converged
    b = get_backend("pennylane")
    assert float(b.expectation(result.circuit, hamiltonian)) == pytest.approx(
        result.energy
    )
    assert result.circuit.n_params == 0


def test_vqe_on_qiskit_and_with_other_optimizers():
    hamiltonian = transverse_field_ising(2)
    exact = hamiltonian.ground_energy()
    ansatz = hardware_efficient(2, layers=1, rotations=("ry",))
    for backend, method in [
        ("qiskit", "L-BFGS-B"),
        ("pennylane", "rotosolve"),
        ("pennylane", "gradient_descent"),
    ]:
        result = vqe(hamiltonian, ansatz, backend=backend, method=method, n_starts=3)
        assert result.energy == pytest.approx(exact, abs=1e-5), (backend, method)


def test_vqe_takes_a_start_point_and_a_list_of_terms():
    result = vqe(
        [("Z", 1.0)], Circuit(1, [("ry", (0,), Parameter(0))]), initial_params=[3.0]
    )
    assert result.energy == pytest.approx(-1)


def test_same_seed_same_result():
    ansatz = hardware_efficient(3, layers=1)
    a, b = (vqe(TFIM, ansatz, seed=5, n_starts=1) for _ in range(2))
    np.testing.assert_array_equal(a.params, b.params)


def test_vqe_warns_when_the_optimizer_does_not_finish():
    with pytest.warns(ConvergenceWarning):
        vqe(TFIM, hardware_efficient(3), max_iterations=1, n_starts=1)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"ansatz": hardware_efficient(2)}, "qubits"),
        ({"initial_params": [0.0]}, "initial_params"),
        ({"n_starts": 0}, "n_starts"),
    ],
)
def test_vqe_mistakes(kwargs, message):
    with pytest.raises(ValueError, match=message):
        vqe(TFIM, **kwargs)


def test_qaoa_circuit_is_the_textbook_one():
    cost = maxcut([(0, 1), (1, 2)])
    gammas, betas = [0.3, 0.8], [-0.5, 0.2]
    state = np.asarray(
        get_backend("pennylane").state(qaoa_circuit(cost, 2), gammas + betas)
    )
    X = np.array([[0, 1], [1, 0]])
    expected = np.full(8, 8**-0.5, dtype=complex)
    for gamma, beta in zip(gammas, betas, strict=True):
        expected = np.exp(-1j * gamma * cost.diagonal()) * expected
        one = np.cos(beta) * np.eye(2) - 1j * np.sin(beta) * X
        expected = np.kron(np.kron(one, one), one) @ expected
    # The constant part of the cost only changes the overall phase.
    assert abs(np.vdot(expected, state)) == pytest.approx(1)


def test_qaoa_solves_maxcut_on_a_square():
    cost = maxcut([(0, 1), (1, 2), (2, 3), (3, 0)])
    result = qaoa(cost, layers=2, n_starts=4)
    assert result.energy == pytest.approx(-4, abs=1e-4)
    assert result.best_cost == pytest.approx(-4)
    assert result.best_bits.tolist() in ([0, 1, 0, 1], [1, 0, 1, 0])
    assert result.probabilities.sum() == pytest.approx(1)


def test_qaoa_best_bits_respect_the_qubit_order():
    cost = PauliSum([("ZII", 1.0), ("IZI", -1.0), ("IIZ", -1.0)])
    result = qaoa(cost, layers=1)
    assert result.best_bits.tolist() == [1, 0, 0]


def test_qaoa_needs_a_diagonal_cost():
    with pytest.raises(ValueError, match="only I and Z"):
        qaoa(TFIM)
    with pytest.raises(ValueError, match="layers"):
        qaoa_circuit(maxcut([(0, 1)]), 0)


def test_vqd_finds_the_lowest_levels():
    hamiltonian = transverse_field_ising(2, field=0.7)
    result = vqd(hamiltonian, hardware_efficient(2, layers=2), k=4, n_starts=4)
    np.testing.assert_allclose(result.energies, hamiltonian.eigenvalues(), atol=1e-4)
    b = get_backend("pennylane")
    states = [np.asarray(b.state(c)) for c in result.circuits]
    overlaps = np.abs(np.array(states).conj() @ np.array(states).T)
    np.testing.assert_allclose(overlaps, np.eye(4), atol=1e-2)


def test_vqd_on_qiskit():
    hamiltonian = PauliSum([("Z", 1.0), ("X", 0.5)])
    ansatz = Circuit(1, [("ry", (0,), Parameter(0))])
    result = vqd(hamiltonian, ansatz, k=2, backend="qiskit")
    np.testing.assert_allclose(result.energies, hamiltonian.eigenvalues(), atol=1e-6)


@pytest.mark.parametrize("k", [0, 3])
def test_vqd_mistakes(k):
    with pytest.raises(ValueError, match="k must"):
        vqd(PauliSum([("Z", 1.0)]), k=k)


def test_import_loads_no_quantum_library():
    import subprocess
    import sys

    code = (
        "import sys, qcml.algorithms, qcml.problems, qcml.optim;"
        "print([m for m in ('pennylane', 'qiskit', 'torch') if m in sys.modules])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "[]", out.stdout + out.stderr


def test_qaoa_on_a_ring_reaches_the_value_from_theory():
    """p layers on an even ring longer than 2p+1 cut (2p+1)/(2p+2) of the edges."""
    ring = maxcut([(i, (i + 1) % 6) for i in range(6)])
    for layers in (1, 2):
        result = qaoa(ring, layers=layers, n_starts=4)
        ratio = (2 * layers + 1) / (2 * layers + 2)
        assert result.energy == pytest.approx(-6 * ratio, abs=1e-5)
