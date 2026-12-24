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

"""ADAPT-VQE, SSVQE and variational time evolution against exact answers."""

import numpy as np
import pytest
from scipy.linalg import expm
from sklearn.exceptions import ConvergenceWarning

from qcml.algorithms import (
    adapt_vqe,
    hardware_efficient,
    qubit_pool,
    ssvqe,
    variational_imaginary_time,
    variational_real_time,
)
from qcml.backends import get_backend
from qcml.circuits import Circuit, Parameter
from qcml.noise import NoiseModel
from qcml.operators import PauliSum
from qcml.problems import transverse_field_ising

H = PauliSum([("ZI", 1.0), ("IZ", 0.4), ("XX", 0.5)])


def backend():
    return get_backend("pennylane")


def test_qubit_pool():
    pool = qubit_pool(2)
    assert set(pool) == {"YI", "IY", "XY", "YX", "ZY", "YZ"}
    # every operator has an odd number of Y, so it keeps real states real
    assert all(word.count("Y") % 2 == 1 for word in qubit_pool(3))


def test_adapt_vqe_grows_until_the_exact_energy():
    hamiltonian = transverse_field_ising(3)
    result = adapt_vqe(hamiltonian)
    assert result.converged
    assert result.energy == pytest.approx(hamiltonian.ground_energy(), abs=1e-4)
    n = len(result.operators)
    assert (len(result.params), len(result.gradients)) == (n, n + 1)
    # each added operator lowered the energy
    assert np.all(np.diff(result.energies) < 1e-9)
    state = backend().state(result.circuit)
    np.testing.assert_allclose(
        backend().expectation(result.circuit, hamiltonian), result.energy, atol=1e-9
    )
    assert np.linalg.norm(state) == pytest.approx(1)


def test_adapt_vqe_with_a_start_circuit_and_its_limit():
    start = Circuit(3, [("x", (0,))])
    hamiltonian = transverse_field_ising(3)
    with pytest.warns(ConvergenceWarning, match="max_operators"):
        result = adapt_vqe(hamiltonian, initial=start, max_operators=1)
    assert not result.converged
    assert result.circuit.gates[0] == ("x", (0,))
    assert len(result.operators) == 1
    with pytest.raises(ValueError, match="pool"):
        adapt_vqe(H, pool=["Y"])
    with pytest.raises(ValueError, match="parameter"):
        adapt_vqe(H, initial=Circuit(2, [("rx", (0,), Parameter(0))]))


def test_ssvqe_finds_several_levels_at_once():
    result = ssvqe(H, hardware_efficient(2, layers=2), k=3, n_starts=4)
    np.testing.assert_allclose(result.energies, H.eigenvalues()[:3], atol=1e-5)
    states = np.array([backend().state(c) for c in result.circuits])
    np.testing.assert_allclose(states.conj() @ states.T, np.eye(3), atol=1e-8)


@pytest.mark.slow
def test_ssvqe_with_noise():
    noisy = ssvqe(H, k=2, noise=NoiseModel(depolarizing=0.001), n_starts=2)
    np.testing.assert_allclose(noisy.energies, H.eigenvalues()[:2], atol=0.05)


def test_ssvqe_mistakes():
    with pytest.raises(ValueError, match="weights"):
        ssvqe(H, k=2, weights=[1.0, 2.0])
    with pytest.raises(ValueError, match="k must"):
        ssvqe(H, k=5)


def test_imaginary_time_follows_the_exact_decay():
    # From |+>, exp(-tau Z) stays on the circle that ry describes.
    ansatz = Circuit(1, [("ry", (0,), Parameter(0))])
    result = variational_imaginary_time(
        [("Z", 1.0)], ansatz, [np.pi / 2], time=1.5, steps=30
    )
    exact = expm(-1.5 * np.diag([1.0, -1.0])) @ np.ones(2)
    exact /= np.linalg.norm(exact)
    state = backend().state(result.circuit)
    np.testing.assert_allclose(state, exact, atol=1e-5)
    assert result.times[-1] == pytest.approx(1.5)
    assert result.params.shape == (31, 1)
    assert np.all(np.diff(result.energies) < 0)


def test_real_time_follows_the_schroedinger_equation():
    ansatz = Circuit(
        1,
        [
            ("rz", (0,), Parameter(0)),
            ("ry", (0,), Parameter(1)),
            ("rz", (0,), Parameter(2)),
        ],
    )
    hamiltonian = PauliSum([("X", 0.7), ("Z", 0.4)])
    start = [0.3, 0.8, -0.2]
    result = variational_real_time(hamiltonian, ansatz, start, time=1.0, steps=50)
    exact = expm(-1j * hamiltonian.matrix()) @ backend().state(ansatz, start)
    # equal up to a global phase
    assert abs(np.vdot(exact, backend().state(result.circuit))) == pytest.approx(
        1, abs=1e-6
    )
    np.testing.assert_allclose(result.energies, result.energies[0], atol=1e-6)


def test_real_time_on_two_qubits():
    ansatz = hardware_efficient(2, layers=3)
    start = np.linspace(0.1, 1.5, ansatz.n_params)
    result = variational_real_time(H, ansatz, start, time=0.5, steps=25)
    exact = expm(-0.5j * H.matrix()) @ backend().state(ansatz, start)
    assert abs(np.vdot(exact, backend().state(result.circuit))) > 0.9999


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"steps": 0}, "steps"),
        ({"initial_params": [1.0, 2.0]}, "parameters"),
    ],
)
def test_time_evolution_mistakes(kwargs, message):
    ansatz = Circuit(1, [("ry", (0,), Parameter(0))])
    args = {"initial_params": [0.1], "time": 1.0, "steps": 2} | kwargs
    with pytest.raises(ValueError, match=message):
        variational_imaginary_time([("Z", 1.0)], ansatz, **args)


@pytest.mark.parametrize(
    "terms",
    [
        [("Y", 1.0), ("Z", 0.5)],
        [("XY", 0.7), ("ZI", 0.4), ("IZ", -0.3), ("XX", 0.5)],
    ],
)
def test_adapt_default_pool_handles_complex_hamiltonians(terms):
    hamiltonian = PauliSum(terms)
    n = hamiltonian.n_qubits
    # A tilted start: from all zeros the method can stop at a higher level.
    start = Circuit(n, [("ry", (q,), 0.7) for q in range(n)])
    result = adapt_vqe(hamiltonian, initial=start)
    assert result.energy == pytest.approx(hamiltonian.ground_energy(), abs=1e-5)
