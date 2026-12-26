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

"""Algorithms with noise and finite shots; shadows, mitigation and tomography."""

import numpy as np
import pytest

from qcml.algorithms import hardware_efficient, qaoa, vqd, vqe
from qcml.backends import get_backend
from qcml.circuits import Circuit, Parameter
from qcml.kernels import classical_shadows as kernel_shadows
from qcml.mitigation import correct_readout, fold, zero_noise_extrapolation
from qcml.noise import NoiseModel
from qcml.operators import PauliSum
from qcml.problems import maxcut
from qcml.shadows import (
    classical_shadows,
    estimate_observable,
    estimate_pauli,
    reduced_density_matrix,
)
from qcml.tomography import fidelity, state_tomography

H = PauliSum([("ZI", 1.0), ("IZ", 0.4), ("XX", 0.5)])
ANSATZ = hardware_efficient(2, layers=1, rotations=("ry",))
BELL = Circuit(2, [("h", (0,)), ("cx", (0, 1))])


def backend():
    return get_backend("pennylane")


def test_noisy_vqe_reports_the_noisy_energy():
    noise = NoiseModel(depolarizing=0.02)
    result = vqe(H, ANSATZ, noise=noise, n_starts=2)
    assert result.energy > H.ground_energy() + 0.01  # noise costs energy
    assert result.energy == pytest.approx(
        float(backend().expectation(result.circuit, H, noise=noise))
    )


def test_vqe_with_finite_shots():
    result = vqe(H, ANSATZ, shots=4000, n_starts=2, max_iterations=300)
    true_energy = float(backend().expectation(result.circuit, H))
    assert true_energy == pytest.approx(H.ground_energy(), abs=0.05)
    assert result.energy == pytest.approx(true_energy, abs=0.08)


def test_qaoa_with_noise_and_shots():
    cost = maxcut([(0, 1), (1, 2), (2, 3), (3, 0)])
    clean = qaoa(cost, layers=1, n_starts=2)
    noisy = qaoa(cost, layers=1, n_starts=2, noise=NoiseModel(depolarizing=0.05))
    assert noisy.energy > clean.energy
    assert noisy.best_cost == -4.0
    shots = qaoa(cost, layers=1, n_starts=2, cost_shots=500)
    assert shots.energy == pytest.approx(clean.energy, abs=0.3)


@pytest.mark.parametrize(
    "kwargs",
    [{"noise": NoiseModel(depolarizing=0.002)}, {"shots": 3000, "n_starts": 2}],
)
def test_vqd_with_noise_or_shots(kwargs):
    result = vqd(H, hardware_efficient(2, layers=1), k=2, **kwargs)
    np.testing.assert_allclose(result.energies, H.eigenvalues()[:2], atol=0.12)


def test_vqd_with_shots_needs_an_invertible_ansatz():
    ansatz = Circuit(1, [("amplitudes", (0,), [1, 0]), ("ry", (0,), Parameter(0))])
    with pytest.raises(ValueError, match="inverse"):
        vqd([("Z", 1.0)], ansatz, shots=10)


def test_shadows_are_the_ones_of_the_kernels():
    state = backend().state(BELL)
    np.testing.assert_array_equal(
        classical_shadows(state, 50, seed=3), kernel_shadows(state, 50, seed=3)
    )


def test_shadow_estimates():
    state = backend().state(BELL)
    shadows = classical_shadows(state, 60_000, seed=0)[0]
    for word, value in [("ZZ", 1), ("XX", 1), ("YY", -1), ("ZI", 0), ("II", 1)]:
        assert estimate_pauli(shadows, word) == pytest.approx(value, abs=0.05), word
    assert estimate_pauli(shadows, "ZZ", blocks=10) == pytest.approx(1, abs=0.07)
    assert estimate_observable(shadows, [("ZZ", 2.0), ("XX", 3.0)]) == pytest.approx(
        5, abs=0.2
    )
    one = reduced_density_matrix(shadows, [1])
    np.testing.assert_allclose(one, np.eye(2) / 2, atol=0.02)
    both = reduced_density_matrix(shadows, [1, 0])
    np.testing.assert_allclose(both, np.outer(state, np.conj(state)), atol=0.05)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda s: estimate_pauli(s, "Z"), "length"),
        (lambda s: estimate_pauli(s, "ZZ", blocks=0), "blocks"),
        (lambda s: reduced_density_matrix(s, [2]), "qubits"),
    ],
)
def test_shadow_mistakes(call, message):
    shadows = classical_shadows(backend().state(BELL), 5)[0]
    with pytest.raises(ValueError, match=message):
        call(shadows)


def test_folding_keeps_the_state():
    circuit = hardware_efficient(3, layers=1).bind(np.arange(12) / 7)
    folded = fold(circuit, 3)
    names = [gate[0] for gate in folded.gates]
    assert names.count("barrier") == 2  # between U, U^-1 and U
    assert len(folded.gates) - 2 == 3 * len(circuit.gates)
    np.testing.assert_allclose(
        backend().state(folded), backend().state(circuit), atol=1e-10
    )
    for bad in (0, 2, 1.5):
        with pytest.raises(ValueError, match="odd"):
            fold(circuit, bad)


@pytest.mark.parametrize("method", ["richardson", "linear"])
def test_zero_noise_extrapolation_gets_closer(method):
    circuit = BELL
    noise = NoiseModel(depolarizing=0.02)
    observable = [("ZZ", 1.0)]

    def run(c):
        return float(backend().expectation(c, observable, noise=noise))

    noisy = run(circuit)
    better = zero_noise_extrapolation(run, circuit, scales=(1, 3, 5), method=method)
    # The polynomial through all points is closer than the straight line.
    assert abs(better - 1) < abs(noisy - 1) / {"richardson": 3, "linear": 2}[method]
    with pytest.raises(ValueError, match="method"):
        zero_noise_extrapolation(run, circuit, method="cubic")


def test_readout_correction():
    b = backend()
    noise = NoiseModel(readout=0.08)
    measured = b.probabilities(BELL, noise=noise)
    np.testing.assert_allclose(
        correct_readout(measured, 0.08), [0.5, 0, 0, 0.5], atol=1e-12
    )
    counts = np.array([0.0, 1.0])  # impossible with 30% errors: clipped
    np.testing.assert_allclose(correct_readout(counts, 0.3), [0, 1])
    with pytest.raises(ValueError, match="0.5"):
        correct_readout(measured, 0.5)


def test_tomography_rebuilds_the_state():
    circuit = Circuit(2, [("u", (0,), 1.1, 0.3, 0.2), ("cu", (0, 1), 2.0, 0.5, 0.1)])
    psi = np.asarray(backend().state(circuit))
    rho = state_tomography(backend(), circuit)
    np.testing.assert_allclose(rho, np.outer(psi, psi.conj()), atol=1e-10)
    sampled = state_tomography(backend(), circuit, shots=4000, seed=1)
    assert fidelity(sampled, psi) > 0.98
    assert np.linalg.eigvalsh(sampled)[0] >= -1e-12
    assert np.trace(sampled) == pytest.approx(1)
    # With gate noise, the gates that turn the measurement to X or Y are noisy
    # too. Z needs none, so the diagonal is the noisy circuit's own.
    noise = NoiseModel(depolarizing=0.1)
    noisy = state_tomography(backend(), BELL, noise=noise)
    np.testing.assert_allclose(
        np.diag(noisy).real, backend().probabilities(BELL, noise=noise), atol=1e-10
    )
    clean = backend().density_matrix(BELL, noise=noise)
    assert abs(noisy[0, 3]) < abs(clean[0, 3])


def test_fidelity():
    assert fidelity(np.eye(2) / 2, [1, 0]) == pytest.approx(0.5)
    assert fidelity(np.eye(2) / 2, np.eye(2) / 2) == pytest.approx(1)
    with pytest.raises(ValueError, match="qubits"):
        state_tomography(backend(), Circuit(7, []))


@pytest.mark.parametrize("shots", [0, -5, 2.5])
def test_tomography_refuses_bad_shots(shots):
    with pytest.raises(ValueError, match="shots"):
        state_tomography(backend(), BELL, shots=shots)
