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
"""Real-hardware support, tested with simulated devices (no account needed)."""

from __future__ import annotations

import copy
import warnings

import numpy as np
import pytest
from sklearn.base import clone

from qcml import models
from qcml.bench import run_benchmark
from qcml.circuits import Circuit, Parameter
from qcml.hardware import BudgetError, HardwareBackend, SimulatedDevice
from qcml.kernels import quantum_kernels as qk
from qcml.mitigation import (
    calibrate_readout,
    correct_readout,
    zero_noise_extrapolation,
)
from qcml.noise import GateError, NoiseModel, depolarizing_channel


def _backend(device=None, **settings):
    settings = {"shots": 20_000, "max_total_shots": 10**9, **settings}
    return HardwareBackend(device or SimulatedDevice(), poll_seconds=0, **settings)


# Angles differ on every qubit, so that a wrong qubit order shows.
CIRCUIT = Circuit(
    3,
    [
        ("ry", (0,), 0.3),
        ("ry", (1,), Parameter(0)),
        ("h", (2,)),
        ("cx", (0, 2)),
        ("rzz", (1, 2), 0.7),
        ("rx", (2,), 1.9),
    ],
)
PARAMS = np.array([2.1])
OBSERVABLE = [("ZII", 0.5), ("IZX", -1.0), ("YIY", 0.7), ("III", 0.2)]


def _devices():
    yield "simulated"
    yield "ibm"
    yield "braket"


def _make(name):
    if name == "simulated":
        return SimulatedDevice()
    if name == "braket":
        pytest.importorskip("braket")
        from qcml.hardware.braket import BraketDevice

        return BraketDevice()
    pytest.importorskip("qiskit_ibm_runtime")
    pytest.importorskip("qiskit_aer")
    from qiskit_aer import AerSimulator

    from qcml.hardware.ibm import IBMDevice

    # five qubits in a line, IBM's gates, no noise
    basis = ["rz", "sx", "x", "cx"]
    line = [[0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 2]]
    return IBMDevice(
        AerSimulator(basis_gates=basis, coupling_map=line, seed_simulator=1)
    )


@pytest.mark.parametrize("name", _devices())
def test_results_match_the_exact_ones(name):
    from qcml.backends import get_backend

    exact = get_backend()
    device = _backend(_make(name))
    np.testing.assert_allclose(
        device.probabilities(CIRCUIT, PARAMS),
        exact.probabilities(CIRCUIT, PARAMS),
        atol=0.02,
    )
    np.testing.assert_allclose(
        device.probabilities(CIRCUIT, PARAMS, qubits=[2, 0]),
        exact.probabilities(CIRCUIT, PARAMS, qubits=[2, 0]),
        atol=0.02,
    )
    assert device.expectation(CIRCUIT, OBSERVABLE, PARAMS) == pytest.approx(
        float(exact.expectation(CIRCUIT, OBSERVABLE, PARAMS)), abs=0.05
    )
    np.testing.assert_allclose(
        device.expectation_objective(CIRCUIT, OBSERVABLE).value_and_grad(PARAMS)[1],
        exact.gradient(CIRCUIT, OBSERVABLE, PARAMS),
        atol=0.05,
    )
    bits = device.sample(CIRCUIT, PARAMS, shots=50)
    assert bits.shape == (50, 3)


@pytest.mark.parametrize(
    "name",
    ["zz_feature_map_kernel", "amplitude_embedding_kernel", "projected_quantum_kernel"],
)
def test_kernels_on_a_device(name):
    X = np.random.default_rng(0).uniform(-1, 1, (3, 3))
    kernel = getattr(qk, name)
    device = _backend()
    got = np.asarray(kernel.gram_matrix(X, X, backend=device))
    np.testing.assert_allclose(got, kernel.gram_matrix(X, X), atol=0.03)
    np.testing.assert_allclose(got, got.T)


def test_fidelity_kernel_of_two_data_sets():
    rng = np.random.default_rng(0)
    X, Y = rng.uniform(-1, 1, (3, 2)), rng.uniform(-1, 1, (2, 2))
    device = _backend()
    got = qk.zz_feature_map_kernel.gram_matrix(X, Y, backend=device)
    np.testing.assert_allclose(
        got, qk.zz_feature_map_kernel.gram_matrix(X, Y), atol=0.03
    )
    assert device.shots_used == 6 * device.shots  # one circuit per pair


def test_a_quantum_model_trains_on_a_device():
    X = np.random.default_rng(1).uniform(-1, 1, (4, 2))
    y = np.array([-1, 1, -1, 1])
    settings = {"n_layers": 1, "max_steps": 1, "batch_size": 4}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exact = models.IQPVariationalClassifier(**settings).fit(X, y)
        device = _backend()
        real = models.IQPVariationalClassifier(backend=device, **settings).fit(X, y)
    np.testing.assert_allclose(real.predict_proba(X), exact.predict_proba(X), atol=0.05)


def test_the_limit_stops_before_anything_is_sent():
    device = SimulatedDevice()
    backend = _backend(device, shots=100, max_total_shots=150)
    backend.probabilities(Circuit(1, [("h", (0,))]))
    with pytest.raises(BudgetError, match="max_total_shots"):
        backend.probabilities(Circuit(1, [("x", (0,))]))
    assert backend.shots_used == 100
    assert len(device._jobs) == 1


def test_confirm_sees_the_plan_and_can_refuse():
    seen = []
    backend = _backend(confirm=lambda plan: seen.append(plan) and False)
    with pytest.raises(BudgetError, match="refused"):
        backend.expectation(Circuit(2, []), [("ZI", 1.0), ("XI", 1.0)])
    assert (seen[0].circuits, seen[0].total_shots) == (2, 40_000)
    assert backend.shots_used == 0


class Slow(SimulatedDevice):
    """Waits until ``ready`` is set; counts the jobs sent."""

    ready = False
    sent = 0

    def submit(self, compiled, shots):
        self.sent += 1
        return super().submit(compiled, shots)

    def status(self, job_id):
        status = super().status(job_id)
        return status if self.ready or status != "done" else "waiting"


def test_a_job_is_collected_after_a_crash_and_not_sent_twice(tmp_path):
    path = tmp_path / "jobs.json"
    circuit = Circuit(1, [("h", (0,))])
    device = Slow()
    with pytest.raises(TimeoutError):
        _backend(device, job_file=path, timeout=0).probabilities(circuit)
    device.ready = True
    again = _backend(device, job_file=path)  # a new program, same job file
    first = again.probabilities(circuit)
    np.testing.assert_allclose(
        _backend(device, job_file=path).probabilities(circuit), first
    )
    assert device.sent == 1
    assert again.shots_used == 0


class Broken(SimulatedDevice):
    def status(self, job_id):
        return "failed"


def test_a_failed_job_is_an_error_and_is_forgotten(tmp_path):
    path = tmp_path / "jobs.json"
    with pytest.raises(RuntimeError, match="failed"):
        _backend(Broken(), job_file=path).probabilities(Circuit(1, []))
    assert path.read_text().strip() == "{}"


def test_long_lists_are_split_into_jobs():
    device = SimulatedDevice()
    device.max_circuits = 2
    _backend(device).run_counts([Circuit(1, [])] * 5)
    assert len(device._jobs) == 3


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda b: b.state(CIRCUIT, PARAMS), "counts"),
        (lambda b: b.density_matrix(CIRCUIT, PARAMS), "counts"),
        (lambda b: b.bit_probabilities(CIRCUIT, PARAMS), "counts"),
        (lambda b: b.probabilities(CIRCUIT, PARAMS, noise=NoiseModel()), "noise"),
        (lambda b: b.run_counts([CIRCUIT]), "parameters"),
    ],
)
def test_what_a_device_cannot_do(call, message):
    with pytest.raises(ValueError, match=message):
        call(_backend())


def test_folding_survives_the_compiler():
    pytest.importorskip("qiskit_ibm_runtime")
    from qcml.mitigation import fold

    device = _make("ibm")
    circuit = Circuit(2, [("h", (0,)), ("cx", (0, 1))])
    once = device.compile(circuit).count_ops()["cx"]
    assert device.compile(fold(circuit, 3)).count_ops()["cx"] == 3 * once


def test_zero_noise_extrapolation_on_a_noisy_device():
    noise = NoiseModel(errors=[GateError(depolarizing_channel(0.03, 2), ["cx"])])
    backend = _backend(SimulatedDevice(noise=noise), shots=200_000)
    circuit = Circuit(2, [("x", (0,)), ("cx", (0, 1))])
    observable = [("ZZ", 1.0)]
    raw = backend.expectation(circuit, observable)
    better = zero_noise_extrapolation(
        lambda c: backend.expectation(c, observable), circuit
    )
    assert abs(better - 1.0) < abs(raw - 1.0)


def test_copies_share_one_limit():
    backend = _backend()
    model = models.IQPKernelClassifier(backend=backend)
    assert clone(model).backend is backend
    assert copy.deepcopy(backend) is backend


@pytest.mark.parametrize("parallel", [{"n_jobs": 2}, {"n_workers": 2}])
def test_a_benchmark_on_a_device_runs_in_one_process(parallel):
    with pytest.raises(ValueError, match="hardware"):
        run_benchmark(["SVC"], ["linearly_separable"], backend=_backend(), **parallel)


def test_readout_errors_of_a_device_can_be_corrected():
    noise = NoiseModel(readout=0.1)
    backend = _backend(SimulatedDevice(noise=noise), shots=100_000)
    circuit = Circuit(2, [("x", (0,))])
    matrix = calibrate_readout(backend.probabilities, 2)
    raw = backend.probabilities(circuit)
    fixed = correct_readout(raw, matrix)
    assert raw[2] < 0.85
    assert fixed[2] == pytest.approx(1.0, abs=0.02)


def test_the_noise_model_of_an_ibm_chip():
    pytest.importorskip("qiskit_ibm_runtime")
    pytest.importorskip("qiskit_aer")
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2

    from qcml.backends import get_backend
    from qcml.hardware.ibm import IBMDevice

    device = IBMDevice(FakeManilaV2())
    noise = device.noise_model([0, 1])
    circuit = Circuit(2, [("x", (0,)), ("cx", (0, 1))])
    chance = get_backend().probabilities(circuit, noise=noise)[3]
    assert 0.8 < chance < 1
    # the fake chip itself, with Qiskit's simulation of its errors
    measured = _backend(device, shots=4000).probabilities(circuit)[3]
    assert measured == pytest.approx(chance, abs=0.08)


def test_a_model_sends_all_predictions_in_one_job():
    X = np.random.default_rng(1).uniform(-1, 1, (10, 2))
    y = np.array([-1, 1] * 5)
    device = SimulatedDevice()
    backend = _backend(device, shots=100)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = models.IQPVariationalClassifier(
            n_layers=1, max_steps=1, batch_size=4, backend=backend
        ).fit(X, y)
        jobs, shots = len(device._jobs), backend.shots_used
        model.predict_proba(X)
    assert len(device._jobs) == jobs + 1
    assert backend.shots_used == shots + 100 * len(X)
    assert not any(backend._ready.values())  # every prefetched result was used


def test_a_model_without_gradients_also_sends_batches():
    X = np.random.default_rng(1).uniform(-1, 1, (10, 2))
    y = np.array([-1, 1] * 5)
    device = SimulatedDevice()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        models.QuantumKitchenSinks(
            n_episodes=5, n_qfeatures="full", backend=_backend(device, shots=10)
        ).fit(X, y)
    assert len(device._jobs) == 1


@pytest.mark.parametrize("method", ["probabilities", "sample", "run_counts"])
def test_a_measurement_inside_the_circuit_is_refused_clearly(method):
    circuit = Circuit(1, [("h", (0,)), ("measure", (0,), 0)])
    argument = [circuit] if method == "run_counts" else circuit
    with pytest.raises(ValueError, match="HardwareBackend does not run"):
        getattr(_backend(), method)(argument)
