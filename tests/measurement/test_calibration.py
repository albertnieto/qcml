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
"""Noise models from calibration data, on a made-up chip of three qubits."""

from __future__ import annotations

import json

import numpy as np
import pytest

from qcml.backends import get_backend
from qcml.calibration import noise_model_from_properties
from qcml.circuits import Circuit
from qcml.noise import NoiseModel
from qcml.trajectories import simulate_trajectories


def value(name, number, unit=""):
    return {"name": name, "value": number, "unit": unit}


def qubit(t1, t2, p01, p10):
    return [
        value("T1", t1, "us"),
        value("T2", t2, "us"),
        value("readout_error", (p01 + p10) / 2),
        value("prob_meas1_prep0", p01),
        value("prob_meas0_prep1", p10),
        value("readout_length", 1000, "ns"),
    ]


def gate(name, qubits, error, length):
    return {
        "gate": name,
        "qubits": qubits,
        "parameters": [value("gate_error", error), value("gate_length", length, "ns")],
    }


def chip():
    return {
        "qubits": [
            qubit(100, 80, 0.01, 0.03),
            qubit(50, 120, 0.0, 0.0),  # t2 above 2 * t1
            qubit(70, 60, 0.02, 0.02),
        ],
        "gates": [
            gate("id", [0], 0.001, 40),
            gate("sx", [0], 0.001, 40),
            gate("x", [0], 0.001, 40),
            gate("rz", [0], 0, 0),
            gate("x", [1], 1e-6, 40),
            gate("sx", [2], 0.002, 40),
            gate("cx", [0, 1], 0.01, 300),
            gate("cx", [1, 2], 1, 300),
            {"gate": "reset", "qubits": [0], "parameters": [value("gate_length", 1)]},
        ],
    }


def average_fidelity(kraus, d):
    return (sum(abs(np.trace(k)) ** 2 for k in kraus) + d) / (d * (d + 1))


def gate_error_of(model, name, qubits):
    """Average gate infidelity of everything the model adds to one gate."""
    d = 2 ** len(qubits)
    total = [np.eye(d)]
    channels = [k for k, at in model.gate_channels(name, qubits) if at == qubits]
    length = model.duration_of(name, qubits)
    for kraus in channels:
        total = [a @ b for a in kraus for b in total]
    parts = [model.relaxation_channels(length, q) for q in qubits]
    for i, per_qubit in enumerate(parts):
        for kraus in per_qubit:
            left, right = np.eye(2**i), np.eye(2 ** (len(qubits) - i - 1))
            total = [np.kron(np.kron(left, a), right) @ b for a in kraus for b in total]
    return 1 - average_fidelity(total, d)


@pytest.fixture
def model():
    with pytest.warns(UserWarning, match="error 1"):
        return noise_model_from_properties(chip())


@pytest.mark.parametrize(
    ("name", "qubits", "error"),
    [("x", (0,), 0.001), ("rx", (0,), 0.001), ("cx", (0, 1), 0.01)],
)
def test_the_simulated_gate_has_the_reported_error(model, name, qubits, error):
    assert gate_error_of(model, name, qubits) == pytest.approx(error, rel=1e-9)


def test_relaxation_alone_when_it_exceeds_the_report(model):
    """x on qubit 1 reports less than its relaxation: no depolarizing."""
    assert model.gate_channels("x", (1,)) == []
    assert gate_error_of(model, "x", (1,)) > 1e-6


def test_the_paper_way_counts_relaxation_twice():
    with pytest.warns(UserWarning, match="error 1"):
        model = noise_model_from_properties(chip(), subtract_relaxation=False)
    assert gate_error_of(model, "cx", (0, 1)) > 0.0125
    # depolarizing alone has the reported error
    ((kraus, _),) = model.gate_channels("cx", (0, 1))
    assert 1 - average_fidelity(kraus, 4) == pytest.approx(0.01)


def test_times_and_readout(model):
    assert model.t1 == pytest.approx((100e-6, 50e-6, 70e-6))
    assert model.t2 == pytest.approx((80e-6, 100e-6, 60e-6))  # cut at 2 * t1
    assert model.readout_of(0) == (0.01, 0.03)
    assert model.duration_of("cx", (0, 1)) == pytest.approx(300e-9)
    assert model.duration_of("measure", (2,)) == pytest.approx(1e-6)


def test_it_simulates_a_circuit_of_its_gates(model):
    circuit = Circuit(2, [("rx", (0,), np.pi / 2), ("rz", (0,), 0.3), ("cx", (0, 1))])
    probs = get_backend("pennylane").probabilities(circuit, noise=model)
    assert probs.sum() == pytest.approx(1)
    assert 0.001 < probs[0b01] + probs[0b10] < 0.05


@pytest.mark.parametrize(
    "gates",
    [
        [("h", (0,))],  # not a gate of the chip
        [("cx", (1, 0))],  # only the other direction
        [("cx", (1, 2))],  # broken
    ],
)
def test_other_gates_are_refused(model, gates):
    circuit = Circuit(3, gates)
    with pytest.raises(ValueError, match="no gate"):
        get_backend("pennylane").probabilities(circuit, noise=model)
    with pytest.raises(ValueError, match="no gate"):
        simulate_trajectories(circuit, model, trajectories=2)


def test_chosen_qubits_of_the_chip(tmp_path):
    path = tmp_path / "chip.json"
    path.write_text(json.dumps(chip()), encoding="utf-8")
    model = noise_model_from_properties(path, qubits=[1, 0])
    assert model.t1 == pytest.approx((50e-6, 100e-6))
    # cx from chip qubit 0 to 1 is from circuit qubit 1 to 0
    assert model.duration_of("cx", (1, 0)) == pytest.approx(300e-9)
    model.check_gate("cx", (1, 0))


def test_ecr_is_given_to_cx():
    data = chip()
    data["gates"] = [gate("ecr", [2, 1], 0.02, 500)]
    model = noise_model_from_properties(data)
    model.check_gate("cx", (2, 1))
    assert gate_error_of(model, "cx", (2, 1)) == pytest.approx(0.02)


def test_bad_data():
    with pytest.raises(ValueError, match="below 3"):
        noise_model_from_properties(chip(), qubits=[3])
    data = chip()
    data["qubits"][0] = data["qubits"][0][1:]
    with pytest.raises(ValueError, match="T1"):
        noise_model_from_properties(data)
    with pytest.raises(ValueError, match="not gates"):
        NoiseModel(native={"sx": [(0,)]})
