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
"""Optimizers that save shots."""

from __future__ import annotations

import numpy as np
import pytest

from qcml.backends import get_backend
from qcml.circuits import Circuit, Parameter
from qcml.hardware import HardwareBackend, SimulatedDevice
from qcml.optim import circuit_fidelity, icans, minimize

CIRCUIT = Circuit(
    2,
    [
        ("ry", (0,), Parameter(0)),
        ("ry", (1,), Parameter(1)),
        ("cx", (0, 1)),
        ("ry", (0,), Parameter(2)),
        ("ry", (1,), Parameter(3)),
    ],
)
OBSERVABLE = [("ZZ", -1.0), ("XI", -0.5), ("IX", -0.5), ("II", 0.3)]
START = np.array([0.4, 1.1, -0.3, 0.8])


def energy(x) -> float:
    return float(get_backend().expectation(CIRCUIT, OBSERVABLE, x))


def ground() -> float:
    pauli = {
        "I": np.eye(2),
        "X": np.array([[0, 1], [1, 0]]),
        "Z": np.diag([1, -1]),
    }
    matrix = sum(c * np.kron(pauli[w[0]], pauli[w[1]]) for w, c in OBSERVABLE)
    return float(np.linalg.eigvalsh(matrix)[0])


def test_the_sampled_metric_is_the_exact_one_on_average():
    # one angle: F(x, x + d) = cos(d / 2) ** 2, so the metric is 1/4
    one = Circuit(1, [("ry", (0,), Parameter(0))])
    fidelity = circuit_fidelity(one)
    x, size = np.array([0.7]), 0.01
    change = (
        fidelity(x, x + 2 * size)
        - fidelity(x, x + size)
        - fidelity(x, x)
        + fidelity(x, x - size)
    )
    assert -change / (4 * size**2) == pytest.approx(0.25, abs=1e-3)


def test_qnspsa_finds_the_ground_state():
    result = minimize(
        energy,
        START,
        method="qnspsa",
        fidelity=circuit_fidelity(CIRCUIT),
        max_iterations=300,
        learning_rate=0.05,
        seed=1,
    )
    assert result.value == pytest.approx(ground(), abs=0.05)


def test_qnspsa_needs_a_fidelity():
    with pytest.raises(ValueError, match="fidelity"):
        minimize(energy, START, method="qnspsa")


def test_icans_finds_the_ground_state_within_its_shots():
    result = icans(CIRCUIT, OBSERVABLE, START, total_shots=60_000, seed=0)
    assert result.shots_used <= 60_000
    assert energy(result.x) == pytest.approx(ground(), abs=0.05)
    used = [shots for shots, _ in result.history]
    steps = np.diff([0, *used])
    assert steps[-5:].mean() > 2 * steps[:5].mean()  # more shots near the end


def test_both_run_on_a_hardware_backend():
    device = HardwareBackend(SimulatedDevice(), shots=100, max_total_shots=10**7)
    result = icans(CIRCUIT, OBSERVABLE, START, backend=device, total_shots=2000)
    assert device.shots_used == result.shots_used <= 2000
    value = circuit_fidelity(CIRCUIT, device)(START, START)
    assert value == 1.0


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"learning_rate": 5.0}, "learning_rate"),
        ({"min_shots": 1}, "min_shots"),
        ({"total_shots": 10}, "too few"),
    ],
)
def test_icans_refuses(settings, message):
    with pytest.raises(ValueError, match=message):
        icans(CIRCUIT, OBSERVABLE, START, **settings)
