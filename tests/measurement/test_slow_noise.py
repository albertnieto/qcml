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
"""Errors linked in time, checked against their exact averages."""

from __future__ import annotations

from math import exp

import numpy as np
import pytest

from qcml.backends import get_backend
from qcml.circuits import Circuit
from qcml.noise import NoiseModel, SlowNoise, one_over_f_noise
from qcml.trajectories import _SlowProcesses, simulate_trajectories

X_OF_0 = [("X", 1.0)]


def ramsey(time):
    return Circuit(1, [("h", (0,)), ("delay", (0,), time)])


def echo(time):
    """Half the wait, flip, the other half: cancels a constant frequency."""
    half = ("delay", (0,), time / 2)
    return Circuit(1, [("h", (0,)), half, ("x", (0,)), half])


def coherence(sigma, tau, time):
    """Exact average of cos(angle) for an Ornstein-Uhlenbeck frequency."""
    if tau == np.inf:
        return exp(-((sigma * time) ** 2) / 2)
    a = time / tau
    return exp(-((sigma * tau) ** 2) * (a - 1 + exp(-a)))


def run(circuit, *slow, **kwargs):
    return simulate_trajectories(circuit, NoiseModel(slow=slow), X_OF_0, **kwargs)


@pytest.mark.parametrize("tau", [np.inf, 3.0, 0.3, 0.001])
def test_coherence_decays_as_it_must(tau):
    sigma, time = (1.0, 1.5) if tau > 0.01 else (20.0, 1.5)
    result = run(ramsey(time), SlowNoise(sigma, tau), trajectories=3000, seed=1)
    want = coherence(sigma, tau, time)
    assert abs(result.value - want) < 4 * result.standard_error + 1e-9


def test_many_small_steps_are_the_same_as_one():
    pieces = [("delay", (0,), 0.05)] * 30
    circuit = Circuit(1, [("h", (0,)), *pieces])
    result = run(circuit, SlowNoise(1.0, 0.7), trajectories=3000, seed=2)
    assert abs(result.value - coherence(1.0, 0.7, 1.5)) < 4 * result.standard_error


def test_an_echo_removes_constant_noise_but_not_fast_noise():
    constant = run(echo(2.0), SlowNoise(3.0), trajectories=50)
    assert constant.value == pytest.approx(1)
    fast = run(echo(2.0), SlowNoise(3.0, 0.2), trajectories=500)
    assert fast.value < 0.5


def test_the_sum_of_several_noises():
    noises = (SlowNoise(0.6), SlowNoise(0.8, 1.0))
    result = run(ramsey(1.0), *noises, trajectories=4000, seed=3)
    want = coherence(0.6, np.inf, 1.0) * coherence(0.8, 1.0, 1.0)
    assert abs(result.value - want) < 4 * result.standard_error


def test_gate_times_count_and_only_chosen_qubits_have_noise():
    noise = NoiseModel(slow=[SlowNoise(1.0, qubits=[1])], durations={"h": 1.0})
    circuit = Circuit(2, [("h", (0,)), ("h", (1,))])
    result = simulate_trajectories(
        circuit, noise, [("XI", 1.0)], trajectories=20, seed=1
    )
    assert result.value == pytest.approx(1)
    other = simulate_trajectories(
        circuit, noise, [("IX", 1.0)], trajectories=3000, seed=1
    )
    assert abs(other.value - coherence(1.0, np.inf, 1.0)) < 4 * other.standard_error


@pytest.mark.parametrize(("pause", "linked"), [(0.01, True), (None, False)])
def test_runs_close_in_time_see_similar_noise(pause, linked):
    """Drift: the results of neighbouring runs go up and down together."""
    circuit = Circuit(1, [("h", (0,)), ("delay", (0,), 1.0), ("h", (0,))])
    result = simulate_trajectories(
        circuit,
        NoiseModel(slow=[SlowNoise(1.5, 5.0)]),
        trajectories=4000,
        seed=4,
        time_between_runs=pause,
    )
    bits = result.samples[:, 0].astype(float)
    link = np.corrcoef(bits[1:], bits[:-1])[0, 1]
    assert (link > 0.1) if linked else (abs(link) < 0.06)


def test_one_over_f_spectrum():
    """The sum of the processes' spectra falls as 1/frequency."""
    noises = one_over_f_noise(2.0, 1e-4, 1e2, per_decade=2)
    assert sum(n.sigma**2 for n in noises) == pytest.approx(4.0)
    frequencies = np.geomspace(1e-1, 1e2, 10)  # well inside the range, rad/s
    spectrum = [
        sum(
            2 * n.sigma**2 * n.correlation_time / (1 + (w * n.correlation_time) ** 2)
            for n in noises
        )
        for w in frequencies
    ]
    slope = np.polyfit(np.log(frequencies), np.log(spectrum), 1)[0]
    assert slope == pytest.approx(-1, abs=0.1)


def test_one_step_has_the_right_variances():
    """Gillespie: variances and link of the new value and the integral."""
    noise = NoiseModel(slow=[SlowNoise(2.0, 0.5)])
    processes = _SlowProcesses(noise, 1, np.random.default_rng(0))
    steps = []
    for _ in range(20000):
        processes.values[0] = 0.0
        angle = processes.step(0, 0.4)
        steps.append((processes.values[0], angle))
    a, tau, s = 0.8, 0.5, 2.0
    keep = exp(-a)
    want = [
        [s**2 * (1 - keep**2), s**2 * tau * (1 - keep) ** 2],
        [
            s**2 * tau * (1 - keep) ** 2,
            (s * tau) ** 2 * (2 * a - 3 + 4 * keep - keep**2),
        ],
    ]
    np.testing.assert_allclose(np.cov(np.array(steps).T), want, rtol=0.05)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ((-1.0,), "sigma"),
        ((np.inf,), "sigma"),
        ((1.0, 0.0), "correlation_time"),
    ],
)
def test_bad_slow_noise(arguments, message):
    with pytest.raises(ValueError, match=message):
        SlowNoise(*arguments)


def test_the_exact_simulation_refuses_it():
    noise = NoiseModel(slow=[SlowNoise(1.0)])
    with pytest.raises(ValueError, match="trajectories"):
        get_backend("pennylane").probabilities(ramsey(1.0), noise=noise)
