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
"""The Lindblad equation, against exact answers and a separate integrator."""

from __future__ import annotations

from math import pi

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from qcml.lindblad import lindblad_channel, relaxation_operators
from qcml.noise import thermal_relaxation_channel
from qcml.pulse import Device, Frame, Schedule, constant, gaussian

X = np.array([[0, 1], [1, 0]])
F = 5e9
DEVICE = Device([F, F], drives={"d0": 0, "d1": 1}, rabi_rate=25e6)
D0 = Frame("f0", "d0", F)


def apply(channel, rho):
    return sum(k @ rho @ k.conj().T for k in channel.kraus)


def integrate(hamiltonian, collapse, rho0, duration):
    """An ordinary differential equation solver, as a second opinion."""
    d = len(rho0)

    def slope(t, flat):
        rho = flat.reshape(d, d)
        h = hamiltonian(t)
        out = -1j * (h @ rho - rho @ h)
        for c in collapse:
            decay = c.conj().T @ c
            out += c @ rho @ c.conj().T - 0.5 * (decay @ rho + rho @ decay)
        return out.ravel()

    start = rho0.astype(complex).ravel()
    solved = solve_ivp(slope, (0, duration), start, rtol=1e-10, atol=1e-12)
    return solved.y[:, -1].reshape(d, d)


@pytest.mark.parametrize(
    ("t2", "population"), [(None, 0.0), (30e-6, 0.0), (90e-6, 0.2)]
)
def test_decay_is_thermal_relaxation(t2, population):
    operators = relaxation_operators(60e-6, t2, population)
    ours = lindblad_channel(None, operators, 25e-6)
    want = thermal_relaxation_channel(25e-6, 60e-6, t2, population)
    np.testing.assert_allclose(ours.choi(), want.choi(), atol=1e-10)


def test_without_collapse_it_is_the_hamiltonian():
    rng = np.random.default_rng(0)
    h = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    h = h + h.conj().T
    rho = np.diag([0.4, 0.3, 0.2, 0.1])
    unitary = expm(-0.7j * h)
    np.testing.assert_allclose(
        apply(lindblad_channel(h, [], 0.7), rho),
        unitary @ rho @ unitary.conj().T,
        atol=1e-10,
    )


def test_driven_decaying_qubit_reaches_the_known_steady_state():
    """Optical Bloch equations on resonance: rho_11 = W^2 / (g^2 + 2 W^2)."""
    rabi, rate = 3.0, 2.0
    collapse = relaxation_operators(1 / rate)
    channel = lindblad_channel(rabi / 2 * X, collapse, 40.0)
    state = apply(channel, np.diag([1.0, 0.0]))
    assert state[1, 1].real == pytest.approx(rabi**2 / (rate**2 + 2 * rabi**2))


def test_two_qubits_against_a_solver():
    rng = np.random.default_rng(1)
    h = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    h = h + h.conj().T
    collapse = [0.6 * (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))]
    rho = np.diag([1.0, 0, 0, 0])
    np.testing.assert_allclose(
        apply(lindblad_channel(h, collapse, 0.5), rho),
        integrate(lambda t: h, collapse, rho, 0.5),
        atol=1e-7,
    )


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ((None, [], 1.0), "give"),
        ((None, [np.eye(3)], 1.0), "2\\*\\*k"),
        ((np.array([[0, 1], [0, 0]]), [], 1.0), "Hermitian"),
        ((X, [], -1.0), "duration"),
        ((np.eye(32), [], 1.0), "at most"),
    ],
)
def test_bad_arguments(arguments, message):
    with pytest.raises(ValueError, match=message):
        lindblad_channel(*arguments)


# -- pulses -------------------------------------------------------------------


def on_qubit(matrix, qubit):
    pair = (matrix, np.eye(2)) if qubit == 0 else (np.eye(2), matrix)
    return np.kron(*pair)


def test_pulses_without_decay_give_the_unitary():
    schedule = Schedule()
    schedule.play(D0, gaussian(0.7, 30e-9, 7e-9))
    schedule.shift_phase(D0, 0.4)
    schedule.delay(5e-9, D0)
    schedule.play(D0, constant(0.3, 10e-9))
    column = schedule.unitary(DEVICE)[:, 0]
    np.testing.assert_allclose(
        schedule.density_matrix(DEVICE), np.outer(column, column.conj()), atol=1e-10
    )


def test_decay_while_waiting_is_exact():
    schedule = Schedule()
    schedule.delay(30e-6, D0)
    collapse = [(c, 1) for c in relaxation_operators(50e-6)]
    start = np.kron([0.6, 0.8], [0, 1])
    rho = schedule.density_matrix(DEVICE, collapse, initial=start)
    ones = rho[1, 1].real + rho[3, 3].real  # chance that qubit 1 is 1
    assert ones == pytest.approx(np.exp(-30 / 50))


def test_a_shaped_pulse_against_a_solver():
    """Short decay times, so that decay during the pulse matters."""
    duration, amp = 40e-9, 0.8
    waveform = gaussian(amp, duration, 9e-9)
    schedule = Schedule()
    schedule.play(D0, waveform)
    operators = relaxation_operators(60e-9, 45e-9, 0.1)
    collapse = [(c, q) for c in operators for q in (0, 1)]

    def hamiltonian(t):
        value = waveform.samples(t)
        return pi * 25e6 * value.real * on_qubit(X, 0)

    want = integrate(
        hamiltonian,
        [on_qubit(c, q) for c, q in collapse],
        np.diag([1.0, 0, 0, 0]),
        duration,
    )
    coarse, fine = (
        np.abs(schedule.density_matrix(DEVICE, collapse, dt=dt) - want).max()
        for dt in (2e-9, 0.5e-9)
    )
    assert fine < 1e-4
    assert fine < coarse / 8  # second order: 4 times smaller steps, 16 times


@pytest.mark.parametrize(
    ("collapse", "initial"),
    [([(np.eye(2), 2)], None), ([(np.eye(4), 0)], None), ((), np.ones(3))],
)
def test_bad_pulse_arguments(collapse, initial):
    with pytest.raises(ValueError, match="collapse|initial"):
        Schedule().density_matrix(DEVICE, collapse, initial=initial)
