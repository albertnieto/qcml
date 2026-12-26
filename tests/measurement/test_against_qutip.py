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
"""QuTiP solves the same physics independently: does qcml agree?"""

from __future__ import annotations

import numpy as np
import pytest

from qcml.lindblad import lindblad_channel, relaxation_operators
from qcml.pulse.schedule import Device, Frame, Schedule, gaussian

qutip = pytest.importorskip("qutip")

X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.diag([1.0 + 0j, -1])
ONE = np.eye(2)
TIGHT = {"atol": 1e-12, "rtol": 1e-12, "nsteps": 10**7}


def _random_state(dimension, seed):
    rng = np.random.default_rng(seed)
    state = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
    return state / np.linalg.norm(state)


def test_lindblad_channel_matches_mesolve():
    # time in microseconds, so that the numbers are near 1
    hamiltonian = 2.0 * np.kron(Z, Z) + 0.7 * np.kron(X, ONE) + 0.4 * np.kron(ONE, X)
    collapse = [np.kron(c, ONE) for c in relaxation_operators(3.0, 2.0, 0.1)]
    collapse += [np.kron(ONE, c) for c in relaxation_operators(5.0)]
    psi = _random_state(4, 0)
    rho = np.outer(psi, psi.conj())

    channel = lindblad_channel(hamiltonian, collapse, 1.3)
    mine = sum(k @ rho @ k.conj().T for k in channel.kraus)
    theirs = qutip.mesolve(
        qutip.Qobj(hamiltonian),
        qutip.Qobj(rho),
        [0.0, 1.3],
        c_ops=[qutip.Qobj(c) for c in collapse],
        options=TIGHT,
    ).states[-1]
    np.testing.assert_allclose(mine, theirs.full(), atol=1e-8)


def test_pulse_with_decay_matches_mesolve():
    qubit, detuning, rabi = 5e9, 4e6, 25e6
    waveform = gaussian(0.8, 40e-9, 10e-9)
    collapse = relaxation_operators(200e-9, 150e-9)
    schedule = Schedule()
    schedule.play(Frame("f", "d0", qubit + detuning), waveform)
    device = Device(frequencies=[qubit], drives={"d0": 0}, rabi_rate=rabi)
    mine = schedule.density_matrix(
        device, collapse=[(c, 0) for c in collapse], dt=0.02e-9
    )

    def hamiltonian(t):  # t in nanoseconds; H in radians per nanosecond
        drive = complex(waveform.samples(np.array([t * 1e-9]))[0]) * np.exp(
            2j * np.pi * detuning * t * 1e-9
        )
        matrix = np.array([[0, np.conj(drive)], [drive, 0]])
        return qutip.Qobj(np.pi * rabi * 1e-9 * matrix)

    theirs = qutip.mesolve(
        qutip.QobjEvo(hamiltonian),
        qutip.Qobj(np.diag([1.0, 0.0])),
        np.linspace(0, 40, 201),
        c_ops=[qutip.Qobj(c * np.sqrt(1e-9)) for c in collapse],
        options=TIGHT,
    ).states[-1]
    np.testing.assert_allclose(mine, theirs.full(), atol=1e-5)
