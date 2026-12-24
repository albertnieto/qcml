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

"""Pulses: what a quantum computer is really sent, and how qcml simulates it.

**The model.** Every qubit has two levels and is described in the frame that
rotates at its own frequency ``f_q``. A *drive port* acts on one qubit:

``H / hbar = pi * rabi * (Re d(t) X + Im d(t) Y)``

with ``d(t) = envelope(t) * exp(i (phase(t)))``, where ``phase`` is the frame's
phase plus ``2 pi`` times the integral of ``f_frame - f_q``. A *coupler port*
acts on two qubits with a Pauli word ``P``, ``H / hbar = pi * rabi * Re d(t) P``.
If the second letter is ``X``, as in ``"ZX"`` (cross resonance), the imaginary
part drives the same word with ``Y``, so the phase turns the axis of the second
qubit, and the frame is measured against that qubit's frequency.

This is a teaching model, not a model of a device: it has no third level (so no
leakage, and ``drag`` corrects nothing), no crosstalk and no noise.

**Virtual Z.** ``shift_phase`` costs no time: it turns the axis of later pulses.
The frame's total shift ``s`` is accounted for at the end as ``rz(-s)`` on its
qubit, so shifting by ``-a`` acts as ``rz(a)``. All frames that drive one qubit,
coupler frames included, must be shifted together, as in real calibrations.
"""

from qcml.pulse.openpulse import PulseProgram, read_openpulse
from qcml.pulse.schedule import (
    Device,
    Frame,
    Schedule,
    Waveform,
    constant,
    drag,
    gaussian,
    gaussian_square,
)

__all__ = [
    "Device",
    "Frame",
    "PulseProgram",
    "Schedule",
    "Waveform",
    "constant",
    "drag",
    "gaussian",
    "gaussian_square",
    "read_openpulse",
]
