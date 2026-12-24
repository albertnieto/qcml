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

"""Pulses, their simulation, and OpenQASM 3 calibrations (``defcal``)."""

import numpy as np
import pytest
from scipy.linalg import expm

from qcml.backends import get_backend
from qcml.circuits import Circuit
from qcml.pulse import (
    Device,
    Frame,
    Schedule,
    constant,
    drag,
    gaussian,
    gaussian_square,
    read_openpulse,
)

X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
F0, F1 = 5.0e9, 5.2e9
RABI = 25e6  # turns per second at amplitude 1: pi pulse in 20 ns
DEVICE = Device(
    [F0, F1],
    drives={"d0": 0, "d1": 1},
    couplers={"u01": ((0, 1), "ZX")},
    rabi_rate=RABI,
)
D0 = Frame("f0", "d0", F0)
D1 = Frame("f1", "d1", F1)


def rotation(word_matrix, angle):
    return expm(-0.5j * angle * word_matrix)


def same_up_to_phase(a, b, atol=1e-6):
    k = np.argmax(np.abs(b))
    phase = a.flat[k] / b.flat[k]
    assert abs(abs(phase) - 1) < 1e-4
    np.testing.assert_allclose(a, phase * b, atol=atol)


def test_waveforms():
    square = constant(0.5, 10e-9)
    np.testing.assert_allclose(square.samples(np.array([0, 5e-9])), 0.5)
    bell = gaussian(1.0, 40e-9, 10e-9)
    assert bell.samples(np.array([20e-9]))[0] == pytest.approx(1)
    assert bell.samples(np.array([10e-9]))[0] == pytest.approx(np.exp(-0.5))
    flat = gaussian_square(0.8, 100e-9, 60e-9, 5e-9)
    np.testing.assert_allclose(flat.samples(np.array([30e-9, 50e-9, 70e-9])), 0.8)
    assert abs(flat.samples(np.array([0.0]))[0]) < 0.1
    shaped = drag(1.0, 40e-9, 10e-9, 2e-9)
    assert shaped.samples(np.array([10e-9]))[0].imag != 0
    with pytest.raises(ValueError, match="duration"):
        constant(1.0, -1.0)


def test_a_resonant_pulse_rotates():
    schedule = Schedule()
    schedule.play(D0, constant(1.0, 10e-9))  # half of a pi pulse
    np.testing.assert_allclose(
        schedule.unitary(DEVICE),
        np.kron(rotation(X, np.pi / 2), np.eye(2)),
        atol=1e-10,
    )
    assert schedule.duration == pytest.approx(10e-9)


def test_phase_picks_the_axis_and_virtual_z():
    turned = Schedule()
    turned.play(Frame("f", "d0", F0, np.pi / 2), constant(1.0, 10e-9))
    np.testing.assert_allclose(
        turned.unitary(DEVICE),
        np.kron(rotation(Y, np.pi / 2), np.eye(2)),
        atol=1e-10,
    )
    # A pulse, then a shift of the frame by -a: the same as rz(a) afterwards.
    virtual = Schedule()
    virtual.shift_phase(D0, -0.7)
    virtual.play(D0, constant(1.0, 10e-9))
    np.testing.assert_allclose(
        virtual.unitary(DEVICE),
        np.kron(rotation(X, np.pi / 2) @ rotation(Z, 0.7), np.eye(2)),
        atol=1e-10,
    )


def test_a_pulse_off_resonance_barely_rotates():
    schedule = Schedule()
    schedule.play(Frame("far", "d0", F0 + 500e6), constant(1.0, 20e-9))
    flipped = abs(schedule.unitary(DEVICE, dt=0.02e-9)[2, 0]) ** 2
    assert flipped < 0.01
    # Rabi's formula for a detuned constant drive
    delta, omega, t = 500e6, RABI, 20e-9
    total = np.hypot(delta, omega)
    exact = (omega / total) ** 2 * np.sin(np.pi * total * t) ** 2
    assert flipped == pytest.approx(exact, abs=1e-4)


def test_clocks_barriers_and_parallel_pulses():
    schedule = Schedule()
    schedule.play(D0, constant(1.0, 20e-9))
    schedule.play(D1, constant(1.0, 10e-9))
    assert schedule.duration == pytest.approx(20e-9)
    schedule.barrier(D0, D1)
    schedule.delay(5e-9, D1)
    schedule.play(D1, constant(1.0, 10e-9))
    assert schedule.duration == pytest.approx(35e-9)
    expected = np.kron(rotation(X, np.pi), rotation(X, np.pi))
    np.testing.assert_allclose(schedule.unitary(DEVICE), expected, atol=1e-10)


def test_coupler():
    schedule = Schedule()
    schedule.play(Frame("cr", "u01", F1), constant(1.0, 10e-9))
    np.testing.assert_allclose(
        schedule.unitary(DEVICE),
        expm(-0.25j * np.pi * np.kron(Z, X)),
        atol=1e-10,
    )


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda s: s.play(Frame("q", "zz", F0), constant(1, 1e-9)), "port"),
        (lambda s: s.delay(-1.0, D0), "duration"),
    ],
)
def test_schedule_mistakes(make, message):
    def run():
        schedule = Schedule()
        make(schedule)
        schedule.unitary(DEVICE)

    with pytest.raises(ValueError, match=message):
        run()


PROGRAM = """
OPENQASM 3.0;
include "stdgates.inc";
defcalgrammar "openpulse";

const float f0 = 5.0e9;
cal {
  extern port d0;
  extern port d1;
  extern port u01;
  extern constant(complex[float[64]] amp, duration d) -> waveform;
  frame q0 = newframe(d0, f0, 0.0);
  frame q1 = newframe(d1, 5.2e9, 0.0);
  frame cr = newframe(u01, 5.2e9, 0.0);
}

defcal rz(angle theta) $0 { shift_phase(q0, -theta); }
// cr drives qubit 1, so its axis turns with qubit 1
defcal rz(angle theta) $1 { shift_phase(q1, -theta); shift_phase(cr, -theta); }
defcal x $0 { play(q0, constant(1.0, 20ns)); }
defcal sx $0 { play(q0, constant(1.0, 10ns)); }
defcal sx $1 { play(q1, constant(1.0, 10ns)); }
// cx = rz(-pi/2) on the control, rx(-pi/2) on the target, then ZX(pi/2)
defcal cx $0, $1 {
  rz(-pi/2) $0;
  play(q1, constant(-1.0, 10ns));
  barrier $0, $1;
  play(cr, constant(1.0, 10ns));
}

gate sxx a { sx a; }
sx $0;
rz(0.4) $0;
sx $0;
barrier $0, $1;
cx $0, $1;
rz(1.1) $1;
sx $1;
delay[4ns] $1;
"""


def test_calibrated_program_does_what_the_circuit_says():
    program = read_openpulse(PROGRAM)
    assert isinstance(program.circuit, Circuit)
    assert program.circuit.n_qubits == 2
    schedule = program.schedule()
    got = schedule.unitary(DEVICE)
    backend = get_backend("pennylane")
    want = np.stack(
        [
            backend.state(
                Circuit(2, [("amplitudes", (0, 1), e), *program.circuit.gates])
            )
            for e in np.eye(4)
        ],
        axis=1,
    )
    same_up_to_phase(got, want)
    assert schedule.duration == pytest.approx((10 + 10 + 20 + 10 + 4) * 1e-9)


def test_specific_calibration_wins():
    text = """
    defcalgrammar "openpulse";
    cal { frame q0 = newframe(d0, 5.0e9, 0.0); }
    defcal rx(angle a) $0 { play(q0, constant(1.0, a * 1e-8)); }
    defcal rx(pi) $0 { play(q0, constant(0.5, 40ns)); }
    include "stdgates.inc";
    rx(pi) $0;
    """
    schedule = read_openpulse(text).schedule()
    assert schedule.duration == pytest.approx(40e-9)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("x $0;", "no defcal"),
        ("defcal x $0 { capture(q0); } x $0;", "not supported"),
        ("defcal measure $0 -> bit { } x $0;", "not supported"),
        ("defcal x $0 { play(nothing, constant(1.0, 1ns)); } x $0;", "frame"),
        ("defcal x $0 { x $0; } x $0;", "itself"),
        ("for int i in [0:1] { x $0; }", "straight"),
    ],
)
def test_openpulse_mistakes(body, message):
    text = 'OPENQASM 3.0; include "stdgates.inc"; defcalgrammar "openpulse";\n' + body
    with pytest.raises(ValueError, match=message):
        read_openpulse(text).schedule()


@pytest.mark.parametrize(
    ("body", "nanoseconds"),
    [
        ("x $0; delay[5ns] $1; x $1;", 25),
        ("delay[50ns] $1; x $1;", 70),
        ("x $0; barrier $0, $1; x $1;", 40),
        ("x $0; barrier; x $1;", 40),
        ("x $0; delay[30ns] $1;", 30),
    ],
)
def test_waiting_counts_on_qubits_without_pulses_yet(body, nanoseconds):
    header = """OPENQASM 3.0; include "stdgates.inc"; defcalgrammar "openpulse";
    cal { extern port d0; extern port d1;
          frame a = newframe(d0, 5.0e9, 0); frame b = newframe(d1, 5.0e9, 0); }
    defcal x $0 { play(a, constant(1.0, 20ns)); }
    defcal x $1 { play(b, constant(1.0, 20ns)); }
    """
    schedule = read_openpulse(header + body).schedule()
    assert schedule.duration == pytest.approx(nanoseconds * 1e-9)
    schedule.unitary(Device([5.0e9, 5.0e9], drives={"d0": 0, "d1": 1}))


@pytest.mark.parametrize("shifted", ["a", "b"])
def test_frames_of_one_qubit_must_be_shifted_together(shifted):
    device = Device([5.0e9], drives={"d0": 0})
    frames = {name: Frame(name, "d0", 5.0e9) for name in ("a", "b")}
    schedule = Schedule()
    for frame in frames.values():
        schedule.play(frame, constant(1.0, 10e-9))
    schedule.shift_phase(frames[shifted], 1.0)
    with pytest.raises(ValueError, match="phase shifts"):
        schedule.unitary(device)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: Device([5.0e9], drives={"d0": 1}), "qubit"),
        (lambda: Device([5.0e9], drives={}, couplers={"c": ((0, 7), "ZX")}), "qubit"),
        (lambda: Device([5.0e9, 5.0e9], {}, {"c": ((0, 1), "ZXZ")}), "Pauli word"),
        (lambda: Device([5.0e9], drives={"d0": 0}, rabi_rate=-1.0), "rabi_rate"),
        (lambda: gaussian(1.0, 10e-9, 0.0), "sigma"),
        (lambda: drag(1.0, 10e-9, -1e-9, 0.0), "sigma"),
        (lambda: gaussian_square(1.0, 10e-9, 20e-9, 1e-9), "square_width"),
        (lambda: Schedule().unitary(Device([5.0e9], drives={}), dt=0), "dt"),
        (lambda: Schedule().unitary(Device([5.0e9], drives={}), dt=-1e-9), "dt"),
    ],
)
def test_bad_pulse_values_are_refused(make, message):
    with pytest.raises(ValueError, match=message):
        make()


def test_calibrations_that_multiply_are_refused():
    program = 'OPENQASM 3.0; include "stdgates.inc"; defcalgrammar "openpulse";\n'
    program += "defcal x $0 { }\n"
    names = ["x", "y", "z", "h", "s", "t", "sx", "sdg", "tdg", "id"]
    for inner, outer in zip(names, names[1:], strict=False):
        program += f"defcal {outer} $0 {{ " + f"{inner} $0; " * 8 + "}\n"
    with pytest.raises(ValueError, match="too many"):
        read_openpulse(program + "id $0;").schedule()


@pytest.mark.slow
def test_a_long_pulse_on_many_qubits_is_simulated_in_pieces():
    device = Device([5.0e9] * 6, drives={"d0": 0})
    schedule = Schedule()
    schedule.play(Frame("f", "d0", 5.0e9), constant(1.0, 2e-6))  # 100 pi pulses
    result = schedule.unitary(device)
    np.testing.assert_allclose(result, np.eye(64), atol=1e-6)


def test_a_pulse_that_needs_too_many_steps_is_refused():
    device = Device([5.0e9], drives={"d0": 0})
    schedule = Schedule()
    schedule.play(Frame("f", "d0", 5.0e9), constant(1.0, 1.0))  # one second
    with pytest.raises(ValueError, match="steps"):
        schedule.unitary(device)


@pytest.mark.parametrize("statement", ["defcal x $0 { }", "cal { }"])
def test_calibrations_inside_a_block_are_refused(statement):
    program = f'OPENQASM 3.0; defcalgrammar "openpulse"; box {{ {statement} }}'
    with pytest.raises(ValueError, match="cannot be used here"):
        read_openpulse(program)
