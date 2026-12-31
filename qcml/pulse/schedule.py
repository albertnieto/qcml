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

"""Waveforms, frames, schedules and their simulation; see :mod:`qcml.pulse`.

arXiv versions of the works named above: arXiv:0901.0534v3 (Motzoi et al.).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from qcml.backends.density import _apply
from qcml.lindblad import lindblad_channel

_MAX_STEPS = 2_000_000  # of one simulation

_PAULI = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1, -1]),
}


@dataclass(frozen=True)
class Waveform:
    """An envelope: complex values from time 0 to ``duration`` seconds."""

    duration: float
    envelope: Callable[[np.ndarray], np.ndarray] = field(repr=False)

    def __post_init__(self) -> None:
        if not (self.duration >= 0 and np.isfinite(self.duration)):
            raise ValueError(
                f"a duration must be 0 or more and finite, got {self.duration}"
            )

    def samples(self, times) -> np.ndarray:
        """The complex values at ``times`` (seconds from the start)."""
        times = np.asarray(times, dtype=float)
        return np.broadcast_to(self.envelope(times), times.shape).astype(complex)


def constant(amp: complex, duration: float) -> Waveform:
    """The same value for the whole time."""
    _check_finite(amp=amp)
    return Waveform(duration, lambda t: amp)


def _check_finite(**values) -> None:
    for name, value in values.items():
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must be finite, got {value}")


def _check_sigma(sigma: float) -> None:
    _check_finite(sigma=sigma)
    if not sigma > 0:
        raise ValueError(f"sigma must be a positive time, got {sigma}")


def _bell(t, centre: float, sigma: float):
    return np.exp(-0.5 * ((t - centre) / sigma) ** 2)


def gaussian(amp: complex, duration: float, sigma: float) -> Waveform:
    """A bell curve with its peak ``amp`` in the middle."""
    _check_finite(amp=amp)
    _check_sigma(sigma)
    return Waveform(duration, lambda t: amp * _bell(t, duration / 2, sigma))


def gaussian_square(
    amp: complex, duration: float, square_width: float, sigma: float
) -> Waveform:
    """A flat top of ``square_width`` with half a bell curve on each side."""
    _check_finite(amp=amp)
    _check_sigma(sigma)
    if not 0 <= square_width <= duration:
        raise ValueError(
            f"square_width must be between 0 and the duration, got {square_width}"
        )
    start = (duration - square_width) / 2

    def envelope(t):
        nearest = np.clip(t, start, start + square_width)
        return amp * _bell(t - nearest, 0.0, sigma)

    return Waveform(duration, envelope)


def drag(amp: complex, duration: float, sigma: float, beta: float) -> Waveform:
    """A bell curve plus ``i * beta`` times its slope (Motzoi et al., 2009)."""
    _check_finite(amp=amp, beta=beta)
    _check_sigma(sigma)

    def envelope(t):
        bell = amp * _bell(t, duration / 2, sigma)
        return bell * (1 - 1j * beta * (t - duration / 2) / sigma**2)

    return Waveform(duration, envelope)


@dataclass(frozen=True)
class Frame:
    """A carrier wave on a port.

    Attributes:
        name: Its own name; instructions with one name share clock and phase.
        port: The port it drives.
        frequency: In Hz.
        phase: Start phase in radians.
    """

    name: str
    port: str
    frequency: float
    phase: float = 0.0


@dataclass(frozen=True)
class Device:
    """The simulated hardware.

    Attributes:
        frequencies: Resonance frequency of each qubit in Hz.
        drives: ``{port: qubit}``.
        couplers: ``{port: ((qubit, qubit), Pauli word)}``.
        rabi_rate: Turns per second that amplitude 1 makes a resonant qubit
            do: a ``pi`` rotation takes ``1 / (2 * rabi_rate)`` seconds.
    """

    frequencies: Sequence[float]
    drives: dict
    couplers: dict = field(default_factory=dict)
    rabi_rate: float = 25e6

    def __post_init__(self) -> None:
        n = len(self.frequencies)
        if not self.rabi_rate > 0:
            raise ValueError(f"rabi_rate must be positive, got {self.rabi_rate}")
        for port, qubit in self.drives.items():
            if qubit not in range(n):
                raise ValueError(f"port {port!r}: no qubit {qubit}, there are {n}")
        for port, (qubits, word) in self.couplers.items():
            if len(set(qubits)) != 2 or any(q not in range(n) for q in qubits):
                raise ValueError(f"port {port!r} needs two qubit numbers below {n}")
            if len(word) != 2 or set(word) - set("IXYZ"):
                raise ValueError(f"port {port!r} needs a two-letter Pauli word")


@dataclass
class _State:
    frame: Frame
    clock: float = 0.0
    phase: float = 0.0
    shift: float = 0.0  # total virtual Z
    frequencies: list = field(default_factory=list)  # (from time, frequency)


class Schedule:
    """Instructions on frames; each frame keeps its own clock.

    Examples:
        >>> from qcml.pulse import Device, Frame, Schedule, constant
        >>> schedule = Schedule()
        >>> schedule.play(Frame("f", "d0", 5e9), constant(1.0, 20e-9))
        >>> device = Device([5e9], drives={"d0": 0})
        >>> abs(schedule.unitary(device)).round(6).tolist()
        [[0.0, 1.0], [1.0, 0.0]]
    """

    def __init__(self) -> None:
        self._frames: dict[str, _State] = {}
        self._plays: list = []  # (frame name, start, waveform, phase)

    def _state(self, frame: Frame) -> _State:
        if frame.name not in self._frames:
            self._frames[frame.name] = _State(
                frame, phase=frame.phase, frequencies=[(0.0, frame.frequency)]
            )
        return self._frames[frame.name]

    @property
    def duration(self) -> float:
        """Time at which the last frame is done, in seconds."""
        return max((s.clock for s in self._frames.values()), default=0.0)

    def play(self, frame: Frame, waveform: Waveform) -> None:
        """Send a waveform on a frame."""
        state = self._state(frame)
        self._plays.append((frame.name, state.clock, waveform, state.phase))
        state.clock += waveform.duration

    def delay(self, duration: float, *frames: Frame) -> None:
        """Let frames wait."""
        if not duration >= 0:
            raise ValueError(f"a duration must be 0 or more, got {duration}")
        for frame in frames:
            self._state(frame).clock += duration

    def barrier(self, *frames: Frame) -> None:
        """Make all frames wait for the latest of them."""
        states = [self._state(f) for f in frames]
        latest = max((s.clock for s in states), default=0.0)
        for state in states:
            state.clock = latest

    def shift_phase(self, frame: Frame, angle: float) -> None:
        """Add to the phase of a frame (a virtual Z rotation)."""
        state = self._state(frame)
        state.phase += angle
        state.shift += angle

    def set_phase(self, frame: Frame, angle: float) -> None:
        """Set the phase of a frame."""
        self.shift_phase(frame, angle - self._state(frame).phase)

    def shift_frequency(self, frame: Frame, change: float) -> None:
        """Change the frequency of a frame by ``change`` Hz from now on."""
        state = self._state(frame)
        state.frequencies.append((state.clock, state.frequencies[-1][1] + change))

    def set_frequency(self, frame: Frame, frequency: float) -> None:
        """Set the frequency of a frame from now on."""
        state = self._state(frame)
        state.frequencies.append((state.clock, frequency))

    def unitary(self, device: Device, dt: float = 0.1e-9) -> np.ndarray:
        """What the schedule does to the qubits of ``device``.

        The time is cut into steps of at most ``dt`` seconds, and also wherever
        a pulse starts or ends. Qubit 0 is the most significant bit.

        Raises:
            ValueError: For a port the device does not have, frames of one qubit
                with different phase shifts, ``dt`` not positive, more than 8
                qubits, or more than 2 million time steps.
        """
        total = np.eye(2 ** len(device.frequencies), dtype=complex)
        for _, hamiltonians in self._intervals(device, dt):
            if hamiltonians is None:  # nothing plays
                continue
            values, vectors, width = hamiltonians
            for value, vector in zip(values, vectors, strict=True):
                total = (vector * np.exp(-1j * value * width)) @ (
                    vector.conj().T @ total
                )
        virtual = self._virtual_z(device)
        return virtual[:, None] * total

    def density_matrix(
        self,
        device: Device,
        collapse: Sequence = (),
        dt: float = 0.1e-9,
        initial=None,
    ) -> np.ndarray:
        r"""The state after the schedule, with the qubits losing information.

        Solves the Lindblad equation (see :mod:`qcml.lindblad`). In every time
        step the pulses act as in :meth:`unitary`, with half a step of decay
        before and after (*Strang splitting*, error of order ``dt**2``). While
        nothing plays, the decay is exact.

        Args:
            device: The simulated hardware.
            collapse: ``(operator, qubit)`` pairs: 2 by 2 collapse operators in
                :math:`1/\sqrt{\mathrm{second}}`, in the frame that turns with
                the qubit, see :func:`qcml.lindblad.relaxation_operators`.
            dt: Largest time step in seconds.
            initial: State vector or density matrix to start from (default: all
                qubits 0).

        Raises:
            ValueError: As :meth:`unitary`; also for operators or an initial
                state that do not fit.
        """
        n = len(device.frequencies)
        per_qubit: dict[int, list] = {}
        for operator, qubit in collapse:
            if qubit not in range(n) or np.shape(operator) != (2, 2):
                raise ValueError(f"a collapse operator is 2 by 2, on a qubit below {n}")
            per_qubit.setdefault(qubit, []).append(operator)
        intervals = self._intervals(device, dt)
        size = 2**n
        if initial is None:
            initial = np.eye(size)[0]
        rho = np.array(initial, dtype=complex)
        if rho.shape == (size,):
            rho = np.outer(rho, rho.conj())
        if rho.shape != (size, size):
            raise ValueError(f"initial must have {size} entries or be square")
        rho = rho.reshape((2,) * (2 * n))
        cache: dict = {}

        def decay(rho, seconds: float):
            if not seconds:
                return rho
            if seconds not in cache:
                cache[seconds] = [
                    (lindblad_channel(None, operators, seconds).kraus, qubit)
                    for qubit, operators in per_qubit.items()
                ]
            for kraus, qubit in cache[seconds]:
                rho = sum(_apply(rho, k, (qubit,), n) for k in kraus)
            return rho

        pending = 0.0  # decay not yet applied
        for seconds, hamiltonians in intervals:
            if hamiltonians is None:
                pending += seconds
                continue
            values, vectors, width = hamiltonians
            for value, vector in zip(values, vectors, strict=True):
                rho = decay(rho, pending + width / 2)
                pending = width / 2
                step = (vector * np.exp(-1j * value * width)) @ vector.conj().T
                rho = (step @ rho.reshape(size, size) @ step.conj().T).reshape(
                    rho.shape
                )
        rho = decay(rho, pending).reshape(size, size)
        virtual = self._virtual_z(device)
        return virtual[:, None] * rho * virtual.conj()

    def _ports(self, device: Device) -> tuple[dict, dict]:
        """For each frame the operators it drives and its qubit."""
        n = len(device.frequencies)
        operators, qubit_of = {}, {}
        for name, state in self._frames.items():
            port = state.frame.port
            if not port:  # only keeps time, see qcml.pulse.openpulse
                continue
            if port in device.drives:
                qubit_of[name] = device.drives[port]
                operators[name] = [
                    _embed(letter, (qubit_of[name],), n) for letter in "XY"
                ]
            elif port in device.couplers:
                qubits, word = device.couplers[port]
                imaginary = None
                if word.endswith("X"):
                    qubit_of[name] = qubits[-1]
                    imaginary = _embed(word[:-1] + "Y", qubits, n)
                operators[name] = [_embed(word, qubits, n), imaginary]
            else:
                raise ValueError(f"the device has no port {port!r}")

        return operators, qubit_of

    def _intervals(self, device: Device, dt: float):
        """Yields ``(seconds, None)`` while nothing plays, else
        ``(seconds, (eigenvalues, eigenvectors, width))`` of the Hamiltonians
        of consecutive steps of ``width`` seconds."""
        if not dt > 0:
            raise ValueError(f"dt must be a positive time, got {dt}")
        n = len(device.frequencies)
        if n > 8:
            raise ValueError(f"at most 8 qubits can be simulated, got {n}")
        operators, qubit_of = self._ports(device)

        def detuning(name: str, times: np.ndarray) -> np.ndarray:
            """``2 pi`` times the integral of ``f_frame - f_qubit`` up to ``times``."""
            if name not in qubit_of:
                return np.zeros_like(times)
            resonance = device.frequencies[qubit_of[name]]
            history = self._frames[name].frequencies
            total = np.zeros_like(times)
            ends = [start for start, _ in history[1:]] + [np.inf]
            for (start, frequency), end in zip(history, ends, strict=True):
                total += (frequency - resonance) * np.clip(
                    times - start, 0, end - start
                )
            return 2 * np.pi * total

        edges = sorted(
            {0.0, self.duration}
            | {start for _, start, _, _ in self._plays}
            | {start + w.duration for _, start, w, _ in self._plays}
        )
        done = 0
        batch = max(1, 2**20 // 4**n)  # steps held in memory at once
        for left, right in zip(edges, edges[1:], strict=False):
            active = [
                play
                for play in self._plays
                if play[1] <= (left + right) / 2 < play[1] + play[2].duration
            ]
            if right - left < 1e-15:
                continue
            if not active:
                yield right - left, None
                continue
            steps = max(1, int(np.ceil((right - left) / dt)))
            done += steps
            if done > _MAX_STEPS:
                raise ValueError(
                    f"the schedule needs more than {_MAX_STEPS} time steps; "
                    "use a larger dt"
                )
            width = (right - left) / steps
            for first in range(0, steps, batch):
                numbers = np.arange(first, min(first + batch, steps))
                times = left + width * (numbers + 0.5)
                hamiltonians = np.zeros((len(numbers), 2**n, 2**n), dtype=complex)
                for name, start, waveform, phase in active:
                    drive = waveform.samples(times - start) * np.exp(
                        1j * (phase + detuning(name, times))
                    )
                    x, y = operators[name]
                    scale = np.pi * device.rabi_rate
                    hamiltonians += scale * drive.real[:, None, None] * x
                    if y is not None:
                        hamiltonians += scale * drive.imag[:, None, None] * y
                values, vectors = np.linalg.eigh(hamiltonians)
                yield width * len(numbers), (values, vectors, width)

    def _virtual_z(self, device: Device) -> np.ndarray:
        """The diagonal of the rotation that the phase shifts stand for."""
        n = len(device.frequencies)
        _, qubit_of = self._ports(device)
        # Virtual Z: undo the turned axes, once per qubit.
        shifts: dict[int, float] = {}
        played = {name for name, *_ in self._plays}
        for name, qubit in qubit_of.items():
            shift = self._frames[name].shift
            if name not in played and not shift:
                continue  # a frame that did nothing
            other = shifts.setdefault(qubit, shift)
            if not np.isclose(np.exp(1j * other), np.exp(1j * shift)):
                raise ValueError(
                    f"two frames of qubit {qubit} have different phase shifts"
                )
        out = np.ones(2**n, dtype=complex)
        for qubit, shift in shifts.items():
            out *= np.exp(0.5j * shift * np.real(np.diag(_embed("Z", (qubit,), n))))
        return out


def _embed(word: str, qubits: Sequence[int], n: int) -> np.ndarray:
    letters = dict(zip(qubits, word, strict=True))
    out = np.eye(1)
    for q in range(n):
        out = np.kron(out, _PAULI[letters.get(q, "I")])
    return out
