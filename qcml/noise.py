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

"""A simple model of the errors of a real quantum computer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _damping(probability: float) -> list[np.ndarray]:
    return [
        np.array([[1, 0], [0, np.sqrt(1 - probability)]]),
        np.array([[0, np.sqrt(probability)], [0, 0]]),
    ]


@dataclass(frozen=True)
class NoiseModel:
    """Errors added while simulating.

    After each gate, every qubit it acts on suffers the errors below.

    Args:
        depolarizing: Probability ``p`` after a one-qubit gate: an ``X``, ``Y``
            or ``Z`` error, each with chance ``p / 3``.
        two_qubit_depolarizing: The same after a gate on two or more qubits
            (default: ``depolarizing``).
        amplitude_damping: Probability that an excited qubit (``1``) falls to
            ``0``.
        readout: Probability that a measurement reports the wrong bit.
        t1: Time in seconds in which an excited qubit mostly decays (relaxation).
        t2: Time in which a superposition mostly loses its phase (at most
            ``2 * t1``; default ``2 * t1``). ``t1`` and ``t2`` act only during
            ``delay``; gates take no time in this model.
        two_qubit_zz: A systematic error: every gate on two qubits is followed
            by ``rzz`` with this angle (in radians).
        detuning: A systematic error: during ``delay`` every waiting qubit turns
            about Z by ``detuning`` radians per second.

    Raises:
        ValueError: If a probability is outside ``[0, 1]`` or a time does not
            fit.
    """

    depolarizing: float = 0.0
    two_qubit_depolarizing: float | None = None
    amplitude_damping: float = 0.0
    readout: float = 0.0
    t1: float | None = None
    t2: float | None = None
    two_qubit_zz: float = 0.0
    detuning: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "depolarizing",
            "two_qubit_depolarizing",
            "amplitude_damping",
            "readout",
        ):
            value = getattr(self, name)
            if value is not None and not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")
        for name in ("t1", "t2"):
            value = getattr(self, name)
            if value is not None and not value > 0:
                raise ValueError(f"{name} must be a positive time, got {value}")
        if self.t1 is not None and self.t2 is not None and self.t2 > 2 * self.t1:
            raise ValueError("t2 cannot be longer than 2 * t1")

    def delay_channels(self, duration: float) -> list[list[np.ndarray]]:
        """Kraus matrices for one qubit that waits ``duration`` seconds."""
        out = []
        if self.detuning:
            half = np.exp(-0.5j * self.detuning * duration)
            out.append([np.diag([half, half.conjugate()])])
        decay = 0.0 if self.t1 is None else duration / self.t1
        if decay:
            out.append(_damping(1 - np.exp(-decay)))
        if self.t2 is not None:
            # Damping already shrinks the phase by exp(-t / (2 t1)).
            flip = (1 - np.exp(-(duration / self.t2 - decay / 2))) / 2
            out.append(
                [np.sqrt(1 - flip) * np.eye(2), np.sqrt(flip) * np.diag([1, -1])]
            )
        return out

    def channels(self, n_qubits: int) -> list[list[np.ndarray]]:
        """Error channels, as Kraus matrices, for each qubit of a gate."""
        p = self.depolarizing
        if n_qubits > 1 and self.two_qubit_depolarizing is not None:
            p = self.two_qubit_depolarizing
        out = []
        if p:
            x = np.array([[0, 1], [1, 0]])
            y = np.array([[0, -1j], [1j, 0]])
            z = np.diag([1, -1])
            out.append(
                [np.sqrt(1 - p) * np.eye(2)] + [np.sqrt(p / 3) * m for m in (x, y, z)]
            )
        if self.amplitude_damping:
            out.append(_damping(self.amplitude_damping))
        return out
