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

    Raises:
        ValueError: If a probability is outside ``[0, 1]``.
    """

    depolarizing: float = 0.0
    two_qubit_depolarizing: float | None = None
    amplitude_damping: float = 0.0
    readout: float = 0.0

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
            g = self.amplitude_damping
            out.append(
                [
                    np.array([[1, 0], [0, np.sqrt(1 - g)]]),
                    np.array([[0, np.sqrt(g)], [0, 0]]),
                ]
            )
        return out
