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
"""What a quantum computer must offer to :class:`~qcml.hardware.HardwareBackend`."""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod

import numpy as np

from qcml.backends import get_backend
from qcml.circuits import Circuit
from qcml.noise import NoiseModel

__all__ = ["Device", "SimulatedDevice"]


class Device(ABC):
    """A computer that runs circuits and returns counts.

    Results are bit strings with qubit 0 leftmost, as everywhere in qcml.
    """

    name: str
    max_circuits: int = 100
    """Most circuits in one job; longer lists are split."""
    seconds_per_shot: float | None = None
    """A rough time for one shot, used only to estimate before sending."""

    @abstractmethod
    def compile(self, circuit: Circuit):
        """The circuit in the device's own form, with all qubits measured."""

    @abstractmethod
    def submit(self, compiled: list, shots: int) -> str:
        """Send one job and return its id."""

    @abstractmethod
    def status(self, job_id: str) -> str:
        """``"waiting"``, ``"done"``, ``"failed"`` or ``"unknown"`` (no such job)."""

    @abstractmethod
    def counts(self, job_id: str) -> list[dict[str, int]]:
        """The counts of a finished job, one ``{bits: times}`` per circuit."""


class SimulatedDevice(Device):
    """A pretend quantum computer, for trying things out without an account.

    Args:
        noise: Errors of the pretend machine (default: none).
        seed: Seed of the measurement results.
        backend: The simulator that computes the probabilities.

    Example:
        >>> from qcml.circuits import Circuit
        >>> from qcml.hardware import HardwareBackend, SimulatedDevice
        >>> backend = HardwareBackend(SimulatedDevice(seed=0), shots=1000)
        >>> bell = Circuit(2, [("h", (0,)), ("cx", (0, 1))])
        >>> probs = backend.probabilities(bell)
        >>> float(probs[1] + probs[2]), bool(abs(probs[0] - 0.5) < 0.05)
        (0.0, True)
    """

    name = "simulated"

    def __init__(
        self,
        noise: NoiseModel | None = None,
        seed: int = 0,
        backend: str = "pennylane",
    ):
        self.noise = noise
        self.seed = seed
        self.backend = get_backend(backend)
        self._jobs: dict[str, list[dict[str, int]]] = {}
        self._runs = 0

    def compile(self, circuit: Circuit):
        return circuit

    def submit(self, compiled: list, shots: int) -> str:
        results = []
        for circuit in compiled:
            probs = np.asarray(
                self.backend.probabilities(circuit, noise=self.noise), dtype=float
            )
            rng = np.random.default_rng([self.seed, self._runs])
            self._runs += 1
            times = rng.multinomial(shots, probs / probs.sum())
            results.append(
                {
                    format(i, f"0{circuit.n_qubits}b"): int(times[i])
                    for i in np.flatnonzero(times)
                }
            )
        job_id = uuid.uuid4().hex
        self._jobs[job_id] = results
        return job_id

    def status(self, job_id: str) -> str:
        return "done" if job_id in self._jobs else "unknown"

    def counts(self, job_id: str) -> list[dict[str, int]]:
        return self._jobs[job_id]
