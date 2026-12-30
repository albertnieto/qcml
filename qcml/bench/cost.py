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
"""What a benchmark run costs: memory and circuits.

Used by ``run_benchmark(cost=True)``.
"""

from __future__ import annotations

import math
import os
import threading
from pathlib import Path

import numpy as np

from qcml.backends import get_backend
from qcml.backends.base import Backend
from qcml.circuits import Circuit

__all__ = ["CountingBackend", "PeakMemory"]

_STATM = Path("/proc/self/statm")


class PeakMemory:
    """How much the memory of this process grows inside a ``with`` block.

    The memory is looked at every ``interval`` seconds, so a very short peak can
    be missed. Memory that the process already held from earlier work and uses
    again is not counted. ``megabytes`` is ``nan`` where ``/proc`` is missing
    (macOS, Windows).
    """

    def __init__(self, interval: float = 0.005):
        self.interval = interval
        self.megabytes = float("nan")

    def _now(self) -> float:
        pages = int(_STATM.read_text().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / 2**20

    def __enter__(self) -> PeakMemory:
        if not _STATM.exists():
            return self
        self._start = self._highest = self._now()
        self._done = threading.Event()

        def watch() -> None:
            while not self._done.wait(self.interval):
                self._highest = max(self._highest, self._now())

        self._thread = threading.Thread(target=watch, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *error) -> None:
        if not _STATM.exists():
            return
        self._done.set()
        self._thread.join()
        self.megabytes = max(self._highest, self._now()) - self._start


class CountingBackend(Backend):
    """Passes everything on to another backend and counts the circuits.

    Attributes:
        circuit_runs: Circuits whose result was asked for; a table of parameters
            is one circuit per row. A simulator gives the exact kernel from one
            state per sample; a real computer needs one circuit per pair of
            samples. A backend with its own gradients counts one per row for them.
        n_qubits: Qubits of the widest circuit.
        n_gates: Gates of the longest circuit.

    Example:
        >>> from qcml.circuits import Circuit
        >>> counted = CountingBackend("pennylane")
        >>> bell = Circuit(2, [("h", (0,)), ("cx", (0, 1))])
        >>> probs = counted.probabilities(bell)
        >>> counted.circuit_runs, counted.n_qubits, counted.n_gates
        (1, 2, 2)
    """

    def __init__(self, inner):
        self.inner = get_backend(inner) if isinstance(inner, str) else inner
        self.name = self.inner.name
        self.circuit_runs = 0
        self.n_qubits = 0
        self.n_gates = 0

    def __copy__(self):
        return self  # scikit-learn copies estimators; the count stays one

    def __deepcopy__(self, memo):
        return self

    def __getattr__(self, name: str):
        # what only some backends have, such as the batches of a real computer
        if name == "inner":  # not set yet
            raise AttributeError(name)
        value = getattr(self.inner, name)
        if name == "overlaps":

            def overlaps(circuits1, circuits2, *args, **kwargs):
                for circuit in (*circuits1, *circuits2):
                    self._size(circuit)
                self.circuit_runs += len(circuits1) * len(circuits2)
                return value(circuits1, circuits2, *args, **kwargs)

            return overlaps
        if name == "expectations":

            def expectations(circuits, *args, **kwargs):
                for circuit in circuits:
                    self._size(circuit)
                self.circuit_runs += len(circuits)
                return value(circuits, *args, **kwargs)

            return expectations
        return value

    def _size(self, circuit: Circuit) -> None:
        self.n_qubits = max(self.n_qubits, circuit.n_qubits)
        self.n_gates = max(self.n_gates, len(circuit.gates))

    def _count(self, method: str, circuit: Circuit, *args, **kwargs):
        self._size(circuit)
        place = 1 if method in ("expectation", "gradient") else 0  # after circuit
        params = kwargs.get("params", args[place] if len(args) > place else None)
        table = method not in ("objective", "expectation_objective")
        rows = np.shape(params)[:-1] if table and params is not None else ()
        self.circuit_runs += math.prod(rows)
        return getattr(self.inner, method)(circuit, *args, **kwargs)

    @property
    def _own_gradients(self) -> bool:
        return self.inner._own_gradients

    def measured_values(self, circuit, params, measured):
        if type(self.inner).measured_values is Backend.measured_values:
            return super().measured_values(circuit, params, measured)
        return self._count("measured_values", circuit, params, measured)

    def weighted_gradient(self, circuit, params, measured, weights, wanted=None):
        if self._own_gradients:
            return self._count(
                "weighted_gradient", circuit, params, measured, weights, wanted
            )
        return super().weighted_gradient(circuit, params, measured, weights, wanted)

    def state(self, circuit, *args, **kwargs):
        return self._count("state", circuit, *args, **kwargs)

    def apply_kraus(self, circuit, *args, **kwargs):
        return self._count("apply_kraus", circuit, *args, **kwargs)

    def apply_channels(self, circuit, *args, **kwargs):
        return self._count("apply_channels", circuit, *args, **kwargs)

    def density_matrix(self, circuit, *args, **kwargs):
        return self._count("density_matrix", circuit, *args, **kwargs)

    def bit_probabilities(self, circuit, *args, **kwargs):
        return self._count("bit_probabilities", circuit, *args, **kwargs)

    def probabilities(self, circuit, *args, **kwargs):
        return self._count("probabilities", circuit, *args, **kwargs)

    def expectation(self, circuit, *args, **kwargs):
        return self._count("expectation", circuit, *args, **kwargs)

    def sample(self, circuit, *args, **kwargs):
        return self._count("sample", circuit, *args, **kwargs)

    def objective(self, circuit, *args, **kwargs):
        return self._count("objective", circuit, *args, **kwargs)

    def expectation_objective(self, circuit, *args, **kwargs):
        return self._count("expectation_objective", circuit, *args, **kwargs)

    def gradient(self, circuit, *args, **kwargs):
        return self._count("gradient", circuit, *args, **kwargs)
