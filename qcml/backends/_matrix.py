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
"""Shared part of the backends that multiply the state by qcml's gate matrices.

Using :func:`qcml.circuits.matrices.gate_matrix` for every gate means that no
library's own sign or ordering conventions can change the meaning of a circuit.
These backends return values only: no gradients.
"""

from __future__ import annotations

from abc import abstractmethod

import numpy as np

from qcml.backends.base import Backend
from qcml.circuits import Circuit
from qcml.circuits.ir import rows
from qcml.circuits.matrices import gate_matrix


class MatrixBackend(Backend):
    """A backend that only needs to multiply a state vector by small matrices."""

    @abstractmethod
    def _run(self, n: int, start: np.ndarray, gates: list) -> np.ndarray:
        """The state after ``gates`` = ``[(matrix, qubits), ...]`` on ``start``.

        ``start`` and the result are vectors with qubit 0 as the most
        significant bit, and the first qubit of a gate is the most significant
        bit of its matrix.
        """

    def state(self, circuit: Circuit, params=None):
        """See :meth:`Backend.state`."""
        circuit.require_static()
        params = np.asarray(circuit.check_params(params), dtype=float)
        batch, batched = rows(circuit.resolved(params), params)
        states = [self._one(circuit.n_qubits, gates) for gates in batch]
        return np.stack(states) if batched else states[0]

    def _one(self, n: int, gates: list) -> np.ndarray:
        start = np.zeros((2,) * n, dtype=complex)
        start[(0,) * n] = 1
        matrices, phase = [], 1.0 + 0j
        for name, qubits, *values in gates:
            if name == "amplitudes":
                index = [slice(None) if q in qubits else 0 for q in range(n)]
                block = np.asarray(values[0]).reshape((2,) * len(qubits))
                start[(0,) * n] = 0
                start[tuple(index)] = block.transpose(np.argsort(qubits))
            elif name == "gphase":
                phase *= np.exp(1j * float(values[0]))
            elif name not in ("delay", "barrier"):  # no effect on an ideal state
                matrices.append((gate_matrix(name, len(qubits), values), qubits))
        start = start.reshape(-1)
        if matrices:
            start = self._run(n, start, matrices)
        return phase * np.asarray(start)
