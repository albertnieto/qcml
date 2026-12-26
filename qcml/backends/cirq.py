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
"""The Cirq backend (optional: ``pip install "qcml[cirq]"``).

Returns values only: no gradients.
"""

from __future__ import annotations

import cirq
import numpy as np

from qcml.backends._matrix import MatrixBackend


class CirqBackend(MatrixBackend):
    """State vectors from Cirq's simulator, in double precision."""

    name = "cirq"

    def _run(self, n, start, gates):
        wires = cirq.LineQubit.range(n)
        circuit = cirq.Circuit(
            cirq.MatrixGate(matrix).on(*[wires[q] for q in qubits])
            for matrix, qubits in gates
        )
        simulator = cirq.Simulator(dtype=np.complex128)
        result = simulator.simulate(circuit, qubit_order=wires, initial_state=start)
        return result.final_state_vector
