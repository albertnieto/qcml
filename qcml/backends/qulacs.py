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
"""The Qulacs backend (optional: ``pip install "qcml[qulacs]"``).

Qulacs is a fast simulator written in C++. It numbers qubits the other way
round: its qubit 0 is the least significant bit. Returns values only: no
gradients.
"""

from __future__ import annotations

import numpy as np
import qulacs
from qulacs.gate import DenseMatrix

from qcml.backends._matrix import MatrixBackend


class QulacsBackend(MatrixBackend):
    """State vectors from Qulacs."""

    name = "qulacs"

    def _run(self, n, start, gates):
        state = qulacs.QuantumState(n)
        state.load(start)
        for matrix, qubits in gates:
            # Qulacs reads a gate's qubit list from the least significant bit.
            targets = [n - 1 - q for q in reversed(qubits)]
            DenseMatrix(targets, np.asarray(matrix)).update_quantum_state(state)
        return state.get_vector()
