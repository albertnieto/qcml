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
"""The QuTiP backend (optional: ``pip install "qcml[qutip]"``).

QuTiP is a physics library. Each gate is expanded to a sparse operator on all
qubits and applied to the state. Returns values only: no gradients.
"""

from __future__ import annotations

import qutip

from qcml.backends._matrix import MatrixBackend


class QutipBackend(MatrixBackend):
    """State vectors from QuTiP."""

    name = "qutip"

    def _run(self, n, start, gates):
        state = qutip.Qobj(start, dims=[[2] * n, [1] * n])
        for matrix, qubits in gates:
            k = len(qubits)
            gate = qutip.Qobj(matrix, dims=[[2] * k, [2] * k])
            state = qutip.expand_operator(gate, [2] * n, list(qubits)) * state
        return state.full().reshape(-1)
