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
"""A backend may do the heavy step of noisy runs itself."""

from __future__ import annotations

import numpy as np
import pytest

from qcml.backends import check_backend
from qcml.backends.pennylane import PennyLaneBackend
from qcml.circuits import Circuit
from qcml.noise import NoiseModel


class OwnKraus(PennyLaneBackend):
    """Builds the full matrices: slow, but written independently."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def apply_kraus(self, rho, kraus, qubits):
        self.calls += 1
        assert rho.dtype == complex
        rho.setflags(write=False)
        n = len(rho).bit_length() - 1
        k = len(qubits)
        rest = [q for q in range(n) if q not in qubits]
        out = np.zeros_like(rho)
        for matrix in kraus:
            full = np.kron(matrix, np.eye(2 ** (n - k)))
            # qubit order (qubits, rest) back to 0, 1, ...
            order = np.argsort([*qubits, *rest])
            full = full.reshape((2,) * (2 * n))
            full = full.transpose([*order, *(order + n)]).reshape(len(rho), len(rho))
            out += full @ rho @ full.conj().T
        return out


def test_the_backends_step_is_used_and_checked():
    backend = OwnKraus()
    check_backend(backend)
    assert backend.calls > 10


def test_it_gives_the_same_noisy_results():
    circuit = Circuit(2, [("h", (0,)), ("cx", (0, 1)), ("measure", (1,), 0)])
    noise = NoiseModel(depolarizing=0.1, readout=0.05)
    mine = OwnKraus().bit_probabilities(circuit, noise=noise)
    assert mine == pytest.approx(
        PennyLaneBackend().bit_probabilities(circuit, noise=noise)
    )


def test_a_wrong_step_is_found():
    class Wrong(PennyLaneBackend):
        def apply_kraus(self, rho, kraus, qubits):
            return super().apply_kraus(rho, kraus[:1], qubits)

    with pytest.raises(ValueError, match="noise"):
        check_backend(Wrong())
