# Copyright 2026 Albert Nieto

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Circuit rejects values that cannot be simulated (issue #19)."""

from __future__ import annotations

import numpy as np
import pytest

from qcml.circuits import Circuit, Parameter


@pytest.mark.parametrize(
    ("gate", "message"),
    [
        (("h", (0.5,)), "integers"),
        (("h", 0), "tuple"),
        (("h", "0"), "tuple"),
        (("rx", (0,), "a"), "finite numbers"),
        (("rx", (0,), float("nan")), "finite numbers"),
        (("u", (0,), 0.1, float("inf"), 0.2), "finite numbers"),
        (("pauli_rot", (0,), float("nan"), "X"), "finite numbers"),
        (("rx", (0,), np.array([0.1, np.nan])), "finite numbers"),
    ],
)
def test_invalid_gates_are_rejected(gate, message):
    with pytest.raises(ValueError, match=message):
        Circuit(2, [gate])


def test_valid_values_still_work():
    Circuit(2, [("h", [np.int64(0)]), ("rx", (1,), 1), ("ry", (1,), Parameter(0))])
    Circuit(1, [("rz", (0,), np.array([0.1, 0.2]))])


def test_nan_parameters_are_rejected_when_the_circuit_runs():
    circuit = Circuit(1, [("rx", (0,), Parameter(0))])
    with pytest.raises(ValueError, match="finite"):
        circuit.resolved([np.nan])
