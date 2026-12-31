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
"""Checks of the messages of :class:`qcml.noise.NoiseModel` for wrong arguments."""

from __future__ import annotations

import numpy as np
import pytest

from qcml.noise import GateError, NoiseModel, depolarizing_channel


@pytest.mark.parametrize(
    ("kwargs", "name"),
    [
        ({"depolarizing": [GateError(depolarizing_channel(0.05))]}, "depolarizing"),
        ({"depolarizing": [0.01, 0.02]}, "depolarizing"),
        ({"two_qubit_depolarizing": "0.1"}, "two_qubit_depolarizing"),
        ({"amplitude_damping": None}, "amplitude_damping"),
        ({"leakage": np.array([0.1, 0.2])}, "leakage"),
        ({"readout": "0.1"}, "readout"),
    ],
)
def test_a_probability_that_is_not_a_number_is_named(kwargs, name):
    with pytest.raises(ValueError, match=f"^{name} must be a number from 0 to 1"):
        NoiseModel(**kwargs)
