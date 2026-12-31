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
        ({"leakage": np.array([0.1, 0.2])}, "leakage"),
        ({"readout": "0.1"}, "readout"),
    ],
)
def test_a_probability_that_is_not_a_number_is_named(kwargs, name):
    with pytest.raises(ValueError, match=f"^{name} must be a number from 0 to 1"):
        NoiseModel(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "name"),
    [
        ({"detuning": [1.0, 2.0]}, "detuning"),
        ({"detuning": "1"}, "detuning"),
        ({"two_qubit_zz": (0.1,)}, "two_qubit_zz"),
        ({"two_qubit_zz": np.array([0.1, 0.2])}, "two_qubit_zz"),
        ({"t1": "5"}, "t1"),
        ({"t1": 1.0, "t2": ["1"]}, "t2"),
        ({"t1": [[1.0, 2.0]]}, "t1"),
    ],
)
def test_a_time_or_systematic_error_that_is_not_a_number_is_named(kwargs, name):
    with pytest.raises(ValueError, match=f"^{name} must be "):
        NoiseModel(**kwargs)


def test_numpy_numbers_are_still_taken():
    NoiseModel(
        detuning=np.float64(1.0),
        two_qubit_zz=np.array(0.1),
        t1=[np.float32(1.0), None],
    )
