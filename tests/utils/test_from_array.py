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
"""Checks of :mod:`qcml.utils.visualization.from_array`."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("IPython")
pytest.importorskip("qiskit")

from qcml.utils.visualization.from_array import complex_matrix_to_string


def test_every_imaginary_part_is_written_with_i():
    out = complex_matrix_to_string(np.array([1 + 0.5j, 1 - 0.5j, -0.5j]))
    assert list(out) == ["1.0000 + 0.5000i", "1.0000 - 0.5000i", "-0.5000i"]
