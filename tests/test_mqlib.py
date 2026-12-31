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

"""The MQLib reader, against the objectives of MQLib computed by hand."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from qcml.mqlib import read_mqlib

TEXT = "# a comment\n3 4\n1 2 2.0\n2 3 -1.0\n1 1 5\n3 3 1\n"


def answers():
    return list(product((0, 1), repeat=3))


def test_maxcut(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text(TEXT)
    cut = [2 * (x[0] != x[1]) - (x[1] != x[2]) for x in answers()]
    values = read_mqlib(path, "maxcut").cost.diagonal()
    np.testing.assert_allclose(values, -np.array(cut))


def test_qubo(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text(TEXT)
    value = [5 * a + c + 2 * 2.0 * a * b - 2 * 1.0 * b * c for a, b, c in answers()]
    values = read_mqlib(path, "qubo").cost.diagonal()
    np.testing.assert_allclose(values, -np.array(value))


@pytest.mark.parametrize(
    ("text", "problem", "match"),
    [
        ("2 1\n1 2 1\n", "tsp", "problem must be"),
        ("2 2\n1 2 1\n", "qubo", "expected 2 lines"),
        ("2 1\n1 3 1\n", "maxcut", "outside"),
    ],
)
def test_errors(tmp_path, text, problem, match):
    path = tmp_path / "a.txt"
    path.write_text(text)
    with pytest.raises(ValueError, match=match):
        read_mqlib(path, problem)
