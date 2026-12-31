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
"""Checks of :class:`qcml.visualization.quantum_state.QuantumState`."""

from __future__ import annotations

import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("qiskit")

import matplotlib.pyplot as plt

from qcml.visualization.quantum_state import QuantumState


@pytest.mark.parametrize("n", [1, 3, 5])
def test_from_string_takes_any_number_of_qubits(n):
    vector = [1 + 0j] + [0j] * (2**n - 1)
    assert QuantumState.from_string(str(vector)).num_qubits == n


@pytest.mark.parametrize("vector", [[1, 0, 0], [1, 0, 0, 0, 0, 0]])
def test_the_number_of_amplitudes_must_be_a_power_of_two(vector):
    from qcml.utils.exceptions import QuantumError

    with pytest.raises(QuantumError, match="power of 2"):
        QuantumState.from_complex_numbers(vector)
    with pytest.raises(QuantumError, match="power of 2"):
        QuantumState.from_string(str(vector))


@pytest.mark.parametrize("n", [2, 3, 5])
def test_circle_notation_has_one_circle_per_basis_state(n, monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)
    plt.close("all")
    vector = [0] * 2**n
    vector[1] = 1
    QuantumState.from_complex_numbers(vector).draw_circle_notation()
    labels = [t.get_text() for t in plt.gcf().axes[0].texts]
    assert labels == [f"|{i:0{n}b}⟩" for i in range(2**n)]
    plt.close("all")
