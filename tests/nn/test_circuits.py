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

import numpy as np
import pennylane as qml
import pytest

from qcml.circuits import (
    ENCODINGS,
    ORDERINGS,
    amplitude_order,
    get_ansatz,
    get_encoding,
    pauli_string_observables,
)


@pytest.mark.parametrize("name", ORDERINGS)
def test_ordering_is_a_permutation(name):
    assert sorted(amplitude_order(name, 8)) == list(range(64))


def test_ordering_errors():
    with pytest.raises(ValueError, match="ordering"):
        amplitude_order("spiral", 8)
    with pytest.raises(ValueError, match="divisible by 4"):
        amplitude_order("square", 6)


@pytest.mark.parametrize("name", sorted(set(ENCODINGS) - {"angle_z"}))
def test_encoding_depends_on_data(name):
    encode = get_encoding(name)
    weights = None
    if name.startswith("qaoa"):
        weights = np.full(qml.QAOAEmbedding.shape(n_layers=1, n_wires=3), 0.4)

    @qml.qnode(qml.device("default.qubit", wires=3))
    def circuit(x):
        encode(x, range(3), 1, weights)
        return qml.density_matrix(range(3))

    a = circuit(np.array([[0.1, 0.5, 0.9]]))
    b = circuit(np.array([[1.3, 0.2, 2.1]]))
    assert not np.allclose(a, b)


def test_pauli_strings_are_distinct_and_seeded():
    first = pauli_string_observables(range(3), 10, seed=1)
    assert len({str(o) for o in first}) == 10
    assert [str(o) for o in first] == [
        str(o) for o in pauli_string_observables(range(3), 10, seed=1)
    ]
    with pytest.raises(ValueError, match="Pauli strings"):
        pauli_string_observables(range(1), 4)


@pytest.mark.parametrize(
    ("name", "n_parameters"),
    # Parameter counts of arXiv:2506.20355 (10 qubits).
    [("two_kernels", 184), ("two_design", 190)],
)
def test_weight_counts(name, n_parameters):
    shape = get_ansatz(name).shape(10, 10)
    assert int(np.prod(shape)) == n_parameters


def test_unknown_names():
    with pytest.raises(ValueError, match="encoding"):
        get_encoding("nope")
    with pytest.raises(ValueError, match="ansatz"):
        get_ansatz("nope")
