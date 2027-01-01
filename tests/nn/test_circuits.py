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

from qcml.backends import get_backend
from qcml.circuits import (
    ENCODINGS,
    ORDERINGS,
    Circuit,
    amplitude_order,
    get_ansatz,
    get_encoding,
    pauli_string_observables,
)


@pytest.mark.parametrize("name", ORDERINGS)
def test_ordering_is_a_permutation(name):
    assert sorted(amplitude_order(name, 8)) == list(range(64))


# The upper left 4 x 4 pixels of Figure 11 of arXiv:2506.20355v2, for an 8 x 8 image.
FIGURE_11 = {
    "flat": [[0, 1, 2, 3], [8, 9, 10, 11]],
    "square": [[0, 1, 8, 9], [2, 3, 10, 11], [4, 5, 12, 13], [6, 7, 14, 15]],
    "vertical_horizontal": [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [8, 9, 10, 11],
        [12, 13, 14, 15],
    ],
}


@pytest.mark.parametrize("name", sorted(FIGURE_11))
def test_ordering_against_the_figure(name):
    drawn = np.array(FIGURE_11[name])
    positions = amplitude_order(name, 8).reshape(8, 8)
    if name != "flat":  # documented: the transpose of the figure
        positions = positions.T
    np.testing.assert_array_equal(positions[: len(drawn), :4], drawn)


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


def _written_out(name, x):
    """The gates that each docstring of ``encodings`` names, for one data point."""
    n = len(x)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    h = [("h", (q,)) for q in range(n)]
    ry = [("ry", (q,), x[q]) for q in range(n)]
    rz = [("rz", (q,), x[q]) for q in range(n)]
    if name == "iqp":
        return h + rz + [("rzz", (i, j), x[i] * x[j]) for i, j in pairs]
    if name == "nqe":
        angles = [(np.pi - x[i]) * (np.pi - x[j]) for i, j in pairs]
        return h + rz + [("rzz", p, a) for p, a in zip(pairs, angles, strict=True)]
    if name == "ring":
        there = [("cx", (q, (q + 1) % n)) for q in range(n)]
        back = [("cx", ((q + 1) % n, q)) for q in range(n)]
        return h + ry + there + ry + back
    return h + ry + [("cx", pair) for pair in pairs] + rz  # waterfall


@pytest.mark.parametrize("layers", [1, 2])
@pytest.mark.parametrize("name", ["iqp", "nqe", "ring", "waterfall"])
def test_encoding_is_the_written_circuit(name, layers):
    x = np.array([0.3, 1.1, 2.4])

    @qml.qnode(qml.device("default.qubit", wires=3))
    def circuit():
        get_encoding(name)(x[None], range(3), layers, None)
        return qml.state()

    expected = get_backend("qcml").state(Circuit(3, _written_out(name, x) * layers))
    overlap = abs(np.vdot(np.asarray(circuit()).reshape(-1), expected))
    assert overlap == pytest.approx(1.0, abs=1e-12)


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
