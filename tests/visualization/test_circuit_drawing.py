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

"""Text drawings of circuits."""

import numpy as np
import pytest

from qcml.circuits import Circuit, Parameter
from qcml.visualization import draw_circuit


def drawn(n_qubits, gates, **options):
    return draw_circuit(Circuit(n_qubits, gates), **options)


def test_bell_pair():
    assert drawn(2, [("h", (0,)), ("cx", (0, 1))]) == ("q0: ─H─●─\n       │\nq1: ───X─")


def test_gates_that_fit_side_by_side_share_a_column():
    assert drawn(2, [("h", (0,)), ("x", (1,))]) == "q0: ─H─\n\nq1: ─X─"


def test_a_line_crossing_a_qubit_that_is_not_used():
    assert drawn(3, [("cz", (0, 2))]) == ("q0: ─●─\n     │\nq1: ─┼─\n     │\nq2: ─●─")


def test_values_and_parameters():
    text = drawn(
        1,
        [
            ("rx", (0,), 0.5),
            ("ry", (0,), Parameter(0)),
            ("rz", (0,), Parameter(1, 2.0, -1.0)),
            ("u", (0,), 1.0, 2.0, np.pi),
        ],
    )
    assert text == "q0: ─RX(0.5)─RY(θ0)─RZ(2θ1-1)─U(1,2,3.14)─"


@pytest.mark.parametrize(
    ("gate", "labels"),
    [
        (("swap", (0, 1)), ["×", "×"]),
        (("ccx", (0, 1, 2)), ["●", "●", "X"]),
        (("cp", (1, 0), 0.5), ["P(0.5)", "●"]),
        (("rzz", (0, 1), 0.5), ["RZZ(0.5)", "RZZ(0.5)"]),
        (("pauli_rot", (0, 1), 0.5, "XY"), ["RX(0.5)", "RY(0.5)"]),
        (("controlled", (0, 1, 2), 2, "h"), ["●", "●", "H"]),
        (("controlled", (2, 0, 1), 1, "swap"), ["×", "×", "●"]),
        (("unitary", (1, 0), np.eye(4)), ["U[1]", "U[0]"]),
        (("amplitudes", (0, 1), [1, 0, 0, 0]), ["ψ[0]", "ψ[1]"]),
        (("barrier", (0, 1)), ["░", "░"]),
        (("delay", (0,), 2e-7), ["DELAY(2e-07)"]),
        (("reset", (0,)), ["|0>"]),
        (("measure", (0,), 1), ["M→c1"]),
        (("gphase", (), 0.5), ["PHASE(0.5)"]),
    ],
)
def test_every_kind_of_gate(gate, labels):
    n = len(labels)
    rows = drawn(n, [gate]).split("\n")[::2]
    assert [row[4:].strip("─") for row in rows] == labels


def test_if_and_else_are_shown_with_their_gates():
    text = drawn(
        2,
        [
            ("measure", (0,), 0),
            ("if", (), ("==", ("bit", 0), ("const", 1)), [("x", (1,))], [("h", (1,))]),
        ],
    )
    top, _, bottom = text.split("\n")
    assert bottom[4:].replace("─", " ").split() == [
        "IF",
        "(c0==1)",
        "X",
        "ELSE",
        "H",
        "END",
    ]
    # The condition is drawn after the measurement it reads.
    assert top.index("M→c0") < top.index("IF")


def test_while_and_set():
    text = drawn(
        1,
        [
            ("set", (), 1, ("!", ("bit", 0))),
            ("while", (), ("bit", 1), [("x", (0,))]),
        ],
    )
    for part in ("c1=!c0", "WHILE c1", "X", "END"):
        assert part in text


def test_long_circuits_are_folded():
    text = drawn(1, [("h", (0,))] * 10, width=20)
    blocks = text.split("\n\n")
    assert len(blocks) > 1
    assert all(len(line) <= 20 for line in text.split("\n"))
    assert sum(block.count("H") for block in blocks) == 10


def test_names_line_up_for_many_qubits():
    lines = drawn(11, []).split("\n")[::2]
    assert lines[0] == "q0:  ─"
    assert lines[10] == "q10: ─"


def test_refuses_a_width_too_small():
    with pytest.raises(ValueError, match="width"):
        drawn(1, [], width=5)
