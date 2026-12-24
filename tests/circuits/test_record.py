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

"""Writing circuits with gate functions gives the same gate list."""

import pytest

from qcml.circuits import Circuit, Parameter, record


def test_records_the_same_circuit_as_the_list():
    def build(ops, weight):
        ops.h(0)
        ops.ry(weight, 1)
        ops.cx(0, 1)
        ops.u(0.1, 0.2, 0.3, 0)
        ops.gphase(0.5)
        ops.pauli_rot(0.4, "XZ", 0, 1)
        ops.controlled("ry", 0.7, controls=[0], targets=[1])

    assert record(build, n_qubits=2)(Parameter(0)) == Circuit(
        2,
        [
            ("h", (0,)),
            ("ry", (1,), Parameter(0)),
            ("cx", (0, 1)),
            ("u", (0,), 0.1, 0.2, 0.3),
            ("gphase", (), 0.5),
            ("pauli_rot", (0, 1), 0.4, "XZ"),
            ("controlled", (0, 1), 1, "ry", 0.7),
        ],
    )


def test_every_call_starts_an_empty_circuit():
    make = record(lambda ops: ops.x(0), n_qubits=1)
    assert make().gates == make().gates == (("x", (0,)),)


@pytest.mark.parametrize(
    ("build", "error", "message"),
    [
        (lambda ops: ops.nope(0), AttributeError, "nope"),
        (lambda ops: ops.ry(0), ValueError, "'ry' takes 1 value"),
        (lambda ops: ops.cx(0), ValueError, "'cx' takes 0 value"),
    ],
)
def test_mistakes(build, error, message):
    with pytest.raises(error, match=message):
        record(build, n_qubits=2)()
