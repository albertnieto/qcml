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

"""Cutting a circuit in two and putting the results back together."""

import numpy as np
import pytest

from qcml.backends import get_backend
from qcml.circuits import Circuit, Parameter
from qcml.cutting import cut_expectation
from qcml.problems import transverse_field_ising


def backend():
    return get_backend("pennylane")


def layered(n, cuts_gate, angle=0.7):
    gates = [("ry", (q,), 0.3 + 0.4 * q) for q in range(n)]
    gates += [("cx", (0, 1)), ("cx", (2, 3))]
    crossing = (cuts_gate, (1, 2), angle) if cuts_gate == "rzz" else (cuts_gate, (1, 2))
    gates += [crossing, *[("rx", (q,), 0.2 * (q + 1)) for q in range(n)]]
    return Circuit(n, gates)


@pytest.mark.parametrize("gate", ["rzz", "cz", "cx"])
def test_one_cut_gives_the_uncut_value(gate):
    circuit = layered(4, gate)
    observable = [("ZZZZ", 1.0), ("XIIX", 0.5), ("IZYI", -0.3), ("IIII", 2.0)]
    result = cut_expectation(circuit, observable, [0, 1])
    assert result.value == pytest.approx(
        float(backend().expectation(circuit, observable)), abs=1e-10
    )
    assert result.n_cuts == 1
    # the pieces really are smaller than the whole circuit
    assert result.widths == (2, 2)


def test_two_cuts_and_parameters():
    gates = [("ry", (q,), Parameter(q)) for q in range(4)]
    gates += [("rzz", (0, 2), Parameter(4)), ("h", (1,)), ("cz", (3, 1))]
    circuit = Circuit(4, gates)
    params = np.array([0.1, 0.9, 1.7, -0.6, 1.2])
    hamiltonian = transverse_field_ising(4)
    result = cut_expectation(circuit, hamiltonian, [0, 1], params=params)
    assert result.value == pytest.approx(
        float(backend().expectation(circuit, hamiltonian, params)), abs=1e-10
    )
    assert result.n_cuts == 2
    assert result.sampling_overhead > 1


def test_no_crossing_gate_needs_no_cut():
    circuit = Circuit(2, [("h", (0,)), ("x", (1,))])
    result = cut_expectation(circuit, [("XZ", 1.0)], [0])
    assert (result.value, result.n_cuts, result.sampling_overhead) == (
        pytest.approx(-1),
        0,
        1.0,
    )


@pytest.mark.parametrize(
    ("gates", "partition", "message"),
    [
        ([("swap", (0, 1))], [0], "cannot be cut"),
        ([("cz", (0, 1))] * 5, [0], "at most"),
        ([("h", (0,))], [], "partition"),
        ([("h", (0,))], [0, 1], "partition"),
        ([("measure", (0,), 0)], [0], "measurement"),
    ],
)
def test_mistakes(gates, partition, message):
    with pytest.raises(ValueError, match=message):
        cut_expectation(Circuit(2, gates), [("ZZ", 1.0)], partition)
