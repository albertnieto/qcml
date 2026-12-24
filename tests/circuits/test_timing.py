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

"""Delays, barriers and boxes, and decoherence while waiting."""

import numpy as np
import pytest

from qcml.backends import get_backend
from qcml.circuits import Circuit, from_openqasm3, to_openqasm3
from qcml.circuits.decompose import decompose
from qcml.circuits.resources import resources
from qcml.circuits.simplify import simplify
from qcml.noise import NoiseModel

HEADER = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\n'


def read(body, **kwargs):
    return from_openqasm3(HEADER + body, **kwargs)


@pytest.mark.parametrize("name", ["pennylane", "qiskit"])
def test_delay_and_barrier_do_nothing_without_noise(name):
    circuit = Circuit(
        2, [("h", (0,)), ("delay", (0, 1), 1e-6), ("barrier", (0, 1)), ("h", (0,))]
    )
    np.testing.assert_allclose(
        get_backend(name).state(circuit), [1, 0, 0, 0], atol=1e-12
    )
    assert circuit.inverse().gates[1] == ("barrier", (0, 1))


def test_delay_loses_the_state():
    backend = get_backend("pennylane")
    t1, t2, wait = 50e-6, 30e-6, 20e-6
    noise = NoiseModel(t1=t1, t2=t2)
    excited = Circuit(1, [("x", (0,)), ("delay", (0,), wait)])
    assert backend.probabilities(excited, noise=noise)[1] == pytest.approx(
        np.exp(-wait / t1)
    )
    plus = Circuit(1, [("h", (0,)), ("delay", (0,), wait)])
    assert backend.expectation(plus, [("X", 1.0)], noise=noise) == pytest.approx(
        np.exp(-wait / t2)
    )
    only_t2 = NoiseModel(t2=t2)
    assert backend.expectation(plus, [("X", 1.0)], noise=only_t2) == pytest.approx(
        np.exp(-wait / t2)
    )
    # barriers are not gates: they get no gate errors
    idle = Circuit(1, [("barrier", (0,))])
    assert backend.probabilities(idle, noise=NoiseModel(depolarizing=0.5))[0] == 1


@pytest.mark.parametrize(
    "kwargs", [{"t1": 0.0}, {"t2": -1.0}, {"t1": 1e-6, "t2": 3e-6}]
)
def test_bad_times(kwargs):
    with pytest.raises(ValueError, match="t1|t2"):
        NoiseModel(**kwargs)


def test_delay_checks():
    for gates in (
        [("delay", (0,), -1.0)],
        [("delay", (), 1.0)],
        [("barrier", ())],
        [("controlled", (0, 1), 1, "delay", 1.0)],
    ):
        with pytest.raises(ValueError, match="delay|barrier|control|qubit"):
            Circuit(2, gates)


def test_reading_delay_barrier_and_box():
    body = """
    const duration d = 40ns;
    duration two = d * 2;
    delay[two] q[0];
    delay[1.5us] q;
    delay[10 dt] q[1];
    barrier q;
    box { x q[0]; }
    barrier q[1];
    """
    assert read(body, dt=2e-9) == Circuit(
        2,
        [
            ("delay", (0,), 80e-9),
            ("delay", (0, 1), 1.5e-6),
            ("delay", (1,), 20e-9),
            ("barrier", (0, 1)),
            ("barrier", (0, 1)),
            ("x", (0,)),
            ("barrier", (0, 1)),
            ("barrier", (1,)),
        ],
    )


def test_trailing_measurements_are_still_dropped_after_a_barrier():
    circuit = read("h q[0]; barrier q; bit[2] c = measure q; barrier q;")
    assert not circuit.is_dynamic
    assert [g[0] for g in circuit.gates] == ["h", "barrier", "barrier"]


@pytest.mark.parametrize(
    ("statement", "message"),
    [
        ("delay[10dt] q[0];", "dt"),
        ("delay[10] q[0];", "duration"),
        ("rx(10ns) q[0];", "duration"),
        ("duration d = 3; delay[d] q[0];", "duration"),
        ("delay[10ns + 1] q[0];", "duration"),
        ("stretch s;", "not supported"),
        ("box[100ns] { x q[0]; }", "box"),
        ("gate g a { delay[1ns] a; } g q[0];", "gates"),
        ("defcal x $0 { }", "read_openpulse"),
    ],
)
def test_refused(statement, message):
    with pytest.raises(ValueError, match=rf"line 4: .*{message}"):
        read(statement)


def test_round_trip_and_tools():
    circuit = Circuit(
        2,
        [
            ("h", (0,)),
            ("barrier", (0, 1)),
            ("h", (0,)),
            ("delay", (0, 1), 1.25e-7),
        ],
    )
    assert from_openqasm3(to_openqasm3(circuit)) == circuit
    # nothing is merged across a barrier or a delay
    assert simplify(circuit) == circuit
    assert [g[0] for g in decompose(circuit).gates].count("barrier") == 1
    out = resources(circuit)
    assert out.counts == {"h": 2, "delay": 1}
    assert (out.n_gates, out.depth, out.multi_qubit_gates) == (3, 3, 0)
