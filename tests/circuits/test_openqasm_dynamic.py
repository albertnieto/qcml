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

"""OpenQASM 3 with measurement results, and its classical language."""

import numpy as np
import pytest

from qcml.backends import get_backend
from qcml.circuits import Circuit, from_openqasm3, to_openqasm3

HEADER = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'


def read(body):
    return from_openqasm3(HEADER + body)


def probs(circuit):
    return np.asarray(get_backend("pennylane").probabilities(circuit))


def same(body, gates, n=3):
    """A program and a gate list give the same outcome and bit probabilities."""
    b = get_backend("pennylane")
    got, want = read(f"qubit[{n}] q;\n{body}"), Circuit(n, gates)
    np.testing.assert_allclose(probs(got), probs(want), atol=1e-10)
    if want.n_bits and got.n_bits == want.n_bits:
        assert b.bit_probabilities(got) == pytest.approx(b.bit_probabilities(want))


M = [("ry", (0,), 1.1), ("measure", (0,), 0)]
START = "bit[2] c; ry(1.1) q[0]; c[0] = measure q[0];\n"
ONE = ("bit", 0)


@pytest.mark.parametrize(
    ("body", "gates"),
    [
        ("if (c[0]) x q[1];", [("if", (), ONE, [("x", (1,))], [])]),
        (
            "if (c[0] == 0) { x q[1]; } else { h q[1]; }",
            [("if", (), ("!", ONE), [("x", (1,))], [("h", (1,))])],
        ),
        ("if (!c[0]) x q[1];", [("if", (), ("!", ONE), [("x", (1,))], [])]),
        ('if (c == "01") x q[1];', [("if", (), ONE, [("x", (1,))], [])]),
        ("if (c == 1) x q[1];", [("if", (), ONE, [("x", (1,))], [])]),
        ("if (int[32](c) > 0 && true) x q[1];", [("if", (), ONE, [("x", (1,))], [])]),
        ("if (popcount(c) == 1) x q[1];", [("if", (), ONE, [("x", (1,))], [])]),
        (
            "switch (int(c)) { case 0 { h q[1]; } case 1, 2 { x q[1]; } "
            "default { z q[1]; } }",
            [("if", (), ("!", ONE), [("h", (1,))], [("x", (1,))])],
        ),
        (
            "while (c[0]) { h q[0]; c[0] = measure q[0]; }",
            [("while", (), ONE, [("h", (0,)), ("measure", (0,), 0)])],
        ),
        ("reset q[0];", [("reset", (0,))]),
        ("x q[0];", [("x", (0,))]),
        (
            "c[1] = !c[0]; if (c[1]) x q[1];",
            [("if", (), ("!", ONE), [("x", (1,))], [])],
        ),
        ("c[1] = 1; if (c[1]) x q[1];", [("x", (1,))]),
    ],
)
def test_measurement_dependent(body, gates):
    same(START + body, M + gates)


def test_several_bits():
    body = (
        "bit[2] c; h q[0]; h q[1]; c = measure q[0:1];\n"
        "if (c == 3) x q[2]; if (c[1] ^ c[0]) z q[2];"
    )
    circuit = read(f"qubit[3] q;\n{body}")
    np.testing.assert_allclose(probs(circuit)[1::2], [0, 0, 0, 0.25], atol=1e-12)


def test_trailing_measurements_are_dropped_unless_something_depends_on_them():
    static = read("qubit[2] q; bit[2] c; h q[0]; c = measure q;")
    assert static == Circuit(2, [("h", (0,))])
    used = read("qubit[2] q; bit c; c = measure q[0]; x q[0];")
    assert used.is_dynamic


def test_subroutines_that_measure_or_return():
    body = """
    def flip_and_read(qubit a) -> bit { x a; return measure a; }
    def twice(int k) -> int { return k * 2; }
    def apply(qubit[2] r, int k) { if (k > 1) x r[1]; }
    bit c = flip_and_read(q[0]);
    if (c) apply(q[0:1], twice(1));
    rx(pi / twice(2)) q[2];
    """
    same(
        body,
        [
            ("x", (0,)),
            ("measure", (0,), 0),
            ("if", (), ONE, [("x", (1,))], []),
            ("rx", (2,), np.pi / 4),
        ],
    )


@pytest.mark.parametrize(
    ("body", "angle"),
    [
        ("rx((5 & 3) | 8) q[0];", 9),
        ("rx(5 ^ 3) q[0];", 6),
        ("rx(1 << 3) q[0];", 8),
        ("rx(12 >> 2) q[0];", 3),
        ("rx(~5 & 7) q[0];", 2),
        ('rx(int("0110")) q[0];', 6),
        ("rx(popcount(13)) q[0];", 3),
        ("rx(2 < 3 && 1 == 1) q[0];", 1),
        ("array[int[32], 3] a = {4, 5, 6}; a[1] += 2; rx(a[1] + a[-1]) q[0];", 13),
        ("array[float, 2] a = {1, 2}; rx(a[0] / a[1]) q[0];", 0.5),
        ("array[int, 4] a = {1, 2, 3, 4}; rx(sizeof(a)) q[0];", 4),
        (
            "array[int, 3] a = {1, 2, 3}; int s = 0; for int v in a s += v; "
            "rx(s) q[0];",
            6,
        ),
        ("int k = 0; while (k < 4) k += 1; rx(k) q[0];", 4),
        ("const int n = 3; if (n > 2) rx(1) q[0]; else rx(2) q[0];", 1),
        ("switch (2) { case 2 { rx(7) q[0]; } default { rx(8) q[0]; } }", 7),
    ],
)
def test_classical_language(body, angle):
    assert read(f"qubit q;\n{body.replace('q[0]', 'q')}") == Circuit(
        1, [("rx", (0,), angle)]
    )


@pytest.mark.parametrize(
    ("statement", "message"),
    [
        ("bit c = measure q[0]; rx(int(c)) q[1];", "measurement"),
        ("bit c = measure q[0]; int k = 0; if (c) k = 1;", "measurement"),
        ("bit c = measure q[0]; int k = c;", "measurement"),
        ("bit c = measure q[0]; if (c) { int k = 1; k += 1; } rx(k) q[0];", "unknown"),
        ("bit c = measure q[0]; for int i in [0:int(c)] x q[1];", "measurement"),
        ("while (true) x q[0];", "loop"),
        ("for int i in [0:3] { break; }", "not supported"),
        ("end;", "not supported"),
        ("delay[10ns] q[0];", "0.9"),
        ("array[int, 2] a = {1}; ", "2 values"),
        ("array[int, 2] a = {1, 2}; rx(a[5]) q[0];", "out of range"),
    ],
)
def test_refused(statement, message):
    with pytest.raises(ValueError, match=rf"line 4: .*{message}"):
        read(f"qubit[2] q;\n{statement}")


def test_round_trip_of_a_dynamic_circuit():
    circuit = Circuit(
        3,
        [
            ("ry", (0,), 1.1),
            ("ry", (1,), 0.6),
            ("measure", (0,), 0),
            ("measure", (1,), 1),
            ("if", (), ("==", ("bits", (0, 1)), ("const", 2)), [("h", (2,))], []),
            ("set", (), 2, ("^", ("bit", 0), ("bit", 1))),
            ("if", (), ("!", ("bit", 2)), [("x", (2,))], [("z", (2,))]),
            ("reset", (0,)),
            ("h", (0,)),
            ("measure", (0,), 0),
            ("while", (), ("bit", 0), [("h", (0,)), ("measure", (0,), 0)]),
        ],
    )
    again = from_openqasm3(to_openqasm3(circuit))
    b = get_backend("pennylane")
    np.testing.assert_allclose(probs(again), probs(circuit), atol=1e-10)
    assert b.bit_probabilities(again) == pytest.approx(b.bit_probabilities(circuit))


def test_reads_dynamic_programs_that_qiskit_writes():
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, qasm3

    q, c = QuantumRegister(2, "q"), ClassicalRegister(2, "c")
    qc = QuantumCircuit(q, c)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((c[0], 1)) as otherwise:
        qc.x(1)
    with otherwise:
        qc.h(1)
    qc.measure(1, 1)
    qc.reset(0)
    circuit = from_openqasm3(qasm3.dumps(qc))
    # qcml's qubit 0 is the leftmost bit of an outcome: |q0 q1>
    np.testing.assert_allclose(probs(circuit), [0.25, 0.75, 0, 0], atol=1e-10)


@pytest.mark.parametrize(
    ("statement", "message"),
    [
        ("bit c = measure q[0]; if (c) { return; }", "return"),
        ("return;", "return"),
        (
            "def f(qubit a) -> bit { return measure a; } while (f(q[0])) x q[1];",
            "while",
        ),
    ],
)
def test_refused_returns_and_measuring_conditions(statement, message):
    with pytest.raises(ValueError, match=rf"line 4: .*{message}"):
        read(f"qubit[2] q;\n{statement}")


def test_complement_of_a_whole_number():
    # ~int(c) is -c - 1 for a signed integer, not a mask over the register.
    circuit = read("qubit[2] q; bit c = measure q[0]; if (~int(c) == -1) x q[1];")
    np.testing.assert_allclose(probs(circuit), [0, 1, 0, 0], atol=1e-12)


def test_division_by_a_measured_zero():
    circuit = read("qubit q; bit c = measure q; if (1 / c > 0) x q;")
    with pytest.raises(ValueError, match="zero"):
        probs(circuit)
