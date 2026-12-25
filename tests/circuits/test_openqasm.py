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

"""OpenQASM 3 written and read back. Definitions follow the OpenQASM 3 spec."""

import numpy as np
import pytest

from qcml.backends import get_backend
from qcml.circuits import Circuit, Parameter, from_openqasm3, to_openqasm3

HEADER = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
PI = np.pi


def state(circuit, params=None):
    return np.asarray(get_backend("pennylane").state(circuit, params))


def prep(n):
    """Gates that leave every qubit in a different, non-trivial state."""
    gates = []
    for q in range(n):
        gates += [("ry", (q,), 0.4 + q), ("rz", (q,), 0.9 - q)]
    return gates + [("cx", (q, q + 1)) for q in range(n - 1)]


def assert_same(text, n, gates, params=None):
    """The program equals ``gates``, both applied to a non-trivial state."""
    start = "".join(
        f"ry({0.4 + q}) q[{q}]; rz({0.9 - q}) q[{q}];" for q in range(n)
    ) + "".join(f"cx q[{q}], q[{q + 1}];" for q in range(n - 1))
    parsed = from_openqasm3(f"{HEADER}qubit[{n}] q;\n{start}\n{text}")
    np.testing.assert_allclose(
        state(parsed, params), state(Circuit(n, prep(n) + gates), params), atol=1e-10
    )


@pytest.mark.parametrize(
    "gate",
    [
        ("h", (1,)),
        ("x", (0,)),
        ("y", (2,)),
        ("z", (1,)),
        ("s", (0,)),
        ("t", (0,)),
        ("rx", (0,), 0.3),
        ("ry", (1,), -0.3),
        ("rz", (2,), 1.3),
        ("p", (0,), 0.3),
        ("u", (1,), 0.3, 0.5, -0.7),
        ("cx", (2, 0)),
        ("cz", (0, 2)),
        ("swap", (0, 2)),
        ("ccx", (2, 0, 1)),
        ("crz", (1, 2), 0.3),
        ("cp", (1, 0), 0.3),
        ("cu", (0, 2), 0.3, 0.5, -0.7),
        ("rxx", (0, 2), 0.3),
        ("ryy", (2, 1), 0.3),
        ("rzz", (1, 0), 0.3),
        ("gphase", (), 0.3),
        ("pauli_rot", (2, 0, 1), 0.8, "XIY"),
        ("pauli_rot", (0, 1), 0.8, "II"),
        ("controlled", (0, 2), 1, "u", 0.3, 0.5, -0.7),
        ("controlled", (0, 1, 2), 2, "ry", 0.3),
        ("controlled", (1,), 1, "gphase", 0.3),
        ("controlled", (0, 1, 2), 1, "pauli_rot", 0.8, "ZX"),
    ],
)
def test_round_trip(gate):
    circuit = Circuit(3, [*prep(3), gate])
    again = from_openqasm3(to_openqasm3(circuit))
    np.testing.assert_allclose(state(again), state(circuit), atol=1e-10)


@pytest.mark.parametrize(
    ("text", "gates"),
    [
        # U carries a phase exp(i theta / 2) compared with the usual u gate.
        ("U(0.3,0.5,0.7) q[0];", [("u", (0,), 0.3, 0.5, 0.7), ("gphase", (), 0.15)]),
        (
            "ctrl @ U(0.3,0.5,0.7) q[0], q[1];",
            [("cu", (0, 1), 0.3, 0.5, 0.7), ("p", (0,), 0.15)],
        ),
        (
            "cu(0.3,0.5,0.7,0.2) q[0], q[1];",
            [("cu", (0, 1), 0.3, 0.5, 0.7), ("p", (0,), 0.2)],
        ),
        ("u1(0.3) q[0];", [("p", (0,), 0.3)]),
        ("u2(0.3,0.5) q[0];", [("u", (0,), PI / 2, 0.3, 0.5), ("gphase", (), -0.4)]),
        ("u3(0.2,0.3,0.5) q[0];", [("u", (0,), 0.2, 0.3, 0.5), ("gphase", (), -0.4)]),
        ("sdg q[0]; tdg q[1];", [("p", (0,), -PI / 2), ("p", (1,), -PI / 4)]),
        ("sx q[0];", [("rx", (0,), PI / 2), ("gphase", (), PI / 4)]),
        ("cy q[1], q[0];", [("controlled", (1, 0), 1, "y")]),
        ("ch q[1], q[0];", [("controlled", (1, 0), 1, "h")]),
        ("crx(0.3) q[1], q[0];", [("controlled", (1, 0), 1, "rx", 0.3)]),
        ("cswap q[2], q[0], q[1];", [("controlled", (2, 0, 1), 1, "swap")]),
        ("id q[0]; CX q[0], q[1];", [("cx", (0, 1))]),
        ("h q;", [("h", (0,)), ("h", (1,)), ("h", (2,))]),
        ("gphase(0.3);", [("gphase", (), 0.3)]),
    ],
)
def test_standard_gates(text, gates):
    assert_same(text, 3, gates)


@pytest.mark.parametrize(
    ("text", "gates"),
    [
        ("inv @ s q[0];", [("p", (0,), -PI / 2)]),
        (
            "gate g(a) x, y { rx(a) x; cx x, y; } inv @ g(0.3) q[0], q[1];",
            [("cx", (0, 1)), ("rx", (0,), -0.3)],
        ),
        ("pow(3) @ t q[0];", [("p", (0,), 3 * PI / 4)]),
        ("pow(-2) @ rx(0.3) q[0];", [("rx", (0,), -0.6)]),
        ("pow(0.5) @ rz(0.3) q[0];", [("rz", (0,), 0.15)]),
        ("pow(0.5) @ x q[0];", [("rx", (0,), PI / 2), ("gphase", (), PI / 4)]),
        ("ctrl @ h q[0], q[1];", [("controlled", (0, 1), 1, "h")]),
        (
            "ctrl(2) @ ry(0.3) q[2], q[0], q[1];",
            [("controlled", (2, 0, 1), 2, "ry", 0.3)],
        ),
        ("ctrl @ ctrl @ z q[2], q[0], q[1];", [("controlled", (2, 0, 1), 2, "z")]),
        (
            "negctrl @ x q[0], q[1];",
            [("x", (0,)), ("cx", (0, 1)), ("x", (0,))],
        ),
        ("ctrl @ gphase(0.3) q[1];", [("p", (1,), 0.3)]),
    ],
)
def test_modifiers(text, gates):
    assert_same(text, 3, gates)


def test_language_features():
    text = """
    const int n = 3;
    const float step = pi / 4;
    gate layer(a) x, y { ry(a * 2) x; cx x, y; }
    def stair(qubit[3] r, float a) {
      for int i in [0:n - 2] { layer(a + i) r[i], r[i + 1]; }
    }
    stair(q, step);
    for int i in {2, 0} rz(sin(step) ** 2) q[i];
    int k = 1; k += 1;
    h q[k];
    barrier q;
    """
    gates = []
    for i in range(2):
        gates += [("ry", (i,), 2 * (PI / 4 + i)), ("cx", (i, i + 1))]
    gates += [("rz", (i,), np.sin(PI / 4) ** 2) for i in (2, 0)] + [("h", (2,))]
    gates += [("barrier", (0, 1, 2))]
    assert_same(text, 3, gates)


@pytest.mark.parametrize(
    ("text", "gates"),
    [
        # pow with a fraction takes the principal root: angles first go back
        # into one turn.
        ("pow(0.5) @ p(1.5 * pi) q[0];", [("p", (0,), -PI / 4)]),
        ("pow(0.5) @ p(-pi) q[0];", [("p", (0,), PI / 2)]),
        ("pow(0.25) @ rx(3 * pi) q[0];", [("rx", (0,), -PI / 4)]),
        # A gate body sees global constants.
        ("const float a = 0.3; gate g x { rx(a) x; } g q[0];", [("rx", (0,), 0.3)]),
        # The remainder of integers is an integer, so it can index a register.
        ("x q[7 % 3];", [("x", (1,))]),
        # The declared type decides between real and integer division.
        ("float a = 3; rx(a / 2) q[0];", [("rx", (0,), 1.5)]),
        ("const float a = 1; rx(a / 2) q[0];", [("rx", (0,), 0.5)]),
        ("float a = 1.5; a = 3; rx(a / 2) q[0];", [("rx", (0,), 1.5)]),
        ("gate g(a) x { rx(a / 2) x; } g(3) q[0];", [("rx", (0,), 1.5)]),
        ("for float a in {3} rx(a / 2) q[0];", [("rx", (0,), 1.5)]),
        ("def f(qubit x, float a) { rx(a / 2) x; } f(q[0], 3);", [("rx", (0,), 1.5)]),
        ("int a = 7; a /= 2; rx(a) q[0];", [("rx", (0,), 3)]),
        ("rx(float(3) / 2) q[0];", [("rx", (0,), 1.5)]),
        ("rx(int(3.7)) q[0];", [("rx", (0,), 3)]),
        # Parts of registers, and other names for them.
        ("cx q[0:1], q[2];", [("cx", (0, 2)), ("cx", (1, 2))]),
        ("x q[{0, 2}];", [("x", (0,)), ("x", (2,))]),
        ("x q[2:-1:1];", [("x", (2,)), ("x", (1,))]),
        ("x q[-1];", [("x", (2,))]),
        ("let r = q[1:2]; x r[0];", [("x", (1,))]),
        ("let r = q[2] ++ q[0]; cx r[0], r[1];", [("cx", (2, 0))]),
        # Giving a bit a value is not a measurement.
        ("bit b = 0; x q[0];", [("x", (0,))]),
    ],
)
def test_easy_to_get_wrong(text, gates):
    assert_same(text, 3, gates)


@pytest.mark.parametrize(
    ("statement", "message"),
    [
        ("def f(qubit a) { x a; } inv @ f(q[0]);", "subroutine"),
        ("input float a; pow(0.5) @ rx(a) q[0];", "parameter"),
        ("gate g a { gphase(3); rz(3) a; } pow(0.5) @ g q[0];", "several"),
        ("float a = 1; gate g x { rx(a) x; } g q[0];", "unknown name"),
        ("x $0;", "physical"),
        ("pow(1000000000) @ x q[0];", "too many"),
        ("for int i in [0:1000000000] x q[0];", "too many"),
        ("x q[1:5];", "out of range"),
    ],
)
def test_more_refused_statements(statement, message):
    with pytest.raises(ValueError, match=rf"line 4: .*{message}"):
        from_openqasm3(f"{HEADER}qubit[2] q;\n{statement}")


def test_input_values_become_parameters():
    text = (
        f"{HEADER}input float[64] theta;\ninput angle phi;\nqubit[2] q;\n"
        "ry(2 * theta + 1) q[0];\ninv @ rx(phi / 2) q[1];\nrz(-theta) q[0];"
    )
    circuit = from_openqasm3(text)
    assert circuit == Circuit(
        2,
        [
            ("ry", (0,), Parameter(0, scale=2.0, offset=1.0)),
            ("rx", (1,), Parameter(1, scale=-0.5, offset=-0.0)),
            ("rz", (0,), Parameter(0, scale=-1.0, offset=-0.0)),
        ],
    )


def test_several_registers_and_final_measurement():
    circuit = from_openqasm3(
        f"{HEADER}qubit a;\nqubit[2] b;\nbit[2] c;\nbit d;\n"
        "x b[1];\nc = measure b;\nd = measure a;"
    )
    assert circuit == Circuit(3, [("x", (2,))])


def test_physical_qubits():
    circuit = from_openqasm3('include "stdgates.inc"; h $0; cx $0, $2;')
    assert circuit == Circuit(3, [("h", (0,)), ("cx", (0, 2))])


def test_every_declared_input_is_a_parameter_even_if_unused():
    circuit = from_openqasm3(f"{HEADER}input float a; input float b; qubit q; rx(a) q;")
    assert circuit.n_params == 2
    np.testing.assert_allclose(
        state(circuit, [0.3, 9.0]), state(Circuit(1, [("rx", (0,), 0.3)]))
    )


def test_reads_what_qiskit_writes():
    from qiskit import QuantumCircuit, qasm3
    from qiskit.quantum_info import Statevector

    qc = QuantumCircuit(3)
    qc.h(0)
    qc.ry(0.3, 1)
    qc.u(0.1, 0.2, 0.3, 2)
    qc.cu(0.4, 0.5, 0.6, 0.7, 0, 1)
    qc.rzz(0.8, 1, 2)
    qc.ryy(0.9, 0, 2)
    qc.ccx(0, 1, 2)
    qc.sdg(0)
    qc.sx(1)
    circuit = from_openqasm3(qasm3.dumps(qc))
    # Qiskit reads bit strings the other way round.
    expected = np.asarray(Statevector(qc).data).reshape(2, 2, 2).transpose(2, 1, 0)
    # Qiskit writes U, ryy and sx so that only the overall phase differs from its
    # own circuit (by the definitions in the OpenQASM 3 specification).
    overlap = np.vdot(state(circuit), expected.ravel())
    assert abs(overlap) == pytest.approx(1, abs=1e-10)


@pytest.mark.parametrize(
    ("statement", "message"),
    [
        ("defcal x $0 {}", "read_openpulse"),
        ("extern f(int) -> int;", "not supported"),
        ('include "other.inc";', "stdgates"),
        ("nope q[0];", "unknown gate"),
        ("x q[5];", "out of range"),
        ("cx q[0], q[0];", "repeats a qubit"),
        ("rx q[0];", "takes 1 value"),
        ("rx(theta) q[0];", "unknown name"),
        ("input float a; input float b; rx(a * b) q[0];", "parameter"),
        ("input float a; rx(sin(a)) q[0];", "parameter"),
        ("pow(0.5) @ h q[0];", "pow"),
        ("gate g a { g a; } g q[0];", "unknown gate"),
        ("x q[0]", "expected"),
    ],
)
def test_refused_statements_name_their_line(statement, message):
    with pytest.raises(ValueError, match=rf"line 4: .*{message}"):
        from_openqasm3(f"{HEADER}qubit[2] q;\n{statement}")


def test_cannot_write():
    with pytest.raises(ValueError, match="bind"):
        to_openqasm3(Circuit(1, [("rx", (0,), Parameter(0))]))
    with pytest.raises(ValueError, match="qubit"):
        from_openqasm3(HEADER)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("qubit[3] q; duration d = measure 3;", "line 1"),
        ("qubit[3] q; x q[10:5];", "selects nothing"),
        ("qubit[1000000000] q;", "size"),
        ("qubit[-2] q;", "size"),
        ("qubit[2.5] q;", "size"),
        ("bit[1000000000] c; qubit q;", "size"),
        ("bit[-1] c; qubit q;", "size"),
        ("x $1000000000;", "size"),
        ("const int a = 2 ** 10000000000; qubit q;", "too large"),
        ("const int a = 1 << 10000000000; qubit q;", "too large"),
        ("qubit q; rx(" + "(" * 5000 + "1" + ")" * 5000 + ") q;", "nested"),
    ],
)
def test_hostile_programs_fail_clearly_and_cheaply(body, message):
    program = 'OPENQASM 3.0; include "stdgates.inc"; ' + body
    with pytest.raises(ValueError, match=message):
        from_openqasm3(program)


def test_numbers_cannot_grow_without_limit():
    program = """OPENQASM 3.0; qubit q;
    int x = 3; for int i in [0:60] { x = x * x; }"""
    with pytest.raises(ValueError, match="too large"):
        from_openqasm3(program)


@pytest.mark.parametrize(
    "gates",
    [
        [
            (
                "unitary",
                (1, 0),
                np.kron([[0, 1], [1, 0]], [[1, 1], [1, -1]] / np.sqrt(2)),
            )
        ],
        [("controlled", (0, 1), 1, "unitary", np.array([[0, 1j], [1j, 0]]))],
        [("amplitudes", (0, 1), np.array([0.5, 0.5j, -0.5, 0.5]))],
    ],
    ids=["unitary", "controlled unitary", "amplitudes"],
)
def test_matrix_gates_are_written_as_plain_gates(gates):
    circuit = Circuit(2, gates)
    back = from_openqasm3(to_openqasm3(circuit))
    backend = get_backend("pennylane")
    np.testing.assert_allclose(backend.state(back), backend.state(circuit), atol=1e-9)
