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

"""Decomposition, simplification, unitary synthesis and resource counts."""

import subprocess
import sys

import numpy as np
import pytest
from scipy.stats import unitary_group

from qcml.backends import get_backend
from qcml.circuits import GATES, Circuit, Parameter
from qcml.circuits.decompose import decompose
from qcml.circuits.resources import resources
from qcml.circuits.simplify import simplify
from qcml.circuits.synthesis import synthesize

BASIS = {"rz", "ry", "cx", "gphase"}


def unitary(circuit, params=None):
    """The matrix of a circuit, column by column."""
    n = circuit.n_qubits
    backend = get_backend("pennylane")
    gates = circuit.resolved(np.zeros(0) if params is None else params)
    return np.stack(
        [
            backend.state(Circuit(n, [("amplitudes", tuple(range(n)), e), *gates]))
            for e in np.eye(2**n)
        ],
        axis=1,
    )


M4 = unitary_group.rvs(4, random_state=1)
M2 = unitary_group.rvs(2, random_state=2)
GATE_EXAMPLES = [
    *[(g, (1,)) for g in "hxyzst"],
    *[(g, (2,), 0.7) for g in ("rx", "ry", "rz", "p")],
    ("u", (0,), 1.1, 0.4, -0.9),
    ("cx", (2, 0)),
    ("cz", (0, 2)),
    ("swap", (1, 2)),
    ("ccx", (2, 0, 1)),
    ("crz", (1, 0), 0.8),
    ("cp", (0, 2), 1.3),
    ("cu", (2, 1), 1.2, 0.5, -0.4),
    *[(g, (2, 0), 0.6) for g in ("rxx", "ryy", "rzz")],
    ("gphase", (), 0.5),
    ("pauli_rot", (2, 0, 1), 0.9, "XYZ"),
    ("pauli_rot", (2, 0), 0.9, "IY"),
    ("pauli_rot", (1,), 0.9, "I"),
    ("unitary", (1,), M2),
    ("unitary", (2, 0), M4),
    ("controlled", (0, 1), 1, "h"),
    ("controlled", (2, 0, 1), 2, "ry", 0.7),
    ("controlled", (2, 0, 1), 2, "p", 0.7),
    ("controlled", (0, 1, 2), 1, "swap"),
    ("controlled", (1, 2), 1, "u", 0.3, 0.2, 0.1),
    ("controlled", (1, 2, 0), 1, "unitary", M4),
    ("controlled", (0,), 1, "gphase", 0.4),
]


def test_every_gate_has_an_example():
    assert {g[0] for g in GATE_EXAMPLES} >= set(GATES) - {
        "amplitudes",
        "measure",
        "reset",
        "set",
        "if",
        "while",
        "delay",
        "barrier",
    }


@pytest.mark.parametrize("gate", GATE_EXAMPLES, ids=lambda g: f"{g[0]}{g[1]}")
def test_decompose_every_gate(gate):
    circuit = Circuit(3, [gate])
    out = decompose(circuit)
    assert {g[0] for g in out.gates} <= BASIS
    np.testing.assert_allclose(unitary(out), unitary(circuit), atol=1e-9)


@pytest.mark.parametrize(
    "gate",
    [
        ("rx", (0,), Parameter(0)),
        ("u", (0,), Parameter(0), Parameter(1), Parameter(2)),
        ("cp", (0, 1), Parameter(0, 2.0, 0.3)),
        ("cu", (1, 0), Parameter(0), Parameter(1), Parameter(2)),
        ("pauli_rot", (0, 1), Parameter(0), "XY"),
        ("controlled", (2, 0, 1), 2, "rx", Parameter(0)),
        ("controlled", (2, 0), 1, "u", Parameter(0), Parameter(1), 0.4),
        ("controlled", (2, 0, 1), 1, "rzz", Parameter(0)),
    ],
    ids=lambda g: g[0],
)
def test_decompose_keeps_parameters(gate):
    circuit = Circuit(3, [gate])
    out = decompose(circuit)
    assert out.n_params == circuit.n_params
    params = np.array([0.7, -1.2, 2.1])[: circuit.n_params]
    np.testing.assert_allclose(
        unitary(out, params), unitary(circuit, params), atol=1e-9
    )


def test_decompose_start_state_and_blocks():
    state = unitary_group.rvs(4, random_state=3)[:, 0]
    circuit = Circuit(2, [("amplitudes", (0, 1), state), ("h", (0,))])
    out = decompose(circuit)
    assert {g[0] for g in out.gates} <= BASIS
    backend = get_backend("pennylane")
    np.testing.assert_allclose(backend.state(out), backend.state(circuit), atol=1e-9)
    dynamic = Circuit(
        1,
        [("h", (0,)), ("measure", (0,), 0), ("if", (), ("bit", 0), [("x", (0,))], [])],
    )
    out = decompose(dynamic)
    np.testing.assert_allclose(
        backend.probabilities(out), backend.probabilities(dynamic), atol=1e-12
    )
    assert out.gates[-1][0] == "if"
    assert {g[0] for g in out.gates[-1][3]} <= BASIS


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_synthesis_of_random_unitaries(n):
    matrix = unitary_group.rvs(2**n, random_state=n)
    circuit = synthesize(matrix)
    assert circuit.n_qubits == n
    assert {g[0] for g in circuit.gates} <= BASIS
    np.testing.assert_allclose(unitary(circuit), matrix, atol=1e-9)


@pytest.mark.parametrize(
    "matrix",
    [
        np.eye(8),
        -np.eye(4),
        np.eye(8)[[1, 2, 3, 4, 5, 6, 7, 0]],
        np.diag(np.exp(1j * np.arange(8))),
        np.kron(M2, np.eye(4)),
        np.eye(4)[[0, 2, 1, 3]],
    ],
    ids=["identity", "minus", "cycle", "diagonal", "one_qubit", "swap"],
)
def test_synthesis_of_special_unitaries(matrix):
    np.testing.assert_allclose(unitary(synthesize(matrix)), matrix, atol=1e-9)


def test_synthesis_refuses_other_matrices():
    for bad in (np.ones((2, 2)), np.eye(3), np.eye(2)[:1]):
        with pytest.raises(ValueError, match="unitary"):
            synthesize(bad)


def test_simplify():
    circuit = Circuit(
        2,
        [
            ("h", (0,)),
            ("rz", (1,), 0.3),
            ("h", (0,)),
            ("rz", (1,), -0.3),
            ("cx", (0, 1)),
            ("rx", (0,), 0.0),
            ("cx", (0, 1)),
            ("ry", (0,), Parameter(0)),
            ("ry", (0,), Parameter(0, 1.0, 0.5)),
            ("gphase", (), 0.2),
            ("p", (1,), np.pi),
            ("gphase", (), -0.2),
            ("p", (1,), np.pi),
        ],
    )
    out = simplify(circuit)
    assert out.gates == (("ry", (0,), Parameter(0, 2.0, 0.5)),)


def test_simplify_keeps_the_matrix_and_order_of_measurements():
    circuit = decompose(
        Circuit(3, [("unitary", (0, 1, 2), np.eye(8)[[0, 1, 2, 3, 4, 5, 7, 6]])])
    )
    out = simplify(circuit)
    assert len(out.gates) <= len(circuit.gates)
    np.testing.assert_allclose(unitary(out), unitary(circuit), atol=1e-9)
    measured = Circuit(1, [("h", (0,)), ("measure", (0,), 0), ("h", (0,))])
    assert simplify(measured) == measured
    # 2 pi around an axis is -1, which matters; 4 pi is nothing
    assert len(simplify(Circuit(1, [("rz", (0,), 2 * np.pi)])).gates) == 1
    assert simplify(Circuit(1, [("rz", (0,), 4 * np.pi)])).gates == ()


def test_resources():
    circuit = Circuit(
        3,
        [
            ("h", (0,)),
            ("t", (1,)),
            ("cx", (0, 1)),
            ("p", (2,), -np.pi / 4),
            ("ccx", (0, 1, 2)),
            ("ry", (0,), Parameter(0)),
            ("gphase", (), 0.1),
        ],
    )
    out = resources(circuit)
    assert out.n_qubits == 3
    assert out.n_gates == 7
    assert out.counts == {
        "h": 1,
        "t": 1,
        "cx": 1,
        "p": 1,
        "ccx": 1,
        "ry": 1,
        "gphase": 1,
    }
    assert (out.depth, out.multi_qubit_gates, out.t_count, out.n_params) == (4, 2, 2, 1)


def test_tools_are_importable_from_the_package():
    # In a new interpreter, so no earlier import of a submodule changes the result.
    code = (
        "from qcml.circuits import decompose, resources, simplify, synthesize\n"
        "assert all(map(callable, (decompose, resources, simplify, synthesize)))\n"
        "import qcml.circuits.synthesis\n"
        "from qcml.circuits.decompose import multiplexed\n"
        "from qcml import circuits\n"
        "assert callable(circuits.decompose) and callable(circuits.simplify)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def _same_matrix(a: Circuit, b: Circuit) -> None:
    np.testing.assert_allclose(unitary(a), unitary(b), atol=1e-9)


@pytest.mark.parametrize(
    ("gates", "left"),
    [
        # An rz passes the control of a CNOT (Nam et al., 2018, figure 5).
        ([("rz", (0,), 0.3), ("cx", (0, 1)), ("rz", (0,), -0.3)], 1),
        # An X-type gate passes the target of a CNOT.
        ([("x", (1,)), ("cx", (0, 1)), ("x", (1,))], 1),
        # CNOTs with the same control, or the same target, pass each other.
        ([("cx", (0, 1)), ("cx", (0, 2)), ("cx", (0, 1))], 1),
        ([("cx", (0, 2)), ("cx", (1, 2)), ("cx", (0, 2))], 1),
        ([("h", (0,)), ("cz", (0, 1)), ("rzz", (1, 2), 0.4), ("cz", (0, 1))], 2),
        # The same value of qubit 1 at both ends: the rotations add up
        # (routine 4, rotation merging with phase polynomials).
        (
            [
                ("rz", (1,), 0.3),
                ("cx", (0, 1)),
                ("rz", (1,), 0.5),
                ("cx", (0, 1)),
                ("rz", (1,), 0.4),
            ],
            4,
        ),
        # After x the qubit holds the opposite value: the angle changes sign.
        ([("rz", (0,), 0.7), ("x", (0,)), ("rz", (0,), 0.7), ("x", (0,))], 0),
        # h gives a new value, so these stay.
        ([("rz", (0,), 0.3), ("h", (0,)), ("rz", (0,), 0.3)], 3),
        ([("cx", (0, 1)), ("h", (0,)), ("cx", (0, 1))], 3),
        ([("cx", (0, 1)), ("cx", (1, 0)), ("cx", (0, 1))], 3),
    ],
)
def test_simplify_looks_past_gates_that_let_others_through(gates, left):
    circuit = Circuit(3, gates)
    simpler = simplify(circuit)
    assert len(simpler.gates) == left
    _same_matrix(simpler, circuit)


@pytest.mark.parametrize("seed", range(30))
def test_simplify_keeps_the_matrix_of_random_cnot_and_rotation_circuits(seed):
    rng = np.random.default_rng(seed)
    gates = []
    for _ in range(25):
        a, b, c = (int(q) for q in rng.permutation(3))
        gates.append(
            [
                ("cx", (a, b)),
                ("cx", (a, b)),
                ("rz", (a,), float(rng.choice([0.3, -0.3, np.pi]))),
                ("x", (a,)),
                ("h", (a,)),
                ("cz", (a, b)),
                ("ccx", (a, b, c)),
                ("rx", (a,), 0.3),
            ][int(rng.integers(8))]
        )
    circuit = Circuit(3, gates)
    simpler = simplify(circuit)
    assert len(simpler.gates) <= len(circuit.gates)
    _same_matrix(simpler, circuit)


def test_simplify_merges_parameters_past_cnots():
    circuit = Circuit(
        2, [("rz", (0,), Parameter(0)), ("cx", (0, 1)), ("rz", (0,), Parameter(0))]
    )
    assert simplify(circuit).gates == (
        ("rz", (0,), Parameter(0, 2.0)),
        ("cx", (0, 1)),
    )


@pytest.mark.parametrize("name", ["measure", "barrier"])
def test_simplify_does_not_move_gates_through(name):
    middle = ("measure", (0,), 0) if name == "measure" else ("barrier", (0,))
    circuit = Circuit(1, [("rz", (0,), 0.3), middle, ("rz", (0,), 0.3)])
    assert len(simplify(circuit).gates) == 3


@pytest.mark.parametrize("n", [1, 2, 3, 5])
def test_amplitudes_become_few_gates(n):
    """Moettoenen et al.: at most ``2**(n+1) - 2n - 2`` CNOT gates."""
    rng = np.random.default_rng(n)
    state = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    state /= np.linalg.norm(state)
    order = tuple(int(q) for q in rng.permutation(n))
    circuit = Circuit(n, [("amplitudes", order, state)])
    plain = decompose(circuit)
    assert sum(g[0] == "cx" for g in plain.gates) <= 2 ** (n + 1) - 2 * n - 2
    backend = get_backend("pennylane")
    np.testing.assert_allclose(backend.state(plain), backend.state(circuit), atol=1e-9)
