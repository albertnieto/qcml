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

"""Measurement in the middle of a circuit, noise and finite shots.

PennyLane's mid-circuit measurement and its ``default.mixed`` device are the
independent references.
"""

import numpy as np
import pennylane as qml
import pytest

from qcml.backends import get_backend
from qcml.circuits import Circuit, Parameter
from qcml.circuits.matrices import gate_matrix
from qcml.measurement import group_qubit_wise
from qcml.noise import NoiseModel
from qcml.operators import PauliSum

BACKENDS = ("pennylane", "qiskit")
OBS = PauliSum([("ZZI", 0.7), ("XIX", -0.4), ("IYZ", 0.9), ("III", 0.2)])

UNITARY = [
    ("ry", (0,), 0.7),
    ("h", (1,)),
    ("cu", (0, 2), 0.4, 0.5, 0.6),
    ("cx", (1, 0)),
    ("pauli_rot", (2, 1), 0.8, "XY"),
    ("rz", (2,), -0.3),
]


def apply_pennylane(gates, p1=0.0, p2=0.0, damping=0.0):
    for name, qubits, *values in gates:
        qml.QubitUnitary(gate_matrix(name, len(qubits), values), wires=list(qubits))
        for q in qubits:
            p = p1 if len(qubits) == 1 else p2
            if p:
                qml.DepolarizingChannel(p, wires=q)
            if damping:
                qml.AmplitudeDamping(damping, wires=q)


@pytest.mark.parametrize(
    "gate",
    [
        ("h", (0,)),
        ("t", (0,)),
        ("u", (0,), 0.1, 0.2, 0.3),
        ("swap", (0, 1)),
        ("ccx", (0, 1, 2)),
        ("cu", (0, 1), 0.3, 0.2, 0.1),
        ("ryy", (0, 1), 0.4),
        ("pauli_rot", (0, 1, 2), 0.4, "XYZ"),
        ("controlled", (0, 1, 2), 2, "rz", 0.5),
        ("gphase", (), 0.3),
    ],
)
def test_matrices_agree_with_the_backend(gate):
    name, qubits, *values = gate
    n = max(len(qubits), 1)
    matrix = gate_matrix(name, len(qubits), values)
    for column in range(len(matrix)):
        start = np.eye(2**n)[column]
        circuit = Circuit(n, [("amplitudes", tuple(range(n)), start), gate])
        state = np.asarray(get_backend("pennylane").state(circuit))
        expected = matrix[:, column] if qubits else matrix[0, 0] * start
        np.testing.assert_allclose(state, expected, atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_noise_matches_default_mixed(backend):
    noise = NoiseModel(
        depolarizing=0.05, two_qubit_depolarizing=0.1, amplitude_damping=0.03
    )
    dev = qml.device("default.mixed", wires=3)

    @qml.qnode(dev)
    def reference():
        apply_pennylane(UNITARY, 0.05, 0.1, 0.03)
        return qml.density_matrix([0, 1, 2])

    circuit = Circuit(3, UNITARY)
    b = get_backend(backend)
    rho = b.density_matrix(circuit, noise=noise)
    np.testing.assert_allclose(rho, reference(), atol=1e-10)
    np.testing.assert_allclose(
        b.expectation(circuit, OBS, noise=noise),
        np.trace(rho @ OBS.matrix()).real,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        b.probabilities(circuit, noise=noise), np.diag(rho).real, atol=1e-12
    )


def test_no_noise_gives_the_pure_state():
    b = get_backend("pennylane")
    circuit = Circuit(3, UNITARY)
    psi = np.asarray(b.state(circuit))
    np.testing.assert_allclose(
        b.density_matrix(circuit), np.outer(psi, psi.conj()), atol=1e-12
    )


def test_noise_with_parameters_batches_and_a_start_state():
    b = get_backend("pennylane")
    noise = NoiseModel(depolarizing=0.1)
    circuit = Circuit(
        2,
        [("amplitudes", (1,), [0.6, 0.8]), ("ry", (0,), Parameter(0)), ("cz", (0, 1))],
    )
    batch = b.density_matrix(circuit, [[0.1], [1.1]], noise=noise)
    assert batch.shape == (2, 4, 4)
    np.testing.assert_allclose(batch[1], b.density_matrix(circuit, [1.1], noise=noise))
    np.testing.assert_allclose(np.trace(batch[0]), 1)


DYNAMIC = [
    ("ry", (0,), 1.1),
    ("ry", (1,), 0.4),
    ("cx", (0, 1)),
    ("measure", (0,), 0),
    ("if", (), ("bit", 0), [("ry", (2,), 2.0)], [("h", (2,))]),
    ("ry", (0,), 0.3),
    ("measure", (1,), 1),
    ("if", (), ("==", ("bits", (0, 1)), ("const", 2)), [("x", (0,))], []),
    ("cx", (2, 1)),
]


@pytest.mark.parametrize("backend", BACKENDS)
def test_mid_circuit_measurement_matches_pennylane(backend):
    @qml.qnode(qml.device("default.qubit"))  # it adds wires of its own
    def reference():
        qml.RY(1.1, 0)
        qml.RY(0.4, 1)
        qml.CNOT([0, 1])
        m0 = qml.measure(0)
        qml.cond(m0, qml.RY)(2.0, wires=2)
        qml.cond(~m0, qml.Hadamard)(wires=2)
        qml.RY(0.3, 0)
        m1 = qml.measure(1)
        qml.cond((~m0) & m1, qml.PauliX)(wires=0)
        qml.CNOT([2, 1])
        return qml.probs(wires=[0, 1, 2])

    circuit = Circuit(3, DYNAMIC)
    assert circuit.is_dynamic
    assert circuit.n_bits == 2
    got = get_backend(backend).probabilities(circuit)
    np.testing.assert_allclose(got, reference(), atol=1e-10)


def test_bit_probabilities_and_readout_error():
    b = get_backend("pennylane")
    circuit = Circuit(2, [("x", (0,)), ("measure", (0,), 0), ("measure", (1,), 1)])
    assert b.bit_probabilities(circuit) == {"10": pytest.approx(1)}
    noisy = b.bit_probabilities(circuit, noise=NoiseModel(readout=0.1))
    assert noisy["10"] == pytest.approx(0.81)
    assert noisy["01"] == pytest.approx(0.01)
    plain = Circuit(1, [("x", (0,))])
    np.testing.assert_allclose(
        b.probabilities(plain, noise=NoiseModel(readout=0.1)), [0.1, 0.9]
    )
    assert b.expectation(
        plain, [("Z", 1.0)], noise=NoiseModel(readout=0.1)
    ) == pytest.approx(-1)


@pytest.mark.parametrize("backend", BACKENDS)
def test_teleportation(backend):
    prepare = [("u", (0,), 1.0, 0.5, 0.2)]
    circuit = Circuit(
        3,
        prepare
        + [("h", (1,)), ("cx", (1, 2)), ("cx", (0, 1)), ("h", (0,))]
        + [("measure", (0,), 0), ("measure", (1,), 1)]
        + [("if", (), ("bit", 1), [("x", (2,))], [])]
        + [("if", (), ("bit", 0), [("z", (2,))], [])],
    )
    b = get_backend(backend)
    psi = np.asarray(b.state(Circuit(1, prepare)))
    for pauli in "XYZ":
        np.testing.assert_allclose(
            b.expectation(circuit, [("II" + pauli, 1.0)]),
            b.expectation(Circuit(1, prepare), [(pauli, 1.0)]),
            atol=1e-10,
        )
    assert abs(np.linalg.norm(psi) - 1) < 1e-12


def test_reset_while_and_set():
    b = get_backend("pennylane")
    reset = Circuit(2, [("h", (0,)), ("cx", (0, 1)), ("reset", (0,))])
    np.testing.assert_allclose(b.probabilities(reset), [0.5, 0.5, 0, 0], atol=1e-12)
    # Flip a coin until it shows 0, and count the rounds in two bits.
    repeat = Circuit(
        1,
        [
            ("h", (0,)),
            ("measure", (0,), 0),
            ("while", (), ("bit", 0), [("h", (0,)), ("measure", (0,), 0)]),
            ("set", (), 1, ("!", ("bit", 0))),
        ],
    )
    np.testing.assert_allclose(b.probabilities(repeat), [1, 0], atol=1e-10)
    assert b.bit_probabilities(repeat)["01"] == pytest.approx(1)
    forever = Circuit(
        1,
        [("x", (0,)), ("measure", (0,), 0), ("while", (), ("bit", 0), [("h", (0,))])],
    )
    with pytest.raises(ValueError, match="does not end"):
        b.probabilities(forever)


@pytest.mark.parametrize("backend", BACKENDS)
def test_things_a_dynamic_circuit_cannot_do(backend):
    b = get_backend(backend)
    circuit = Circuit(1, [("h", (0,)), ("measure", (0,), 0)])
    with pytest.raises(ValueError, match="state vector"):
        b.state(circuit)
    with pytest.raises(ValueError, match="no inverse"):
        circuit.inverse()
    block = Circuit(
        1,
        [
            ("measure", (0,), 0),
            ("if", (), ("bit", 0), [("rx", (0,), Parameter(0))], []),
        ],
    )
    assert block.n_params == 1
    with pytest.raises(ValueError, match="gradient"):
        b.gradient(block, [("Z", 1.0)], [0.2])


@pytest.mark.parametrize(
    ("gates", "message"),
    [
        ([("measure", (0,), -1)], "bit"),
        ([("if", (), ("nope", 1), [], [])], "expression"),
        ([("if", (), ("bit", 0), [("x", (5,))], [])], "outside"),
        ([("controlled", (0, 1), 1, "reset")], "control"),
        (
            [("if", (), ("bit", 0), [("amplitudes", (0,), [1, 0])], [])],
            "first gate",
        ),
    ],
)
def test_bad_dynamic_gates(gates, message):
    with pytest.raises(ValueError, match=message):
        Circuit(2, gates)


@pytest.mark.parametrize("backend", BACKENDS)
def test_gradient_with_noise_and_measurement(backend):
    b = get_backend(backend)
    circuit = Circuit(
        2,
        [
            ("ry", (0,), Parameter(0)),
            ("measure", (0,), 0),
            ("if", (), ("bit", 0), [("x", (1,))], []),
            ("ry", (1,), Parameter(1)),
        ],
    )
    x = np.array([0.4, -0.9])
    noise = NoiseModel(depolarizing=0.05)
    obs = [("IZ", 1.0)]
    for kwargs in ({}, {"noise": noise}):
        got = b.gradient(circuit, obs, x, **kwargs)
        step = 1e-6
        expected = [
            (
                b.expectation(circuit, obs, x + step * e, **kwargs)
                - b.expectation(circuit, obs, x - step * e, **kwargs)
            )
            / (2 * step)
            for e in np.eye(2)
        ]
        np.testing.assert_allclose(got, expected, atol=1e-6)


def test_noise_model_mistakes():
    with pytest.raises(ValueError, match="between 0 and 1"):
        NoiseModel(depolarizing=1.5)
    with pytest.raises(ValueError, match="qubits"):
        get_backend("pennylane").density_matrix(Circuit(13, []))


def test_qubit_wise_groups():
    groups = group_qubit_wise(
        [("ZZ", 1.0), ("ZI", 2.0), ("XX", 3.0), ("IX", 4.0), ("YY", 1.0), ("II", 5.0)]
    )
    assert [basis for basis, _ in groups] == ["ZZ", "XX", "YY"]
    assert sorted(word for _, terms in groups for word, _ in terms) == sorted(
        ["ZZ", "ZI", "XX", "IX", "YY"]
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_finite_shots_estimate_the_expectation(backend):
    b = get_backend(backend)
    circuit = Circuit(3, UNITARY)
    exact = b.expectation(circuit, OBS)
    estimate = b.expectation(circuit, OBS, shots=40_000, seed=1)
    assert estimate == pytest.approx(float(exact), abs=0.02)
    assert estimate == b.expectation(circuit, OBS, shots=40_000, seed=1)
    assert estimate != b.expectation(circuit, OBS, shots=40_000, seed=2)
    with pytest.raises(ValueError, match="shots"):
        b.expectation(circuit, OBS, shots=0)


def test_shots_and_sampling_with_noise():
    b = get_backend("pennylane")
    circuit = Circuit(1, [("x", (0,))])
    noise = NoiseModel(depolarizing=0.3)  # Z error leaves |1>, X and Y flip it
    bits = b.sample(circuit, shots=40_000, seed=0, noise=noise)
    assert bits.mean() == pytest.approx(0.8, abs=0.01)
    estimate = b.expectation(circuit, [("Z", 1.0)], noise=noise, shots=40_000)
    assert estimate == pytest.approx(-0.6, abs=0.02)
