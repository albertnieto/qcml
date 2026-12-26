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

"""Every backend must give the same states as the exact gate matrices."""

import sys

import jax
import jax.numpy as jnp
import numpy as np
import pennylane as qml
import pytest

from qcml.backends import get_backend
from qcml.circuits import Circuit, Parameter, get_ansatz

BACKENDS = ("pennylane", "qiskit", "cirq", "qutip", "qulacs")

I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
H = (X + Z) / np.sqrt(2)
PAULI = {"I": I, "X": X, "Y": Y, "Z": Z}


def kron(*matrices):
    out = np.eye(1)
    for m in matrices:
        out = np.kron(out, m)
    return out


def rot(pauli, t):
    return np.cos(t / 2) * np.eye(len(pauli)) - 1j * np.sin(t / 2) * pauli


def u(theta, phi, lam):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array(
        [
            [c, -np.exp(1j * lam) * s],
            [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c],
        ]
    )


def controlled(matrix, n_controls=1):
    out = np.eye(len(matrix) * 2**n_controls, dtype=complex)
    out[-len(matrix) :, -len(matrix) :] = matrix
    return out


SWAP = np.eye(4)[[0, 2, 1, 3]]
MATRIX = {
    "h": lambda: H,
    "x": lambda: X,
    "y": lambda: Y,
    "z": lambda: Z,
    "s": lambda: np.diag([1, 1j]),
    "t": lambda: np.diag([1, np.exp(1j * np.pi / 4)]),
    "rx": lambda t: rot(X, t),
    "ry": lambda t: rot(Y, t),
    "rz": lambda t: rot(Z, t),
    "p": lambda t: np.diag([1, np.exp(1j * t)]),
    "u": u,
    "cx": lambda: controlled(X),
    "cz": lambda: controlled(Z),
    "swap": lambda: SWAP,
    "ccx": lambda: controlled(X, 2),
    "crz": lambda t: controlled(rot(Z, t)),
    "cp": lambda t: controlled(np.diag([1, np.exp(1j * t)])),
    "cu": lambda a, b, c: controlled(u(a, b, c)),
    "rxx": lambda t: rot(kron(X, X), t),
    "ryy": lambda t: rot(kron(Y, Y), t),
    "rzz": lambda t: rot(kron(Z, Z), t),
}


def embed(matrix, qubits, n):
    """``matrix`` on ``qubits`` (first one most significant) of ``n`` qubits."""
    rest = [q for q in range(n) if q not in qubits]
    order = [*qubits, *rest]
    full = np.kron(matrix, np.eye(2 ** len(rest))).reshape([2] * (2 * n))
    axes = [order.index(q) for q in range(n)]
    return full.transpose(axes + [a + n for a in axes]).reshape(2**n, 2**n)


def random_start(n, seed=0):
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    return psi / np.linalg.norm(psi)


def check(backend, gate, matrix, n=4):
    """The gate applied to a random state equals the matrix applied to it."""
    psi = random_start(n)
    circuit = Circuit(n, [("amplitudes", tuple(range(n)), psi), gate])
    expected = embed(matrix, gate[1], n) @ psi if gate[1] else matrix[0, 0] * psi
    state = np.asarray(get_backend(backend).state(circuit))
    np.testing.assert_allclose(state, expected, atol=1e-10)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", MATRIX)
def test_named_gate(backend, name):
    values = [0.7, -1.3, 2.1][: MATRIX[name].__code__.co_argcount]
    matrix = MATRIX[name](*values)
    n_qubits = int(np.log2(len(matrix)))
    check(backend, (name, (2, 0, 3)[:n_qubits], *values), matrix)


@pytest.mark.parametrize("backend", BACKENDS)
def test_general_gates(backend):
    check(backend, ("gphase", (), 0.4), np.array([[np.exp(0.4j)]]))
    word = kron(X, Y, Z)
    check(backend, ("pauli_rot", (3, 0, 2), 0.9, "XYZ"), rot(word, 0.9))
    matrix, _ = np.linalg.qr(random_start(4, 1).reshape(4, 4))
    check(backend, ("unitary", (2, 1), matrix), matrix)
    check(
        backend,
        ("controlled", (1, 3, 0), 2, "ry", 0.8),
        controlled(rot(Y, 0.8), 2),
    )
    check(
        backend,
        ("controlled", (3, 1), 1, "u", 0.3, 0.2, 0.1),
        controlled(u(0.3, 0.2, 0.1)),
    )
    check(backend, ("controlled", (3, 0, 2), 1, "swap"), controlled(SWAP))


@pytest.mark.parametrize("backend", BACKENDS)
def test_controlled_global_phase_acts_on_the_control(backend):
    n = 3
    psi = random_start(n)
    circuit = Circuit(
        n, [("amplitudes", (0, 1, 2), psi), ("controlled", (1,), 1, "gphase", 0.6)]
    )
    expected = embed(np.diag([1, np.exp(0.6j)]), (1,), n) @ psi
    state = np.asarray(get_backend(backend).state(circuit))
    np.testing.assert_allclose(state, expected, atol=1e-10)


@pytest.mark.parametrize("backend", BACKENDS)
def test_amplitudes_on_some_qubits(backend):
    circuit = Circuit(2, [("amplitudes", (1,), [0.6, 0.8])])
    state = np.asarray(get_backend(backend).state(circuit))
    np.testing.assert_allclose(state, [0.6, 0.8, 0, 0], atol=1e-12)


def random_circuit(n=4, depth=40, seed=3):
    rng = np.random.default_rng(seed)
    gates = []
    for _ in range(depth):
        name = str(rng.choice(list(MATRIX)))
        matrix_fn = MATRIX[name]
        values = rng.uniform(-3, 3, matrix_fn.__code__.co_argcount).tolist()
        size = int(np.log2(len(matrix_fn(*values))))
        qubits = tuple(rng.permutation(n)[:size].tolist())
        gates.append((name, qubits, *values))
    return Circuit(n, gates)


@pytest.mark.parametrize("backend", BACKENDS)
def test_random_circuit(backend):
    circuit = random_circuit()
    expected = np.zeros(16, dtype=complex)
    expected[0] = 1
    for name, qubits, *values in circuit.gates:
        expected = embed(MATRIX[name](*values), qubits, 4) @ expected
    state = np.asarray(get_backend(backend).state(circuit))
    np.testing.assert_allclose(state, expected, atol=1e-10)


PARAMETRIC = Circuit(
    2,
    [
        ("ry", (0,), Parameter(0)),
        ("h", (1,)),
        ("cu", (0, 1), Parameter(1), 0.2, Parameter(0, scale=2.0)),
    ],
)


@pytest.mark.parametrize("backend", BACKENDS)
def test_batches_keep_their_axis(backend):
    b = get_backend(backend)
    params = np.array([[0.1, 0.2], [1.0, -1.0], [2.0, 0.5]])
    batched = np.asarray(b.state(PARAMETRIC, params))
    assert batched.shape == (3, 4)
    for row, state in zip(params, batched, strict=True):
        np.testing.assert_allclose(state, b.state(PARAMETRIC, row), atol=1e-12)
    assert np.asarray(b.state(PARAMETRIC, params[:1])).shape == (1, 4)
    fixed = Circuit(1, [("h", (0,))])
    assert np.asarray(b.state(fixed, np.zeros((3, 0)))).shape == (3, 2)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("values", [[0.1], [0.1, 0.2, 0.3]])
def test_wrong_number_of_parameters(backend, values):
    with pytest.raises(ValueError, match="2 parameter"):
        get_backend(backend).state(PARAMETRIC, values)


@pytest.mark.parametrize("backend", BACKENDS)
def test_probabilities_expectation_and_sample(backend):
    b = get_backend(backend)
    circuit = random_circuit(n=3, seed=5)
    psi = np.asarray(b.state(circuit))
    probs = np.abs(psi) ** 2
    np.testing.assert_allclose(b.probabilities(circuit), probs, atol=1e-12)
    marginal = probs.reshape(2, 2, 2).sum(axis=1).T.ravel()
    np.testing.assert_allclose(
        b.probabilities(circuit, qubits=[2, 0]), marginal, atol=1e-12
    )
    observable = [("ZIX", 0.5), ("IYI", -2.0), ("III", 0.25)]
    matrix = sum(c * kron(*(PAULI[p] for p in word)) for word, c in observable)
    np.testing.assert_allclose(
        b.expectation(circuit, observable), np.vdot(psi, matrix @ psi).real, atol=1e-10
    )
    bits = b.sample(Circuit(2, [("x", (1,))]), shots=5, seed=1)
    np.testing.assert_array_equal(bits, [[0, 1]] * 5)
    many = b.sample(circuit, shots=20000, seed=2)
    np.testing.assert_allclose(many.mean(axis=0)[0], probs[4:].sum(), atol=0.02)


def test_bad_requests():
    with pytest.raises(ValueError, match="unknown backend"):
        get_backend("nope")
    b = get_backend("pennylane")
    circuit = Circuit(2, [])
    with pytest.raises(ValueError, match="Pauli word"):
        b.expectation(circuit, [("Z", 1.0)])
    with pytest.raises(ValueError, match="qubits"):
        b.probabilities(circuit, qubits=[0, 0])
    with pytest.raises(ValueError, match="shots"):
        b.sample(circuit, shots=0)


def test_jax_jit_vmap_and_grad():
    b = get_backend("pennylane")

    def energy(params):
        return b.expectation(PARAMETRIC, [("ZZ", 1.0)], params)

    params = jnp.array([0.4, -0.7])
    value, grad = jax.jit(jax.value_and_grad(energy))(params)
    step = 1e-6
    numeric = [
        (energy(params + step * e) - energy(params - step * e)) / (2 * step)
        for e in jnp.eye(2)
    ]
    np.testing.assert_allclose(grad, numeric, atol=1e-6)
    np.testing.assert_allclose(value, energy(np.asarray(params)), atol=1e-12)
    batch = jnp.stack([params, 2 * params])
    np.testing.assert_allclose(
        jax.vmap(energy)(batch), energy(np.asarray(batch)), atol=1e-12
    )


def test_cu_matches_measure_then_condition():
    """The QCNN circuits measure a qubit, then rotate another one if it was 1."""
    dev = qml.device("default.qubit", wires=3)

    @qml.qnode(dev)
    def measured():
        for w, angle in enumerate((0.3, 1.1, 2.0)):
            qml.RY(angle, wires=w)
        qml.CNOT(wires=[0, 1])
        qml.CNOT(wires=[1, 2])
        qml.cond(qml.measure(0), qml.U3)(0.5, 0.6, 0.7, wires=1)
        return qml.probs(wires=[1, 2])

    circuit = Circuit(
        3,
        [("ry", (w,), a) for w, a in enumerate((0.3, 1.1, 2.0))]
        + [("cx", (0, 1)), ("cx", (1, 2)), ("cu", (0, 1), 0.5, 0.6, 0.7)],
    )
    probs = get_backend("pennylane").probabilities(circuit, qubits=[1, 2])
    np.testing.assert_allclose(probs, measured(), atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_controlled_general_gates_and_amplitude_order(backend):
    matrix, _ = np.linalg.qr(random_start(4, 1).reshape(4, 4))
    check(
        backend,
        ("controlled", (1, 3, 0), 1, "unitary", matrix),
        controlled(matrix),
    )
    check(
        backend,
        ("controlled", (2, 0, 3, 1), 2, "pauli_rot", 0.7, "XZ"),
        controlled(rot(kron(X, Z), 0.7), 2),
    )
    psi = random_start(2, 4)
    state = get_backend(backend).state(Circuit(3, [("amplitudes", (2, 0), psi)]))
    np.testing.assert_allclose(state, embed_start(psi, (2, 0), 3), atol=1e-12)


def embed_start(psi, qubits, n):
    """``psi`` on ``qubits`` with the other qubits in ``|0>``."""
    rest = [q for q in range(n) if q not in qubits]
    order = [*qubits, *rest]
    zero = np.eye(2 ** len(rest))[0]
    vector = np.kron(psi, zero).reshape((2,) * n)
    return vector.transpose([order.index(q) for q in range(n)]).ravel()


@pytest.mark.parametrize("backend", BACKENDS)
def test_batched_gate_values(backend):
    """A value may itself be a batch, not only the parameters."""
    b = get_backend(backend)
    angles = np.array([0.1, 1.2, 2.3])
    starts = np.stack([random_start(1, seed) for seed in range(3)])
    matrices = np.stack([rot(X, a) for a in angles])
    circuit = Circuit(
        2,
        [
            ("amplitudes", (0,), starts),
            ("ry", (1,), angles),
            ("unitary", (1,), matrices),
            ("controlled", (0, 1), 1, "p", angles),
        ],
    )
    batched = np.asarray(b.state(circuit))
    assert batched.shape == (3, 4)
    for i, angle in enumerate(angles):
        one = Circuit(
            2,
            [
                ("amplitudes", (0,), starts[i]),
                ("ry", (1,), angle),
                ("unitary", (1,), matrices[i]),
                ("controlled", (0, 1), 1, "p", angle),
            ],
        )
        np.testing.assert_allclose(batched[i], b.state(one), atol=1e-12)
    body = Circuit(2, circuit.gates[1:])
    round_trip = Circuit(2, [*circuit.gates, *body.inverse().gates])
    start_only = Circuit(2, circuit.gates[:1])
    np.testing.assert_allclose(b.state(round_trip), b.state(start_only), atol=1e-12)


def test_jax_values_inside_a_compiled_function():
    b = get_backend("pennylane")

    @jax.jit
    def run(x, matrix):
        return b.state(Circuit(1, [("amplitudes", (0,), x), ("unitary", (0,), matrix)]))

    np.testing.assert_allclose(
        run(jnp.array([0.6, 0.8]), jnp.asarray(X, dtype=complex)), [0.8, 0.6]
    )


def as_gate_list(ops):
    """PennyLane operations as qcml gates; "measure, then rotate" becomes ``cu``."""
    gates = []
    for op in ops:
        name = type(op).__name__
        wires = tuple(op.wires.tolist())
        if name == "MidMeasure":
            continue
        if name == "Conditional":
            (control,) = op.meas_val.measurements[0].wires.tolist()
            target = op.base.wires.tolist()[0]
            gates.append(("cu", (control, target), *op.base.data))
        elif name in ("ArbitraryUnitary", "QubitUnitary"):
            gates.append(("unitary", wires, np.asarray(qml.matrix(op))))
        elif name == "RY":
            gates.append(("ry", wires, op.data[0]))
        elif name == "CZ":
            gates.append(("cz", wires))
        elif name == "U3":
            gates.append(("u", wires, *op.data))
        else:
            gates.extend(as_gate_list(op.decomposition()))
    return gates


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", ["qcnn", "one_kernel", "two_kernels"])
def test_gate_list_matches_the_existing_qcnn_circuits(backend, name):
    ansatz = get_ansatz(name)
    n = 4
    rng = np.random.default_rng(1)
    weights = rng.uniform(-3, 3, ansatz.shape(n, layers=2))
    keep = ansatz.keep(n, layers=2)
    angles = rng.uniform(-3, 3, n)

    def today():
        for wire, angle in enumerate(angles):
            qml.RY(angle, wires=wire)
        ansatz.apply(weights, range(n), layers=2)

    @qml.qnode(qml.device("default.qubit", wires=n))
    def run():
        today()
        return qml.probs(wires=keep)

    tape = qml.tape.make_qscript(today)()
    circuit = Circuit(n, as_gate_list(tape.operations))
    np.testing.assert_allclose(
        get_backend(backend).probabilities(circuit, qubits=keep), run(), atol=1e-10
    )


def test_a_missing_backend_library_says_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "qiskit", None)  # makes "import qiskit" fail
    for name in [m for m in sys.modules if m.startswith("qiskit.")]:
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.delitem(sys.modules, "qcml.backends.qiskit", raising=False)
    with pytest.raises(ImportError, match=r"pip install 'qcml\[qiskit\]'"):
        get_backend("qiskit")
