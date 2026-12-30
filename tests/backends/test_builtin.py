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

"""qcml's own simulator against plain matrices, other libraries and small steps."""

import subprocess
import sys

import numpy as np
import pytest

from qcml import _native
from qcml.backends import builtin, check_backend, get_backend
from qcml.backends._matrix import MatrixBackend
from qcml.backends.base import Backend, WeightedForm, _pauli_action
from qcml.circuits import Circuit, Parameter
from tests import slow_versions as slow

BUILTIN = get_backend("qcml")

ANGLED = {"rx": 1, "ry": 1, "rz": 1, "p": 1, "u": 1, "crz": 2, "cp": 2, "cu": 2}
ANGLED |= {"rxx": 2, "ryy": 2, "rzz": 2, "pauli_rot": 3, "controlled": 3}
FIXED = {"h": 1, "x": 1, "y": 1, "z": 1, "s": 1, "t": 1, "cx": 2, "cz": 2, "swap": 2}
FIXED |= {"ccx": 3, "unitary": 2}


class Plain(MatrixBackend):
    """Multiplies the state by the matrix of each gate, one number at a time."""

    name = "plain"

    def _run(self, n, start, gates):
        for matrix, qubits in gates:
            start = slow.apply_matrix(start, matrix, qubits, n)
        return start


def _gate(rng, n, value):
    names = [k for k, size in {**ANGLED, **FIXED}.items() if size <= n]
    name = names[rng.integers(len(names))]
    size = ANGLED.get(name) or FIXED[name]
    qubits = tuple(int(q) for q in rng.permutation(n)[:size])
    if name in ("u", "cu"):
        return (name, qubits, value(), value(), value())
    if name == "pauli_rot":
        return (name, qubits, value(), "".join(rng.choice(list("IXYZ"), 3)))
    if name == "controlled":
        inner = [("rx", 2, 1), ("u", 2, 3), ("rzz", 1, 1)][rng.integers(3)]
        return (name, qubits, inner[1], inner[0], *(value() for _ in range(inner[2])))
    if name == "unitary":
        raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        return (name, qubits, np.linalg.qr(raw)[0])
    return (name, qubits, *([value()] if name in ANGLED else []))


def _circuit(rng, n, depth, trained=0.0, start=False, batch=None):
    count = 0

    def value():
        nonlocal count
        if rng.random() < trained:
            count += rng.random() < 0.8  # some parameters are used twice
            return Parameter(max(count - 1, 0), rng.normal(), rng.normal())
        return rng.normal(size=batch if rng.random() < 0.5 else None)

    gates = [_gate(rng, n, value) for _ in range(depth)] + [("gphase", (), 0.4)]
    if start:
        qubits = tuple(int(q) for q in rng.permutation(n)[: max(1, n - 1)])
        numbers = rng.normal(size=2 ** len(qubits)) + 1j
        gates.insert(0, ("amplitudes", qubits, numbers / np.linalg.norm(numbers)))
    return Circuit(n, gates)


def test_it_passes_the_check():
    check_backend(BUILTIN)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("start", [False, True])
def test_states_match_plain_matrices(n, start):
    rng = np.random.default_rng(n)
    for _ in range(10):
        circuit = _circuit(rng, n, 15, trained=0.3, start=start)
        params = rng.normal(size=(3, circuit.n_params))
        want = Plain().state(circuit, params)
        np.testing.assert_allclose(BUILTIN.state(circuit, params), want, atol=1e-12)
        got = BUILTIN.state(circuit, params[1])
        np.testing.assert_allclose(got, want[1], atol=1e-12)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_batches_inside_gates(n):
    rng = np.random.default_rng(n)
    for _ in range(10):
        circuit = _circuit(rng, n, 12, batch=4)
        want = Plain().state(circuit)
        np.testing.assert_allclose(BUILTIN.state(circuit), want, atol=1e-12)


def test_batches_of_matrices_and_start_states():
    rng = np.random.default_rng(0)
    matrices = np.linalg.qr(rng.normal(size=(3, 2, 2)))[0]
    starts = rng.normal(size=(3, 4))
    starts /= np.linalg.norm(starts, axis=1, keepdims=True)
    circuit = Circuit(
        3,
        [
            ("amplitudes", (2, 0), starts),
            ("unitary", (1,), matrices),
            ("controlled", (0, 2), 1, "unitary", matrices),
        ],
    )
    want = Plain().state(circuit)
    np.testing.assert_allclose(BUILTIN.state(circuit), want, atol=1e-12)
    with pytest.raises(ValueError, match="different sizes"):
        BUILTIN.state(Circuit(1, [("rx", (0,), np.ones(2)), ("ry", (0,), np.ones(3))]))


def test_many_qubits():
    """From 14 qubits on, gates are split over the processors in another way."""
    rng = np.random.default_rng(3)
    n = 15
    gates = []
    for name, size in {**ANGLED, **FIXED}.items():
        if name in ("unitary", "u", "cu", "pauli_rot", "controlled"):
            continue
        for qubits in ([0, 1, 2], [14, 0, 7], [3, 14, 1], [14, 13, 12]):
            angle = [Parameter(len(gates) % 7)] if name in ANGLED else []
            gates.append((name, tuple(qubits[:size]), *angle))
        gates.append(("ry", (int(rng.integers(n)),), 0.3))
    circuit = Circuit(n, gates)
    params = rng.normal(size=7)
    want = get_backend("qulacs").state(circuit, params)
    np.testing.assert_allclose(BUILTIN.state(circuit, params), want, atol=1e-11)
    word = "XIYIIIIZIIIIIYX"
    observable = [(word, 0.7), ("Z" + "I" * 14, 0.2), ("I" * 14 + "Y", 0.4)]
    objective = BUILTIN.expectation_objective(circuit, observable)
    value, gradient = objective.value_and_grad(params)
    assert value == pytest.approx(BUILTIN.expectation(circuit, observable, params))
    for k in range(7):
        step = 1e-5 * np.eye(7)[k]
        up, down = objective.value(params + step), objective.value(params - step)
        assert gradient[k] == pytest.approx((up - down) / 2e-5, abs=1e-7)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("start", [False, True])
def test_slopes_match_the_shift_rule(n, start):
    rng = np.random.default_rng(10 * n + start)
    for _ in range(6):
        circuit = _circuit(rng, n, 10, trained=0.6, start=start)
        if not circuit.n_params:
            continue
        words = ["".join(rng.choice(list("IXYZ"), n)) for _ in range(4)]
        observable = [(word, rng.normal()) for word in words]
        measured = [("expectation", observable), ("probabilities", (n - 1,))]
        measured += [("expectation", [("Z" * n, 1.0), ("X" * n, 2.0)])]
        params = rng.normal(size=(3, circuit.n_params))
        weights = rng.normal(size=(3, 4))
        values = BUILTIN.measured_values(circuit, params, measured)
        averages = BUILTIN.expectation(circuit, observable, params)
        np.testing.assert_allclose(averages, values[:, 0], atol=1e-11)
        want = Backend.measured_values(Plain(), circuit, params, measured)
        np.testing.assert_allclose(values, want, atol=1e-11)
        got = BUILTIN.weighted_gradient(circuit, params, measured, weights)
        want = Plain().weighted_gradient(circuit, params, measured, weights)
        np.testing.assert_allclose(got, want, atol=1e-10)
        some = BUILTIN.weighted_gradient(circuit, params, measured, weights, [0])
        np.testing.assert_allclose(some[:, 0], want[:, 0], atol=1e-10)
        value, slopes = BUILTIN.expectation_objective(
            circuit, observable
        ).value_and_grad(params[0])
        alone = Plain().gradient(circuit, observable, params[0])
        np.testing.assert_allclose(slopes, alone, atol=1e-10)
        assert value == pytest.approx(values[0, 0])


def test_overlaps_with_fixed_states():
    rng = np.random.default_rng(1)
    circuit = _circuit(rng, 3, 12, trained=0.9)
    others = [Plain().state(_circuit(rng, 3, 9)) for _ in range(2)]
    form = WeightedForm([("XYZ", 0.3)], [(1.5, others[0]), (-0.4, others[1])])
    params = rng.normal(size=circuit.n_params)
    value, slopes = BUILTIN.objective(circuit, form).value_and_grad(params)
    plain, want = Plain().objective(circuit, form).value_and_grad(params)
    assert value == pytest.approx(plain)
    np.testing.assert_allclose(slopes, want, atol=1e-10)
    # any other function: the shift rule
    any_function = BUILTIN.objective(circuit, lambda state: form(state))
    np.testing.assert_allclose(any_function.value_and_grad(params)[1], want, atol=1e-10)


def test_training_with_a_start_state_for_each_row():
    rng = np.random.default_rng(5)
    n, rows = 3, 4
    gates = [("rx", (0,), Parameter(0)), ("cx", (0, 2)), ("ry", (2,), Parameter(1))]
    observable = [("ZIZ", 0.7), ("IXI", -0.4)]
    starts = rng.normal(size=(rows, 2**n)) + 1j * rng.normal(size=(rows, 2**n))
    starts /= np.linalg.norm(starts, axis=1, keepdims=True)
    params, weights = rng.normal(size=(rows, 2)), rng.normal(size=(rows, 1))
    trained = builtin.Trainable(Circuit(n, gates), [("expectation", observable)])
    values = trained.values(params, starts)
    slopes = trained.gradient(params, lambda _: weights, start=starts)
    for row in range(rows):
        whole = Circuit(n, [("amplitudes", (0, 1, 2), starts[row]), *gates])
        value = BUILTIN.expectation(whole, observable, params[row])
        assert values[row, 0] == pytest.approx(value, abs=1e-12)
        slope = weights[row, 0] * BUILTIN.gradient(whole, observable, params[row])
        np.testing.assert_allclose(slopes[row], slope, atol=1e-12)
    with pytest.raises(ValueError, match="start state"):
        trained.values(params, starts[:3])


def test_wrong_input_of_the_compiled_part_is_refused():
    def run(kinds, qubits, angles, matrices=(), start=None, n=2):
        return _native.states(
            n,
            np.array(kinds, dtype=np.uint8),
            np.array(qubits, dtype=np.uint32),
            list(matrices),
            np.array(angles, dtype=float).reshape(1, -1),
            start,
        )

    assert run([10], [0, 1, 0], [0.0]).shape == (1, 4)
    pair = np.stack([np.eye(2, dtype=complex)] * 2)
    for wrong in (
        ([15], [0, 0, 0], [0.0]),
        ([0], [2, 0, 0], [0.0]),
        ([10], [1, 1, 0], [0.0]),
        ([12], [0, 1, 1], [0.0]),
        ([0], [0, 0], [0.0]),
        ([0], [0, 0, 0], [0.0, 1.0]),
        ([14], [0, 0, 0], [0.0]),
        ([14], [0, 0, 0], [0.0], [(pair, [0, 1])]),
        ([14], [0, 0, 0], [0.0], [(pair, [5])]),
        ([0], [0, 0, 0], [0.0], (), np.ones((1, 2), dtype=complex)),
        ([], [], [], (), None, 0),
    ):
        with pytest.raises(ValueError, match=r"."):
            run(*wrong)


def test_a_traced_value_gets_a_clear_error():
    jax = pytest.importorskip("jax")
    circuit = Circuit(1, [("rx", (0,), Parameter(0))])
    with pytest.raises(TypeError, match="pennylane"):
        jax.jit(lambda x: BUILTIN.state(circuit, x))(np.ones(1))


def test_circuits_and_algorithms_load_without_jax():
    """Neither JAX nor PennyLane is loaded, and a VQE runs."""
    code = """
import sys
for name in ("jax", "pennylane", "optax", "flax"):
    sys.modules[name] = None
import qcml.noise, qcml.error_correction, qcml.hardware, qcml.mitigation
from qcml.algorithms import hardware_efficient, vqe
from qcml.encoding import ChebyshevEncoding
result = vqe([("ZZ", 1.0), ("XI", 0.5)], hardware_efficient(2, 1))
assert abs(result.energy + 1.118034) < 1e-4, result.energy
print(ChebyshevEncoding(2).kernel_derivative([[0.1]], [[0.4]]))
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize(("n", "rows"), [(1, 3), (4, 5), (10, 3), (15, 2)])
def test_means_of_many_words_at_once(n, rows):
    """Below and above the sizes at which the Rust code cuts a state into pieces."""
    rng = np.random.default_rng(n)
    states = rng.normal(size=(rows, 2**n)) + 1j * rng.normal(size=(rows, 2**n))
    words = ["".join(rng.choice(list("IXYZ"), n)) for _ in range(6)] + ["Z" * n]
    means = builtin.word_means(states, words, n)
    index = np.arange(2**n)
    for word, column in zip(words, means.T, strict=True):
        flip, phase = _pauli_action(word)
        moved = phase * states[:, index ^ flip]
        expected = np.sum(states.conj() * moved, axis=1).real
        np.testing.assert_allclose(column, expected, rtol=1e-10, atol=1e-8)
    assert builtin.word_means(states, [], n).shape == (rows, 0)


def _every_kind_of_gate():
    p = [Parameter(i) for i in range(4)]
    return Circuit(
        3,
        [
            ("h", (0,)),
            ("u", (1,), p[0], p[1], 0.3),
            ("cu", (0, 2), 0.4, p[2], p[3]),
            ("rxx", (0, 1), p[0]),
            ("pauli_rot", (0, 1, 2), p[1], "XYZ"),
            ("s", (2,)),
            ("ccx", (0, 1, 2)),
            ("crz", (1, 2), Parameter(2, 0.5, 0.1)),
            ("gphase", (), p[3]),
            ("delay", (1,), 2.0),
        ],
    )


def test_a_prepared_circuit_gives_the_states_of_the_bound_circuit():
    backend = get_backend("qcml")
    circuit = _every_kind_of_gate()
    params = np.random.default_rng(5).uniform(-3, 3, (3, 4))
    # a bound circuit has no parameters, so it goes through other code than this one
    expected = [Plain().state(circuit.bind(row)) for row in params]
    for _ in range(2):  # the second time from what was kept
        np.testing.assert_allclose(backend.state(circuit, params), expected, atol=1e-12)
        np.testing.assert_allclose(
            backend.state(circuit, params[1]), expected[1], atol=1e-12
        )


def test_a_circuit_with_a_matrix_is_not_kept():
    matrix = np.array([[0, 1], [1, 0]], dtype=complex)
    circuit = Circuit(1, [("unitary", (0,), matrix)])
    backend = get_backend("qcml")
    first = backend.state(circuit)
    stored = circuit.gates[0][2]
    if stored.flags.writeable:  # a changed matrix must be seen
        stored[:] = np.eye(2)
        np.testing.assert_allclose(backend.state(circuit), [1, 0])
    np.testing.assert_allclose(first, [0, 1])
