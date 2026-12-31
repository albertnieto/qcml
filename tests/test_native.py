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

"""The compiled loops against the same loops in plain Python, and their speed."""

import numpy as np
import pytest

from qcml import _native
from qcml.backends import Backend, get_backend
from qcml.backends.density import apply_channels
from qcml.circuits import Circuit, Parameter
from qcml.circuits.matrices import gate_matrix
from qcml.error_correction import _graph, logical_error_rate, surface_code
from qcml.noise import NoiseModel
from qcml.stabilizer import StabilizerState
from tests import slow_versions as slow


def _complex(rng, *shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


# --- random bits --------------------------------------------------------------------


@pytest.mark.parametrize("count", [0, 1, 2, 7, 1000])
@pytest.mark.parametrize(
    "key", [(0, 0), (1, 2), (0xFFFFFFFF, 0xFFFFFFFF), (0x1BD11BDA, 7)]
)
def test_threefry_matches_python(key, count):
    np.testing.assert_array_equal(
        _native.threefry(*key, count), slow.threefry(*key, count)
    )


# --- density matrices ---------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("filled", [1.0, 0.3])
def test_channels_match_python(n, filled):
    """Matrices without any symmetry, so that a wrong index cannot hide.

    Zeros choose other ways through the code, and leave rows without a term.
    """
    rng = np.random.default_rng(n)
    for k_most in (1, 2, 3, 4):
        channels = []
        for _ in range(12):
            k = rng.integers(1, min(n, k_most) + 1)
            shape = (rng.integers(1, 4), 2**k, 2**k)
            kraus = _complex(rng, *shape) * (rng.random(shape) < filled) / 2**k
            channels.append((kraus, tuple(rng.permutation(n)[:k])))
        rho = _complex(rng, 2**n, 2**n)
        before = rho.copy()
        got = apply_channels(rho, channels)
        np.testing.assert_array_equal(rho, before)
        want = slow.apply_channels(rho, channels)
        np.testing.assert_allclose(got, want, atol=1e-12 * max(1, abs(want).max()))


def test_channels_on_many_qubits():
    """From 8 qubits on, several cores share the work."""
    rng = np.random.default_rng(1)
    channels = []
    for qubits in [(0,), (8,), (4,), (0, 8), (8, 0), (3, 4), (7, 8), (8, 1, 4), (0,)]:
        size = 2 ** len(qubits)
        channels.append((_complex(rng, 2, size, size) / size, qubits))
    rho = _complex(rng, 512, 512)
    want = slow.apply_channels(rho, channels)
    got = apply_channels(rho, channels)
    np.testing.assert_allclose(got, want, atol=1e-11 * abs(want).max())


def test_no_channels_give_a_copy():
    rho = np.eye(4, dtype=complex)
    got = apply_channels(rho, [])
    got[0, 0] = 5
    assert rho[0, 0] == 1


def test_wrong_channels_are_an_error():
    rho, one = np.eye(4, dtype=complex), np.eye(2, dtype=complex)[None]
    for kraus, qubits in [(one, (2,)), (one, (0, 0)), (one, (0, 1)), (one, ())]:
        with pytest.raises(ValueError, match=r"qubits|Kraus"):
            apply_channels(rho, [(kraus, qubits)])
    with pytest.raises(ValueError, match="rho"):
        apply_channels(np.eye(3), [(one, (0,))])


def test_a_backend_can_replace_one_step_or_many():
    pytest.importorskip("pennylane")
    calls = []

    class OneStep(Backend):
        def state(self, circuit, params=None):
            return get_backend("pennylane").state(circuit, params)

        def apply_kraus(self, rho, kraus, qubits):
            calls.append("one")
            return super().apply_kraus(rho, kraus, qubits)

    class Many(OneStep):
        def apply_channels(self, rho, channels):
            calls.append(len(channels))
            return super().apply_channels(rho, channels)

    gates = [("h", (0,)), ("cx", (0, 1)), ("measure", (0,), 0), ("ry", (1,), 0.3)]
    circuit, noise = Circuit(2, gates), NoiseModel(depolarizing=0.1)
    want = get_backend("pennylane").density_matrix(circuit, noise=noise)
    got = OneStep().density_matrix(circuit, noise=noise)
    np.testing.assert_allclose(got, want, atol=1e-14)
    assert set(calls) == {"one"}
    calls.clear()
    np.testing.assert_allclose(
        Many().density_matrix(circuit, noise=noise), want, atol=1e-14
    )
    # h, cx and three errors; two results; then ry and its error for each of them
    assert [c for c in calls if c != "one"] == [5, 1, 1, 2, 2]


# --- the decoder ----------------------------------------------------------------------


@pytest.mark.parametrize("errors", ["x", "z"])
@pytest.mark.parametrize(
    ("distance", "rounds"), [(2, 1), (3, 1), (5, 1), (3, 3), (4, 5)]
)
def test_decoder_makes_the_choices_of_the_python_version(distance, rounds, errors):
    code = surface_code(distance)
    edges, vertices = _graph(code, errors, rounds)
    checks = rounds * len(code.z_checks)
    around = [[] for _ in range(vertices)]
    for number, (u, v, _) in enumerate(edges):
        around[u].append(number)
        around[v].append(number)
    rng = np.random.default_rng(distance)
    for lost in (0, 0, 3):
        erased = np.sort(rng.permutation(len(edges))[:lost])
        defects = rng.random((60, checks)) < rng.random((60, 1)) / 2
        got = _native.union_find(
            np.array(edges), vertices, code.n_qubits, defects, erased
        )
        for row, flips in zip(defects, got):
            want = np.zeros(code.n_qubits, dtype=int)
            found = {int(v) for v in np.flatnonzero(row)}
            for e in slow.union_find(edges, around, checks, found, list(erased)):
                if edges[e][2] >= 0:
                    want[edges[e][2]] ^= 1
            np.testing.assert_array_equal(flips, want)


def test_error_rates_are_those_of_version_0_4_1():
    """The same random numbers, so exactly the same rates."""
    code = surface_code(3)
    rates = [
        logical_error_rate(code, 0.08, shots=400, seed=5)[0],
        logical_error_rate(code, 0.05, shots=400, seed=2, errors="z")[0],
        logical_error_rate(code, 0.03, 400, 1, measurement_error=0.03)[0],
        logical_error_rate(code, 0.03, 400, 1, measurement_error=0.03, rounds=2)[0],
    ]
    assert rates == [0.0775, 0.035, 0.085, 0.055]


def test_a_wrong_graph_is_an_error():
    edges, defects = np.array([[0, 5, 0]]), np.zeros((1, 2), dtype=bool)
    none = np.array([], dtype=np.int64)
    for bad in [(edges, 3, 1), (np.array([[0, 1, 4]]), 3, 1), (edges, 1, 1)]:
        with pytest.raises(ValueError, match="graph"):
            _native.union_find(*bad, defects, none)


# --- the stabilizer simulator ---------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 3, 7, 40, 200])
def test_tables_match_python(n):
    """200 qubits: rows longer than the 128 values that are counted at once."""
    rng = np.random.default_rng(n)
    fast, python = StabilizerState(n), slow.SlowState(n)
    for _ in range(6 if n > 100 else 40):
        gates = []
        for kind in rng.integers(3, size=3 * n):
            a, b = rng.permutation(max(n, 2))[:2]
            if n == 1:
                a, b, kind = 0, 0, kind % 2
            gates.append((kind, a, b))
        table = np.array(gates)
        fast._gates(table)
        python._gates(table)
        a, seed = int(rng.integers(n)), int(rng.integers(100))
        results = [s.measure(a, np.random.default_rng(seed)) for s in (fast, python)]
        assert results[0] == results[1]
        for one, other in [(fast.x, python.x), (fast.z, python.z), (fast.r, python.r)]:
            np.testing.assert_array_equal(one[:-1], other[:-1])  # last: working space


def test_a_wrong_qubit_is_an_error():
    state = StabilizerState(2)
    for action in (lambda: state.h(2), lambda: state.cx(0, -1)):
        with pytest.raises(ValueError, match="qubit"):
            action()
    with pytest.raises((ValueError, OverflowError)):
        state.measure(2, np.random.default_rng(0))


@pytest.mark.parametrize("qubits", [(0,), (3,), (4, 1), (2, 0, 4), (11, 0)])
def test_apply_matrix_matches_the_python_loop(qubits):
    n = 13 if 11 in qubits else 5  # 13 qubits: more than one piece of the Rust loop
    rng = np.random.default_rng(7)

    def random(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    state, matrix = random(2**n), random(2 ** len(qubits), 2 ** len(qubits))
    np.testing.assert_allclose(
        _native.apply_matrix(state, matrix, list(qubits)),
        slow.apply_matrix(state, matrix, qubits, n),
        rtol=0,
        atol=1e-10,
    )


@pytest.mark.parametrize("qubits", [(0,), (2,), (2, 0), (0, 1, 2)])
def test_apply_qutrit_channel_matches_numpy(qubits):
    n, k = 3, len(qubits)
    rng = np.random.default_rng(11)

    def random(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    rho, kraus = random(9**n), random(2, 3**k, 3**k)
    expected = 0
    for matrix in kraus:
        tensor = matrix.reshape((3,) * (2 * k))
        inputs = list(range(k, 2 * k))
        half = np.tensordot(tensor, rho.reshape((3,) * (2 * n)), (inputs, list(qubits)))
        half = np.moveaxis(half, range(k), qubits)
        columns = [n + q for q in qubits]
        whole = np.tensordot(tensor.conj(), half, (inputs, columns))
        expected = expected + np.moveaxis(whole, range(k), columns)
    np.testing.assert_allclose(
        _native.apply_qutrit_channel(rho, kraus, list(qubits)),
        expected.reshape(-1),
        rtol=0,
        atol=1e-10,
    )


def _gate_by_gate(n, gates):
    """The final state with one matrix product per gate."""
    state = np.zeros(2**n, dtype=complex)
    state[0] = 1
    for name, qubits, *values in gates:
        matrix = np.asarray(gate_matrix(name, len(qubits), values), dtype=complex)
        state = _native.apply_matrix(state, np.ascontiguousarray(matrix), list(qubits))
    return state


@pytest.mark.parametrize("n", [1, 2, 3, 4, 7, 9, 10, 12, 14, 15])
def test_gates_done_together_equal_single_gates(n):
    """Layers of Hadamard and phase gates run in a few passes, also in odd orders."""
    rng = np.random.default_rng(n)
    one = ["h"] * 4 + ["rz", "p", "z", "ry", "x"]
    two = ["rzz", "cp", "crz", "cz"] * 2 + ["cx"]
    for repeat in range(6):
        gates = [("h", (int(q),)) for q in rng.permutation(n)[: n - repeat % 2]]
        for _ in range(60):
            if n > 1 and rng.random() < 0.6:
                name, qubits = rng.choice(two), rng.choice(n, 2, replace=False)
            else:
                name, qubits = rng.choice(one), rng.choice(n, 1)
            angle = [] if name in ("h", "z", "x", "cz", "cx") else [rng.normal() * 3]
            gates.append((str(name), tuple(int(q) for q in qubits), *angle))
        if repeat > 3:  # the same layer again, and with one other angle
            layer = [("h", (q,)) for q in range(n)]
            layer += [("rz", (q,), 0.3 * q) for q in range(n)]
            layer += [("rzz", (q, q + 1), 0.7 * q) for q in range(n - 1)]
            gates += layer + layer + layer[:-1] + [("rz", (0,), 0.1)]
        state = get_backend("qcml").state(Circuit(n, gates))
        np.testing.assert_allclose(state, _gate_by_gate(n, gates), atol=1e-13)


def test_each_row_has_its_own_phases():
    rng = np.random.default_rng(0)
    angles = rng.normal(size=(5, 3))
    layer = [("h", (q,)) for q in range(3)]
    layer += [("rz", (q,), Parameter(q)) for q in range(3)] + [("cz", (0, 2))]
    states = get_backend("qcml").state(Circuit(3, layer * 2), angles)
    for state, row in zip(states, angles, strict=True):
        gates = [(g[0], g[1], *(row[p.index] for p in g[2:])) for g in layer * 2]
        np.testing.assert_allclose(state, _gate_by_gate(3, gates), atol=1e-14)
