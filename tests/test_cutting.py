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
from qcml.cutting import WIRE_TERMS, cut_expectation, cut_wires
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


def _exact(circuit, observable):
    return float(get_backend("pennylane").expectation(circuit, observable))


GATE_CUT = Circuit(
    2, [("ry", (0,), 0.4), ("ry", (1,), 1.1), ("rzz", (0, 1), 0.7), ("ry", (0,), 0.3)]
)
CHAIN = Circuit(
    3,
    [
        ("ry", (0,), 0.4),
        ("cx", (0, 1)),
        ("rx", (1,), 0.9),
        ("cx", (1, 2)),
        ("ry", (2,), 0.5),
        ("h", (0,)),
    ],
)
WORDS = [("ZZI", 1.0), ("XIX", -0.5), ("IYZ", 0.3), ("III", 0.2)]


@pytest.mark.parametrize("seed", range(3))
def test_gate_cutting_with_shots_is_close_to_the_exact_value(seed):
    observable = [("ZZ", 1.0), ("XI", 0.5)]
    exact = _exact(GATE_CUT, observable)
    shots = 40_000
    result = cut_expectation(GATE_CUT, observable, [0], shots=shots, seed=seed)
    # one shot has size at most kappa = sqrt(overhead) for each word
    bound = 5 * np.sqrt(result.sampling_overhead / shots) * 1.5
    assert abs(result.value - exact) < bound
    again = cut_expectation(GATE_CUT, observable, [0], shots=shots, seed=seed)
    assert again.value == result.value
    other = cut_expectation(GATE_CUT, observable, [0], shots=shots, seed=seed + 100)
    assert other.value != result.value


def test_gate_cutting_with_shots_is_unbiased():
    observable = [("ZZ", 1.0)]
    values = [
        cut_expectation(GATE_CUT, observable, [0], shots=20, seed=s).value
        for s in range(1500)
    ]
    error = np.std(values) / np.sqrt(len(values))
    assert abs(np.mean(values) - _exact(GATE_CUT, observable)) < 4 * error


def test_the_eight_terms_add_up_to_doing_nothing():
    """Equation 21 of Peng et al.: ``A = sum_i c_i Tr(A O_i) rho_i``."""
    rng = np.random.default_rng(0)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    paulis = {
        "I": np.eye(2),
        "X": np.array([[0, 1], [1, 0]]),
        "Y": np.array([[0, -1j], [1j, 0]]),
        "Z": np.diag([1, -1]),
    }
    backend = get_backend("pennylane")
    total = 0
    for sign, letter, preparation in WIRE_TERMS:
        state = np.asarray(
            backend.state(Circuit(1, [(g, (0,), *v) for g, *v in preparation]))
        )
        total = total + sign / 2 * np.trace(a @ paulis[letter]) * np.outer(
            state, state.conj()
        )
    np.testing.assert_allclose(total, a, atol=1e-12)


@pytest.mark.parametrize(
    ("cuts", "widths"),
    [
        ([(1, 3)], (2, 2)),
        ([(1, 2)], (2, 2)),
        ([(0, 2), (1, 3)], None),
        ([(1, 3), (2, 4)], None),
    ],
)
def test_wire_cutting_gives_the_exact_value(cuts, widths):
    result = cut_wires(CHAIN, WORDS, cuts)
    assert result.value == pytest.approx(_exact(CHAIN, WORDS), abs=1e-9)
    assert result.n_cuts == len(cuts)
    assert result.sampling_overhead == 16 ** len(cuts)
    if widths:
        assert result.widths == widths


@pytest.mark.parametrize("seed", range(20))
def test_wire_cutting_of_random_circuits(seed):
    rng = np.random.default_rng(seed)
    gates = []
    for _ in range(8):
        a, b = (int(q) for q in rng.choice(3, 2, replace=False))
        gates.append(
            [
                ("cx", (a, b)),
                ("ry", (a,), float(rng.uniform(-3, 3))),
                ("t", (a,)),
                ("rxx", (a, b), float(rng.uniform(-3, 3))),
                ("gphase", (), 0.3),
            ][int(rng.integers(5))]
        )
    circuit = Circuit(3, gates)
    cuts = [(int(rng.integers(3)), int(rng.integers(len(gates) + 1))) for _ in range(2)]
    words = ["".join(rng.choice(list("IXYZ"), 3)) for _ in range(3)]
    observable = [(word, float(rng.normal())) for word in words]
    result = cut_wires(circuit, observable, cuts)
    assert result.value == pytest.approx(_exact(circuit, observable), abs=1e-9)


def test_wire_cutting_with_shots():
    exact = _exact(CHAIN, WORDS)
    shots = 100_000
    result = cut_wires(CHAIN, WORDS, [(1, 3)], shots=shots, seed=1)
    assert abs(result.value - exact) < 5 * 4 / np.sqrt(shots) * 2
    values = [
        cut_wires(CHAIN, WORDS, [(1, 3)], shots=20, seed=s).value for s in range(800)
    ]
    assert abs(np.mean(values) - exact) < 4 * np.std(values) / np.sqrt(len(values))


@pytest.mark.parametrize(
    ("cuts", "message"),
    [
        ([], "at least one"),
        ([(3, 0)], "qubit"),
        ([(0, 99)], "position"),
        ([(0, 1)] * 5, "at most"),
    ],
)
def test_bad_wire_cuts(cuts, message):
    with pytest.raises(ValueError, match=message):
        cut_wires(CHAIN, WORDS, cuts)


@pytest.mark.parametrize("shots", [0, -1, 1.5])
def test_bad_shots(shots):
    with pytest.raises(ValueError, match="shots"):
        cut_wires(CHAIN, WORDS, [(1, 3)], shots=shots)
    with pytest.raises(ValueError, match="shots"):
        cut_expectation(GATE_CUT, [("ZZ", 1.0)], [0], shots=shots)


def test_wire_cutting_refuses_a_start_state():
    circuit = Circuit(1, [("amplitudes", (0,), np.array([1.0, 0.0]))])
    with pytest.raises(ValueError, match="amplitudes"):
        cut_wires(circuit, [("Z", 1.0)], [(0, 1)])
