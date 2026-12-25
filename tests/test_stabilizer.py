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
"""Stabilizer (Clifford) circuits."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from qcml.backends import get_backend
from qcml.circuits import Circuit, Parameter
from qcml.stabilizer import StabilizerState, bit_counts, expectation, sample, simulate

PI = np.pi


def random_clifford(rng, n, length):
    gates = []
    for _ in range(length):
        a, b = (int(q) for q in rng.choice(n, 2, replace=False))
        k = float(rng.integers(-4, 5)) * PI / 2
        choices = [
            ("h", (a,)),
            ("s", (a,)),
            ("x", (a,)),
            ("y", (a,)),
            ("z", (a,)),
            ("cx", (a, b)),
            ("cz", (a, b)),
            ("swap", (a, b)),
            ("rx", (a,), k),
            ("ry", (a,), k),
            ("rz", (a,), k),
            ("p", (a,), k),
            ("u", (a,), k, k + PI / 2, PI),
            ("u", (a,), 0.0, 0.3, PI / 2 - 0.3),
            ("rxx", (a, b), k),
            ("ryy", (a, b), k),
            ("rzz", (a, b), k),
            ("pauli_rot", (a, b), k, "YX"),
            ("cp", (a, b), 2 * k),
            ("crz", (a, b), 2 * k),
            ("controlled", (a, b), 1, "x"),
            ("controlled", (a, b), 1, "y"),
            ("controlled", (a, b), 1, "z"),
            ("gphase", (), 0.37),
        ]
        gates.append(choices[int(rng.integers(len(choices)))])
    return Circuit(n, gates)


@pytest.mark.parametrize("seed", range(25))
def test_every_pauli_expectation_matches_the_state_vector(seed):
    circuit = random_clifford(np.random.default_rng(seed), 3, 25)
    state = simulate(circuit)
    backend = get_backend("pennylane")
    for word in map("".join, product("IXYZ", repeat=3)):
        exact = float(backend.expectation(circuit, [(word, 1.0)]))
        assert state.expectation(word) == pytest.approx(exact, abs=1e-9), word


@pytest.mark.parametrize("seed", range(10))
def test_samples_follow_the_state_vector(seed):
    circuit = random_clifford(np.random.default_rng(seed), 3, 20)
    probs = np.asarray(get_backend("pennylane").probabilities(circuit))
    shots = 4000
    bits = sample(circuit, shots=shots, seed=seed)
    assert bits.shape == (shots, 3)
    counts = np.bincount(bits @ np.array([4, 2, 1]), minlength=8) / shots
    np.testing.assert_array_equal(counts[probs < 1e-9], 0)
    np.testing.assert_allclose(counts, probs, atol=0.035)
    np.testing.assert_array_equal(bits, sample(circuit, shots=shots, seed=seed))


@pytest.mark.parametrize("seed", range(5))
def test_the_invariants_of_proposition_3(seed):
    """Aaronson and Gottesman: which of the 2n rows commute."""
    n = 4
    state = simulate(random_clifford(np.random.default_rng(seed), n, 40), seed=seed)
    x, z = state.x[: 2 * n].astype(int), state.z[: 2 * n].astype(int)
    anticommute = (x @ z.T + z @ x.T) % 2
    expected = np.zeros((2 * n, 2 * n), dtype=int)
    expected[:n, n:] = np.eye(n)
    expected[n:, :n] = np.eye(n)
    np.testing.assert_array_equal(anticommute, expected)


def test_stabilizers_of_known_states():
    bell = Circuit(2, [("h", (0,)), ("cx", (0, 1))])
    assert simulate(bell).stabilizers() == ["+XX", "+ZZ"]
    assert StabilizerState(2).stabilizers() == ["+ZI", "+IZ"]
    assert simulate(Circuit(1, [("x", (0,))])).stabilizers() == ["-Z"]
    observable = [("XX", 0.5), ("YY", 0.5), ("ZI", 2.0), ("II", 1.0)]
    assert expectation(bell, observable) == pytest.approx(1.0)


def teleport(angle):
    return Circuit(
        3,
        [
            ("ry", (0,), angle),
            ("h", (1,)),
            ("cx", (1, 2)),
            ("cx", (0, 1)),
            ("h", (0,)),
            ("measure", (0,), 0),
            ("measure", (1,), 1),
            ("if", (), ("bit", 1), (("x", (2,)),), ()),
            ("if", (), ("bit", 0), (("z", (2,)),), ()),
            ("measure", (2,), 2),
        ],
    )


@pytest.mark.parametrize("angle", [0.0, PI / 2, PI])
def test_measurement_with_reactions(angle):
    circuit = teleport(angle)
    exact = get_backend("pennylane").bit_probabilities(circuit)
    shots = 4000
    counts = bit_counts(circuit, shots=shots, seed=3)
    assert set(counts) <= {key for key, p in exact.items() if p > 1e-9}
    for key, probability in exact.items():
        assert counts.get(key, 0) / shots == pytest.approx(probability, abs=0.035)


def test_reset_set_and_while():
    circuit = Circuit(
        1,
        [
            ("h", (0,)),
            ("measure", (0,), 0),
            ("while", (), ("bit", 0), (("h", (0,)), ("measure", (0,), 0))),
            ("x", (0,)),
            ("reset", (0,)),
            ("set", (), 1, ("const", 1)),
        ],
    )
    assert bit_counts(circuit, shots=50, seed=0) == {"01": 50}
    assert not sample(circuit, shots=50).any()


def test_parameters():
    circuit = Circuit(1, [("rx", (0,), Parameter(0))])
    assert expectation(circuit, [("Z", 1.0)], [PI]) == -1.0


def test_many_qubits():
    n = 400
    gates = [("h", (0,))] + [("cx", (q, q + 1)) for q in range(n - 1)]
    bits = sample(Circuit(n, gates), shots=100, seed=1)
    assert bits.shape == (100, n)
    assert np.all(bits == bits[:, :1])  # all qubits agree in a GHZ state
    assert 0 < bits[:, 0].sum() < 100
    assert expectation(Circuit(n, gates), [("X" * n, 1.0), ("Z" * n, 1.0)]) == 2.0


@pytest.mark.parametrize(
    "gate",
    [
        ("t", (0,)),
        ("rx", (0,), 0.3),
        ("ccx", (0, 1, 2)),
        ("cp", (0, 1), PI / 2),
        ("unitary", (0,), np.eye(2)),
        ("amplitudes", (0, 1, 2), np.eye(8)[0]),
    ],
)
def test_other_gates_are_refused(gate):
    with pytest.raises(ValueError, match="Clifford"):
        simulate(Circuit(3, [gate]))


def test_bad_arguments():
    with pytest.raises(ValueError, match="shots"):
        sample(Circuit(1), shots=0)
    with pytest.raises(ValueError, match="does not fit"):
        expectation(Circuit(1), [("ZZ", 1.0)])
    with pytest.raises(ValueError, match="measurement"):
        expectation(Circuit(1, [("measure", (0,), 0)]), [("Z", 1.0)])
    with pytest.raises(ValueError, match="batch"):
        simulate(Circuit(1, [("rx", (0,), Parameter(0))]), np.zeros((2, 1)))
    endless = Circuit(1, [("while", (), ("const", 1), (("x", (0,)),))])
    with pytest.raises(ValueError, match="does not end"):
        simulate(endless)
