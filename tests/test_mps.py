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
"""Matrix product state simulator."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import unitary_group

from qcml.backends import get_backend
from qcml.circuits import Circuit, Parameter
from qcml.mps import MatrixProductState, simulate

PI = np.pi


def random_circuit(rng, n, length):
    gates = []
    for _ in range(length):
        a, b, c = (int(q) for q in rng.permutation(n)[:3])
        angle = float(rng.uniform(-3, 3))
        choices = [
            ("h", (a,)),
            ("t", (a,)),
            ("ry", (a,), angle),
            ("cx", (a, b)),
            ("rzz", (a, b), angle),
            ("swap", (a, b)),
            ("ccx", (a, b, c)),
            ("gphase", (), angle),
            ("controlled", (a, b, c), 1, "swap"),
            ("unitary", (a, b), unitary_group.rvs(4, random_state=rng)),
            ("unitary", (c, a, b), unitary_group.rvs(8, random_state=rng)),
            ("pauli_rot", (a, b, c), angle, "XYZ"),
        ]
        gates.append(choices[int(rng.integers(len(choices)))])
    return Circuit(n, gates)


def exact_state(circuit, params=None):
    return np.asarray(get_backend("pennylane").state(circuit, params))


@pytest.mark.parametrize("seed", range(10))
def test_without_truncation_the_state_is_exact(seed):
    circuit = random_circuit(np.random.default_rng(seed), 4, 15)
    mps = simulate(circuit)
    np.testing.assert_allclose(mps.state(), exact_state(circuit), atol=1e-9)
    assert mps.truncation_error < 1e-18
    assert max(mps.bond_dimensions) <= 4
    observable = [("XIZY", 0.5), ("ZZII", -1.0), ("IIII", 0.3)]
    assert mps.expectation(observable) == pytest.approx(
        float(get_backend("pennylane").expectation(circuit, observable)), abs=1e-9
    )
    assert mps.amplitude("0110") == pytest.approx(exact_state(circuit)[6], abs=1e-9)


@pytest.mark.parametrize("max_bond", [2, 4, 8])
def test_truncation_error_bounds_what_is_lost(max_bond):
    """Schollwoeck, equation 58."""
    rng = np.random.default_rng(1)
    gates = []
    for layer in range(4):
        gates += [("ry", (q,), float(rng.uniform(0, 1))) for q in range(8)]
        gates += [("rzz", (q, q + 1), 0.6) for q in range(layer % 2, 7, 2)]
    gates += [("cx", (q, q + 1)) for q in range(7)]
    circuit = Circuit(8, gates)
    mps = simulate(circuit, max_bond=max_bond)
    assert max(mps.bond_dimensions) <= max_bond
    state = mps.state()
    assert np.linalg.norm(state) == pytest.approx(1.0)
    lost = 1 - abs(np.vdot(exact_state(circuit), state)) ** 2
    assert lost <= 2 * mps.truncation_error + 1e-12
    if max_bond == 2:
        assert mps.truncation_error > 1e-6
    assert simulate(circuit, max_bond=64).truncation_error < 1e-18


def test_keeping_one_value_of_a_bell_pair():
    bell = Circuit(2, [("h", (0,)), ("cx", (0, 1))])
    mps = simulate(bell, max_bond=1)
    assert mps.truncation_error == pytest.approx(0.5)
    assert mps.bond_dimensions == [1]


@pytest.mark.parametrize("seed", range(3))
def test_samples_follow_the_state(seed):
    circuit = random_circuit(np.random.default_rng(seed), 3, 10)
    probs = np.abs(exact_state(circuit)) ** 2
    mps = simulate(circuit)
    bits = mps.sample(20_000, seed=seed)
    counts = np.bincount(bits @ np.array([4, 2, 1]), minlength=8) / 20_000
    np.testing.assert_allclose(counts, probs, atol=0.015)
    np.testing.assert_array_equal(bits, mps.sample(20_000, seed=seed))
    np.testing.assert_allclose(mps.state(), exact_state(circuit), atol=1e-9)


def test_many_qubits():
    n = 100
    gates = [("h", (0,))] + [("cx", (q, q + 1)) for q in range(n - 1)]
    mps = simulate(Circuit(n, gates))
    assert set(mps.bond_dimensions) == {2}
    assert mps.expectation("Z" * 2 + "I" * (n - 2)) == pytest.approx(1.0)
    assert mps.expectation("X" * n) == pytest.approx(1.0)
    assert abs(mps.amplitude("1" * n)) == pytest.approx(2**-0.5)
    bits = mps.sample(50, seed=0)
    assert np.all(bits == bits[:, :1])


@pytest.mark.parametrize("seed", range(5))
def test_measurement_and_start_states(seed):
    start = np.random.default_rng(seed).normal(size=4) + 0j
    start /= np.linalg.norm(start)
    circuit = Circuit(2, [("amplitudes", (0, 1), start)])
    np.testing.assert_allclose(
        np.abs(np.vdot(simulate(circuit).state(), start)), 1.0, atol=1e-9
    )
    teleport = Circuit(
        3,
        [
            ("ry", (0,), 0.7),
            ("h", (1,)),
            ("cx", (1, 2)),
            ("cx", (0, 1)),
            ("h", (0,)),
            ("measure", (0,), 0),
            ("measure", (1,), 1),
            ("if", (), ("bit", 1), (("x", (2,)),), ()),
            ("if", (), ("bit", 0), (("z", (2,)),), ()),
            ("reset", (0,)),
            ("reset", (1,)),
        ],
    )
    mps = simulate(teleport, seed=seed)
    assert mps.expectation("IIZ") == pytest.approx(np.cos(0.7))
    assert mps.expectation("ZZI") == pytest.approx(1.0)


def test_parameters_and_loops():
    circuit = Circuit(1, [("rx", (0,), Parameter(0))])
    assert simulate(circuit, [PI]).expectation("Z") == pytest.approx(-1.0)
    loop = Circuit(
        1,
        [
            ("x", (0,)),
            ("measure", (0,), 0),
            ("while", (), ("bit", 0), (("h", (0,)), ("measure", (0,), 0))),
        ],
    )
    assert simulate(loop, seed=2).expectation("Z") == pytest.approx(1.0)


def test_bad_arguments():
    with pytest.raises(ValueError, match="max_bond"):
        simulate(Circuit(2), max_bond=0)
    with pytest.raises(ValueError, match="cutoff"):
        MatrixProductState(2, cutoff=-1.0)
    with pytest.raises(ValueError, match="qubits"):
        MatrixProductState(0)
    with pytest.raises(ValueError, match="does not fit"):
        simulate(Circuit(2)).expectation("Z")
    with pytest.raises(ValueError, match="bits"):
        simulate(Circuit(2)).amplitude("012")
    with pytest.raises(ValueError, match="shots"):
        simulate(Circuit(2)).sample(0)
    with pytest.raises(ValueError, match="too many"):
        MatrixProductState(30).state()
    with pytest.raises(ValueError, match="batch"):
        simulate(Circuit(1, [("rx", (0,), Parameter(0))]), np.zeros((2, 1)))
