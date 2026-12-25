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
"""Repetition and surface codes and the union-find decoder."""

from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
import pytest

from qcml.circuits import Circuit
from qcml.error_correction import (
    _union_find,
    decode,
    logical_error_rate,
    repetition_code,
    surface_code,
    syndrome,
    syndrome_circuit,
)
from qcml.stabilizer import bit_counts


def flips(n, qubits):
    out = np.zeros(n, dtype=int)
    out[list(qubits)] = 1
    return out


def fails(code, error, correction, basis):
    """Whether what is left over changes the stored (logical) qubit."""
    left = error ^ correction
    assert not syndrome(code, left, basis).any(), "the syndrome is not cleared"
    logical = code.logical_z if basis == "x" else code.logical_x
    return int(left[list(logical)].sum()) % 2 == 1


def overlap(a, b):
    return len(set(a) & set(b)) % 2


@pytest.mark.parametrize("d", [2, 3, 5])
def test_surface_code_of_fowler_et_al(d):
    code = surface_code(d)
    assert code.n_qubits == d**2 + (d - 1) ** 2
    assert len(code.z_checks) == len(code.x_checks) == d * (d - 1)
    assert {len(c) for c in code.z_checks} <= {3, 4}
    for z in code.z_checks:  # all checks can be measured together
        assert all(overlap(z, x) == 0 for x in code.x_checks)
        assert overlap(z, code.logical_x) == 0
    assert all(overlap(x, code.logical_z) == 0 for x in code.x_checks)
    assert overlap(code.logical_x, code.logical_z) == 1
    assert len(code.logical_x) == len(code.logical_z) == code.distance == d


@pytest.mark.parametrize("basis", ["x", "z"])
@pytest.mark.parametrize("d", [3, 5])
def test_every_small_error_is_corrected(d, basis):
    """Delfosse and Nickerson: all errors of weight up to (d - 1) / 2."""
    code = surface_code(d)
    n = code.n_qubits
    for weight in range((d - 1) // 2 + 1):
        for qubits in combinations(range(n), weight):
            error = flips(n, qubits)
            correction = decode(code, syndrome(code, error, basis), basis)
            assert not fails(code, error, correction, basis), qubits


@pytest.mark.parametrize("seed", range(3))
def test_errors_and_erasures_with_t_plus_2s_below_d(seed):
    """Delfosse and Nickerson, theorem 1."""
    rng = np.random.default_rng(seed)
    code = surface_code(5)
    n = code.n_qubits
    for _ in range(1500):
        s = int(rng.integers(0, 3))
        t = int(rng.integers(0, 5 - 2 * s))
        chosen = rng.choice(n, t + s, replace=False)
        erased, hit = chosen[:t], chosen[t:]
        # an erased qubit gets a random error
        error = flips(n, hit) ^ flips(n, erased[rng.random(t) < 0.5])
        correction = decode(code, syndrome(code, error, "x"), "x", erasure=erased)
        assert not fails(code, error, correction, "x"), (erased, hit)


@pytest.mark.parametrize("d", [3, 5, 7])
def test_repetition_code_fails_exactly_when_the_majority_is_wrong(d):
    code = repetition_code(d)
    p = 0.2
    total = 0.0
    for pattern in range(2**d):
        error = np.array([pattern >> q & 1 for q in range(d)])
        correction = decode(code, syndrome(code, error, "x"), "x")
        if fails(code, error, correction, "x"):
            total += p ** error.sum() * (1 - p) ** (d - error.sum())
    majority = sum(
        comb(d, k) * p**k * (1 - p) ** (d - k) for k in range(d // 2 + 1, d + 1)
    )
    assert total == pytest.approx(majority)
    rate, error_bar = logical_error_rate(code, p, shots=4000, seed=1)
    assert rate == pytest.approx(majority, abs=4 * error_bar + 1e-3)


@pytest.mark.parametrize(("p", "better"), [(0.03, True), (0.2, False)])
def test_surface_code_threshold(p, better):
    """A larger code helps only below the threshold, about 10 percent."""
    small = logical_error_rate(surface_code(3), p, shots=3000, seed=0)[0]
    large = logical_error_rate(surface_code(7), p, shots=3000, seed=0)[0]
    assert (large < small) is better


@pytest.mark.parametrize(("p", "better"), [(0.008, True), (0.06, False)])
def test_threshold_with_wrong_measurements(p, better):
    """Repeated measurement; the threshold is then a few percent."""
    rates = [
        logical_error_rate(surface_code(d), p, shots=1500, seed=0, measurement_error=p)[
            0
        ]
        for d in (3, 5)
    ]
    assert (rates[1] < rates[0]) is better


def toric_failure_rate(size, p, shots, seed=1):
    """The toric code of the decoder's paper: a square that wraps around."""

    def vertex(r, c):
        return (r % size) * size + c % size

    edges = []
    for r in range(size):
        for c in range(size):
            edges.append((vertex(r, c), vertex(r, c + 1), len(edges)))
            edges.append((vertex(r, c), vertex(r + 1, c), len(edges)))
    around = [[] for _ in range(size * size)]
    for i, (a, b, _) in enumerate(edges):
        around[a].append(i)
        around[b].append(i)
    # an error changes a logical qubit if it crosses one of these lines oddly
    cuts = (
        [2 * vertex(r, size - 1) for r in range(size)],
        [2 * vertex(size - 1, c) + 1 for c in range(size)],
    )
    matrix = np.zeros((size * size, len(edges)), dtype=int)
    for i, (a, b, _) in enumerate(edges):
        matrix[a, i] = matrix[b, i] = 1
    rng = np.random.default_rng(seed)
    failures = 0
    for _ in range(shots):
        error = (rng.random(len(edges)) < p).astype(int)
        defects = {int(v) for v in np.flatnonzero(matrix @ error % 2)}
        for i in _union_find(edges, around, size * size, defects, []):
            error[i] ^= 1
        assert not (matrix @ error % 2).any()
        failures += any(error[cut].sum() % 2 for cut in cuts)
    return failures / shots


def test_toric_code_below_the_papers_threshold():
    """Delfosse and Nickerson: 9.9 % with weighted growth, 9.2 % without.

    At 8.5 % a larger code fails less often, clearly so only with weighted
    growth (a version that always picked the same cluster first gave 0.22).
    """
    small = toric_failure_rate(6, 0.085, shots=1500)
    large = toric_failure_rate(10, 0.085, shots=1500)
    assert large < small
    assert large < 0.18


def test_a_single_wrong_measurement_is_not_taken_for_an_error():
    code = surface_code(3)
    history = np.zeros((3, len(code.z_checks)), dtype=int)
    history[1, 2] = 1  # wrong once, right again in the next round
    assert not decode(code, history, "x").any()
    error = flips(code.n_qubits, [4])
    history = np.stack([syndrome(code, error, "x")] * 3)
    assert not fails(code, error, decode(code, history, "x"), "x")


def with_error(circuit, code, rounds, gates):
    """The gates, inserted after the first round of measurements."""
    per_round = len(circuit.gates) // rounds
    return Circuit(
        circuit.n_qubits,
        [*circuit.gates[:per_round], *gates, *circuit.gates[per_round:]],
    )


@pytest.mark.parametrize("pauli", ["x", "z"])
@pytest.mark.parametrize("code", [repetition_code(3), surface_code(3)])
def test_the_circuit_measures_the_checks(code, pauli):
    """Run on the stabilizer simulator, with an error between two rounds."""
    if pauli == "z" and not code.x_checks:
        pytest.skip("the repetition code corrects only x errors")
    circuit = syndrome_circuit(code, rounds=2)
    n_z, n_x = len(code.z_checks), len(code.x_checks)
    assert circuit.n_bits == 2 * (n_z + n_x)
    for qubit in range(code.n_qubits):
        noisy = with_error(circuit, code, 2, [(pauli, (qubit,))])
        bits = simulate_bits(noisy, seed=qubit)
        first, second = bits[: n_z + n_x], bits[n_z + n_x :]
        changed = first ^ second
        error = flips(code.n_qubits, [qubit])
        expected = np.zeros(n_z + n_x, dtype=int)
        if pauli == "x":
            expected[:n_z] = syndrome(code, error, "x")
        else:
            expected[n_z:] = syndrome(code, error, "z")
        np.testing.assert_array_equal(changed, expected)
        assert not first[:n_z].any()  # all data qubits started in 0


def simulate_bits(circuit, seed):
    ((key, _),) = bit_counts(circuit, shots=1, seed=seed).items()
    return np.array([int(c) for c in key])


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: repetition_code(1), "distance"),
        (lambda: surface_code(1), "distance"),
        (lambda: decode(surface_code(3), np.zeros(5), "x"), "syndrome"),
        (lambda: decode(surface_code(3), np.zeros(6), "y"), "errors"),
        (lambda: decode(repetition_code(3), np.zeros(0), "z"), "no checks"),
        (lambda: decode(surface_code(3), np.zeros(6), "x", erasure=[99]), "qubit"),
        (lambda: logical_error_rate(surface_code(3), 1.5), "probability"),
        (lambda: logical_error_rate(surface_code(3), 0.1, shots=0), "shots"),
        (lambda: syndrome_circuit(surface_code(3), rounds=0), "rounds"),
        (lambda: syndrome(surface_code(3), np.zeros(3), "x"), "one value"),
    ],
)
def test_bad_arguments(call, message):
    with pytest.raises(ValueError, match=message):
        call()
