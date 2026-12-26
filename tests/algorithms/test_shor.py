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

"""Quantum arithmetic and Shor's algorithm, against ordinary arithmetic."""

from math import gcd

import numpy as np
import pytest

from qcml.algorithms import (
    cuccaro_adder_circuit,
    draper_adder_circuit,
    factor,
    modular_adder_circuit,
    modular_multiplication_circuit,
    order_finding,
    order_from_measurement,
)
from qcml.backends import get_backend
from qcml.circuits import Circuit


def bits(value, width):
    return [(value >> (width - 1 - q)) & 1 for q in range(width)]


def run(circuit, *registers):
    """The basis state reached from the registers ``(value, width)``."""
    start = [bit for value, width in registers for bit in bits(value, width)]
    start += [0] * (circuit.n_qubits - len(start))
    flips = [("x", (q,)) for q, bit in enumerate(start) if bit]
    full = Circuit(circuit.n_qubits, flips + list(circuit.gates))
    state = get_backend("pennylane").state(full)
    index = int(np.argmax(np.abs(state)))
    # One basis state, with no extra phase.
    assert state[index] == pytest.approx(1, abs=1e-8)
    return index


def split(index, widths):
    out = []
    for width in reversed(widths):
        out.append(index % 2**width)
        index >>= width
    return out[::-1]


@pytest.mark.parametrize("n", [1, 2, 3])
def test_cuccaro_adds_with_carry(n):
    circuit = cuccaro_adder_circuit(n)
    assert circuit.n_qubits == 2 * n + 2
    for a in range(2**n):
        for b in range(2**n):
            out = run(circuit, (a, n), (b, n + 1))
            assert split(out, [n, n + 1, 1]) == [a, a + b, 0]


def test_cuccaro_flips_the_high_bit_of_the_output_register():
    out = run(cuccaro_adder_circuit(2), (3, 2), (4 + 2, 3))  # z = 1, b = 2
    assert split(out, [2, 3, 1]) == [3, 1, 0]  # 2 + 3 = 101, then z = 1 xor 1


@pytest.mark.parametrize("n", [1, 3])
def test_draper_adds_two_registers(n):
    circuit = draper_adder_circuit(n)
    for a in range(2**n):
        for b in range(2**n):
            out = run(circuit, (a, n), (b, n))
            assert split(out, [n, n]) == [a, (a + b) % 2**n]


@pytest.mark.parametrize("value", [0, 3, 5, -2])
def test_draper_adds_a_known_number(value):
    circuit = draper_adder_circuit(3, value)
    assert circuit.n_qubits == 3
    for b in range(8):
        assert run(circuit, (b, 3)) == (b + value) % 8


def test_adders_keep_the_phases_of_a_superposition():
    backend = get_backend("pennylane")
    hadamards = [("h", (q,)) for q in range(4)]
    state = backend.state(Circuit(4, hadamards + list(draper_adder_circuit(2).gates)))
    np.testing.assert_allclose(state, np.full(16, 0.25), atol=1e-10)


@pytest.mark.parametrize(("a", "modulus"), [(3, 5), (4, 7), (6, 7)])
def test_modular_adder(a, modulus):
    circuit = modular_adder_circuit(a, modulus)
    n = modulus.bit_length()
    assert circuit.n_qubits == n + 4  # two controls, b, one helper
    for c in (0, 1, 2, 3):
        for b in range(modulus):
            out = run(circuit, (c, 2), (b, n + 1))
            expected = (b + a) % modulus if c == 3 else b
            assert split(out, [2, n + 1, 1]) == [c, expected, 0]


@pytest.mark.parametrize(("a", "modulus"), [(2, 3), (3, 5), (5, 7)])
def test_controlled_modular_multiplication(a, modulus):
    circuit = modular_multiplication_circuit(a, modulus)
    n = modulus.bit_length()
    assert circuit.n_qubits == 2 * n + 3
    for c in (0, 1):
        for x in range(modulus):
            out = run(circuit, (c, 1), (x, n))
            expected = a * x % modulus if c else x
            assert split(out, [1, n, n + 2]) == [c, expected, 0]


def test_order_from_a_measurement():
    # Shor's example: q = 256, c = 192 gives 3/4, so the order of 7 mod 15 is 4.
    assert order_from_measurement(192, 8, 7, 15) == 4
    # c = q/2 gives 1/2; the order is the multiple 4.
    assert order_from_measurement(128, 8, 7, 15) == 4
    assert order_from_measurement(0, 8, 7, 15) is None


@pytest.mark.slow
def test_order_finding_of_7_mod_15():
    result = order_finding(7, 15, shots=20, seed=1)
    assert result.order == 4
    assert result.circuit.n_qubits == 11
    # Order 4: only the four multiples of 256 / 4 can be seen.
    assert set(result.counts) <= {0, 64, 128, 192}


def test_order_finding_of_a_small_number():
    result = order_finding(2, 3, shots=20)
    assert result.order == 2
    assert set(result.counts) <= {0, 8}


def test_round_by_round_run_matches_the_dynamic_circuit():
    result = order_finding(2, 3, shots=400, seed=5)
    exact = get_backend("pennylane").bit_probabilities(result.circuit)
    for bits_seen, chance in exact.items():
        seen = result.counts.get(int(bits_seen, 2), 0) / 400
        assert seen == pytest.approx(chance, abs=0.08)


@pytest.mark.parametrize("n", [10, 27, 49])
def test_factor_easy_numbers_without_a_circuit(n):
    p, q = factor(n)
    assert p * q == n
    assert 1 < p < n


@pytest.mark.slow
def test_factor_21_with_the_quantum_circuit():
    assert sorted(factor(21)) == [3, 7]


@pytest.mark.slow
def test_factor_15_with_the_quantum_circuit():
    # a = 7 shares nothing with 15, so the circuit has to run.
    assert gcd(7, 15) == 1
    assert sorted(factor(15, a=7)) == [3, 5]


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: cuccaro_adder_circuit(0), "at least 1"),
        (lambda: draper_adder_circuit(0), "at least 1"),
        (lambda: modular_adder_circuit(7, 7), "0 <= a < modulus"),
        (lambda: modular_multiplication_circuit(3, 6), "common factor"),
        (lambda: order_finding(5, 15), "common factor"),
        (lambda: factor(13), "prime"),
        (lambda: factor(1), "at least 4"),
    ],
)
def test_refuses_wrong_input(call, message):
    with pytest.raises(ValueError, match=message):
        call()
