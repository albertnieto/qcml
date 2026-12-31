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

r"""Adding and multiplying numbers with quantum circuits.

A number is held in a register of qubits, the first qubit being the most
significant bit.

* Cuccaro, Draper, Kutin and Moulton (2004, arXiv:quant-ph/0410184): addition
  with carries (the simple ripple-carry circuit, Figure 4).
* Draper (2000, arXiv:quant-ph/0008033): addition by turning phases between a
  quantum Fourier transform and its inverse.
* Beauregard (2002, arXiv:quant-ph/0205095): addition and multiplication
  modulo ``N``, with ``2n + 3`` qubits.

Versions read: arXiv:quant-ph/0410184v1, the simple adder of Figure 4 with the MAJ of
Figure 1 and the two-CNOT UMA of Figure 2a, followed exactly; arXiv:quant-ph/0008033v1,
where adding a number known in advance is only mentioned; arXiv:quant-ph/0205095v3,
the circuits of Figures 5 (modular adder), 6 (controlled multiplier) and 10 (controlled
swap). Differs: the Fourier transforms are exact and have no final swaps.
"""

from __future__ import annotations

from math import gcd

import numpy as np

from qcml.algorithms._controlled import controlled
from qcml.algorithms.phase_estimation import qft
from qcml.circuits import Circuit

__all__ = [
    "cuccaro_adder_circuit",
    "draper_adder_circuit",
    "modular_adder_circuit",
    "modular_multiplication_circuit",
]


def _check_width(n_bits: int) -> None:
    if int(n_bits) != n_bits or n_bits < 1:
        raise ValueError(f"the number of bits must be at least 1, got {n_bits!r}")


def cuccaro_adder_circuit(n_bits: int) -> Circuit:
    r"""``b <- a + b`` with carry bits (Cuccaro et al., Figure 4).

    Qubits: ``a`` (``n`` qubits), then ``b`` with one more bit in front for the
    last carry (``n + 1`` qubits), then one helper that starts and ends at 0.
    With the front bit at 0 it ends as the carry, so those ``n + 1`` qubits hold
    ``a + b``; in general the carry is added to it modulo 2.

    Args:
        n_bits: ``n``, the size of each number.
    """
    _check_width(n_bits)
    n = int(n_bits)
    a = [n - 1 - i for i in range(n)]  # a[i] has weight 2**i
    b = [2 * n - i for i in range(n)]
    high, helper = n, 2 * n + 1
    carry = [helper, *a[:-1]]  # where the incoming carry of bit i sits

    def majority(c, y, x):  # Figure 1
        return [("cx", (x, y)), ("cx", (x, c)), ("ccx", (c, y, x))]

    def unmajority(c, y, x):  # Figure 2a
        return [("ccx", (c, y, x)), ("cx", (x, c)), ("cx", (c, y))]

    gates = [g for i in range(n) for g in majority(carry[i], b[i], a[i])]
    gates.append(("cx", (a[-1], high)))
    for i in reversed(range(n)):
        gates += unmajority(carry[i], b[i], a[i])
    return Circuit(2 * n + 2, gates)


def _fourier(qubits) -> list[tuple]:
    """Draper's transform of a register: the QFT without its final swaps."""
    qubits = list(qubits)
    return [
        (name, tuple(qubits[q] for q in wires), *values)
        for name, wires, *values in qft(len(qubits)).gates
        if name != "swap"
    ]


def _inverse(gates: list[tuple], n_qubits: int) -> list[tuple]:
    return list(Circuit(n_qubits, gates).inverse().gates)


def _add_known(value: int, qubits) -> list[tuple]:
    """``phi ADD(value)`` (Figure 3): one phase gate on each qubit of ``phi(b)``."""
    qubits = list(qubits)
    m = len(qubits)
    return [
        ("p", (q,), 2 * np.pi * (value * 2**j % 2**m) / 2**m)
        for j, q in enumerate(qubits)
    ]


def draper_adder_circuit(n_bits: int, value: int | None = None) -> Circuit:
    r"""``b <- a + b`` modulo ``2**n``, without carry qubits (Draper).

    Args:
        n_bits: ``n``.
        value: A number known in advance to add as ``a``. Without it the
            circuit has two registers, ``a`` then ``b``; with it only ``b``.
    """
    _check_width(n_bits)
    n = int(n_bits)
    if value is not None:
        add = _add_known(value, range(n))
        gates = _fourier(range(n))
        return Circuit(n, gates + add + _inverse(gates, n))
    b = range(n, 2 * n)
    gates = _fourier(b)
    add = []
    # Qubit n + j of phi(b) holds the phase of b / 2**(n - j).
    for j in range(n):
        for i in range(n - j):  # a_i, of weight 2**i
            add.append(("cp", (n - 1 - i, n + j), 2 * np.pi * 2**i / 2 ** (n - j)))
    return Circuit(2 * n, gates + add + _inverse(gates, 2 * n))


def _modular_add(
    a: int, modulus: int, controls, b, helper: int, n_qubits: int
) -> list[tuple]:
    """Figure 5 of Beauregard, on ``phi(b)``; only the adds of ``a`` controlled."""
    fourier = _fourier(b)
    back = _inverse(fourier, n_qubits)
    top = b[0]  # the sign bit: 1 after a subtraction that went below zero
    add_a = controlled(_add_known(a, b), controls)
    add_n = _add_known(modulus, b)
    return [
        *add_a,
        *_inverse(add_n, n_qubits),
        *back,
        ("cx", (top, helper)),
        *fourier,
        *controlled(add_n, (helper,)),
        # Set the helper back to 0, using (a + b) mod N >= a iff a + b < N.
        *_inverse(add_a, n_qubits),
        *back,
        ("x", (top,)),
        ("cx", (top, helper)),
        ("x", (top,)),
        *fourier,
        *add_a,
    ]


def modular_adder_circuit(a: int, modulus: int) -> Circuit:
    r"""``b <- (a + b) mod N`` if both control qubits are 1.

    Beauregard's doubly controlled adder, with the Fourier transforms around it.
    Qubits: two controls, then ``b`` (``n + 1`` qubits, ``n`` the bits of
    ``N``; ``b < N``), then one helper that starts and ends at 0.

    Args:
        a: The number added, ``0 <= a < N``.
        modulus: ``N``.
    """
    if not 0 <= a < modulus:
        raise ValueError(f"need 0 <= a < modulus, got {a} and {modulus}")
    n = modulus.bit_length()
    b = list(range(2, n + 3))
    total = n + 4
    gates = _fourier(b)
    body = _modular_add(a, modulus, (0, 1), b, n + 3, total)
    return Circuit(total, gates + body + _inverse(gates, total))


def modular_multiplication_circuit(a: int, modulus: int) -> Circuit:
    r"""``x <- a x mod N`` if the control qubit is 1 (Beauregard, Figure 7).

    Qubits: the control, then ``x`` (``n`` qubits, ``x < N``), then ``n + 2``
    helpers that start and end at 0: ``2n + 3`` in all.

    Args:
        a: The factor. It must have no common factor with ``N``.
        modulus: ``N``.
    """
    if modulus < 2 or gcd(a, modulus) != 1:
        raise ValueError(f"{a} and {modulus} must have no common factor")
    n = modulus.bit_length()
    total = 2 * n + 3
    x = list(range(1, n + 1))
    b = list(range(n + 1, 2 * n + 2))
    fourier = _fourier(b)
    back = _inverse(fourier, total)

    def multiply_add(factor):  # CMULT, Figure 6: b <- b + factor x mod N
        gates = list(fourier)
        for i in range(n):
            gates += _modular_add(
                factor * 2**i % modulus,
                modulus,
                (0, x[n - 1 - i]),
                b,
                total - 1,
                total,
            )
        return gates + back

    swap = []
    for first, second in zip(x, b[1:], strict=True):  # Figure 10
        swap += [
            ("cx", (second, first)),
            ("ccx", (0, first, second)),
            ("cx", (second, first)),
        ]
    uncompute = _inverse(multiply_add(pow(a, -1, modulus)), total)
    return Circuit(total, multiply_add(a % modulus) + swap + uncompute)
