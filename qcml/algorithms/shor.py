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

r"""Shor's algorithm: finding the factors of a number.

Shor (1995, arXiv:quant-ph/9508027) reduces factoring ``N`` to finding the
*order* of ``a`` modulo ``N``: the smallest ``r > 0`` with ``a**r mod N = 1``.
The order is found with phase estimation of multiplication by ``a``. The
circuit is Beauregard's (2002, arXiv:quant-ph/0205095): ``2n + 3`` qubits for
an ``n``-bit ``N``, with one control qubit that is measured and reused ``2n``
times.

A simulator can only factor tiny numbers: this shows how the method works.

Versions read: arXiv:quant-ph/9508027v2 and arXiv:quant-ph/0205095v3 (Figures 1 and 8,
the one controlling qubit trick of section 2.4). Differs: the circuit's Fourier
transforms are exact, and the order is searched among the multiples of the continued
fraction's denominator.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import gcd

import numpy as np

from qcml.algorithms.arithmetic import modular_multiplication_circuit
from qcml.algorithms.common import as_backend
from qcml.backends import Backend
from qcml.circuits import Circuit

__all__ = [
    "OrderResult",
    "factor",
    "order_finding",
    "order_finding_circuit",
    "order_from_measurement",
]


def order_finding_circuit(a: int, modulus: int, n_bits: int | None = None) -> Circuit:
    r"""The order finding circuit with mid-circuit measurement (Figure 8).

    Qubit 0 is reset, used and measured once per bit of the answer; the other
    ``2n + 2`` qubits start as ``x = 1`` and helpers at 0. The classical bits,
    bit 0 first, spell an integer ``c`` with ``c / 2**t`` close to a multiple of
    ``1 / r``.

    Args:
        a: The number whose order is wanted.
        modulus: ``N``.
        n_bits: ``t``, bits of the answer (default ``2n``).
    """
    n = modulus.bit_length()
    t = 2 * n if n_bits is None else int(n_bits)
    if t < 1:
        raise ValueError("n_bits must be at least 1")
    gates: list[tuple] = [("x", (n,))]
    for bit in reversed(range(t)):
        multiply = modular_multiplication_circuit(pow(a, 2**bit, modulus), modulus)
        gates += [("reset", (0,)), ("h", (0,)), *multiply.gates]
        for known in range(bit + 1, t):
            turn = ("p", (0,), -2 * np.pi / 2 ** (known - bit + 1))
            gates.append(("if", (), ("bit", known), [turn], []))
        gates += [("h", (0,)), ("measure", (0,), bit)]
    return Circuit(2 * n + 3, gates)


def order_from_measurement(c: int, n_bits: int, a: int, modulus: int) -> int | None:
    r"""The order of ``a`` from one measured ``c``, or ``None``.

    The continued fraction step of Shor, section 5: take the fraction closest to
    ``c / 2**t`` with a denominator below ``N``. As the paper suggests, small
    multiples of that denominator are tried too.
    """
    below = Fraction(c, 2**n_bits).limit_denominator(modulus - 1).denominator
    if c == 0:
        return None
    for r in range(below, modulus, below):
        if pow(a, r, modulus) == 1:
            # The order divides r: take the smallest divisor that works.
            return next(d for d in range(1, r + 1) if pow(a, d, modulus) == 1)
    return None


@dataclass
class OrderResult:
    """What :func:`order_finding` found.

    Attributes:
        order: The order of ``a``, or ``None`` if no run revealed it.
        counts: How often each integer ``c`` was measured.
        circuit: The circuit that was simulated.
    """

    order: int | None
    counts: dict[int, int]
    circuit: Circuit


def order_finding(
    a: int,
    modulus: int,
    *,
    n_bits: int | None = None,
    shots: int = 10,
    seed: int = 0,
    backend: str | Backend = "qcml",
) -> OrderResult:
    """Run Shor's order finding on a simulator.

    Each run goes through :func:`order_finding_circuit` one round at a time:
    simulate the round, measure the control qubit and keep the state of the
    rest. Rounds already simulated are reused between runs.

    Args:
        a: The number whose order is wanted, with no common factor with ``N``.
        modulus: ``N``.
        n_bits: Bits of the answer (default twice the bits of ``N``).
        shots: Runs.
        seed: Seed of the measurements.
        backend: Name or :class:`~qcml.backends.Backend`.

    Raises:
        ValueError: If ``a`` and ``N`` share a factor.

    Examples:
        >>> from qcml.algorithms import order_finding
        >>> order_finding(2, 3, shots=5).order
        2
    """
    if modulus < 2 or gcd(a, modulus) != 1:
        raise ValueError(f"{a} and {modulus} must have no common factor")
    if shots < 1:
        raise ValueError("shots must be at least 1")
    backend = as_backend(backend)
    n = modulus.bit_length()
    t = 2 * n if n_bits is None else int(n_bits)
    circuit = order_finding_circuit(a, modulus, t)
    total = circuit.n_qubits
    half = 2 ** (total - 1)
    start = np.zeros(half, dtype=complex)
    start[2 ** (n + 2)] = 1  # x = 1 above the n + 2 helpers
    multipliers = [
        modular_multiplication_circuit(pow(a, 2**bit, modulus), modulus)
        for bit in range(t)
    ]

    seen: dict[tuple, tuple] = {}  # bits so far -> (chance of 1, the two states)

    def round_of(history: tuple, state: np.ndarray) -> tuple:
        if history not in seen:
            bit = t - 1 - len(history)
            # history[-1] is the bit just above this one.
            turn = (
                -2
                * np.pi
                * sum(m / 2 ** (k + 2) for k, m in enumerate(reversed(history)))
            )
            full = np.concatenate([state, np.zeros(half)])
            gates = [
                ("amplitudes", tuple(range(total)), full),
                ("h", (0,)),
                *multipliers[bit].gates,
                ("p", (0,), turn),
                ("h", (0,)),
            ]
            out = np.asarray(backend.state(Circuit(total, gates)))
            parts = out[:half], out[half:]
            one = float(np.sum(np.abs(parts[1]) ** 2))
            seen[history] = (
                min(max(one, 0.0), 1.0),
                tuple(p / max(np.linalg.norm(p), 1e-300) for p in parts),
            )
        return seen[history]

    rng = np.random.default_rng(seed)
    counts: dict[int, int] = {}
    order = None
    for _ in range(shots):
        history: tuple = ()
        state = start
        c = 0
        for bit in reversed(range(t)):
            one, states = round_of(history, state)
            m = int(rng.random() < one)
            state = states[m]
            history += (m,)
            c |= m << (t - 1 - bit)
        counts[c] = counts.get(c, 0) + 1
        found = order_from_measurement(c, t, a, modulus)
        order = order or found
    return OrderResult(order, counts, circuit)


def _perfect_power(n: int) -> int | None:
    for k in range(2, n.bit_length()):
        root = round(n ** (1 / k))
        for p in (root - 1, root, root + 1):
            if p > 1 and p**k == n:
                return p
    return None


def factor(
    n: int,
    *,
    a: int | None = None,
    attempts: int = 10,
    shots: int = 10,
    seed: int = 0,
    backend: str | Backend = "qcml",
) -> tuple[int, int]:
    """Two factors of ``n``, with Shor's algorithm.

    Even numbers, powers, and a lucky ``a`` sharing a factor with ``n`` are
    solved without the quantum circuit.

    Args:
        n: A number that is not prime.
        a: The number to use first (default random).
        attempts: How many values of ``a`` to try.
        shots: Runs of the circuit for each.
        seed: Seed of the choices and measurements.
        backend: Name or :class:`~qcml.backends.Backend`.

    Returns:
        ``(p, q)`` with ``p * q == n`` and ``1 < p <= q``.

    Raises:
        ValueError: If ``n`` is below 4 or prime.
        RuntimeError: If no attempt worked.
    """
    if n < 4:
        raise ValueError("n must be at least 4")
    if all(n % d for d in range(2, int(n**0.5) + 1)):
        raise ValueError(f"{n} is prime")

    def pair(p):
        return tuple(sorted((p, n // p)))

    if n % 2 == 0:
        return pair(2)
    if root := _perfect_power(n):
        return pair(root)
    rng = np.random.default_rng(seed)
    for attempt in range(attempts):
        x = a if a is not None and attempt == 0 else int(rng.integers(2, n - 1))
        if (shared := gcd(x, n)) > 1:
            return pair(shared)
        r = order_finding(x, n, shots=shots, seed=seed + attempt, backend=backend).order
        if r is None or r % 2 or pow(x, r // 2, n) == n - 1:
            continue
        p = gcd(pow(x, r // 2, n) - 1, n)
        if 1 < p < n:
            return pair(p)
    raise RuntimeError(f"no factor of {n} after {attempts} attempts")
