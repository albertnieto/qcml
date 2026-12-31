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
"""Simulation of Clifford circuits with the stabilizer tableau.

A *Clifford* circuit uses only gates built from ``cx``, ``h`` and ``s`` (also
``x``, ``y``, ``z``, ``cz``, ``swap`` and rotations by multiples of a quarter
turn). Such circuits can be simulated for thousands of qubits, far beyond a
state vector.

S. Aaronson and D. Gottesman, "Improved simulation of stabilizer circuits"
(2004, arXiv:quant-ph/0406196), section III. The tableau keeps ``n``
destabilizers (rows ``0`` to ``n-1``) and ``n`` stabilizers (rows ``n`` to
``2n-1``): Pauli words with a sign, stored as two bits ``x``, ``z`` per qubit and
a sign bit ``r``. Row ``2n`` is working space.

Version read: arXiv:quant-ph/0406196v5.
"""

from __future__ import annotations

import itertools

import numpy as np

from qcml import _native
from qcml.backends.base import _check_words
from qcml.backends.density import MAX_LOOP
from qcml.circuits import Circuit
from qcml.circuits.classical import evaluate
from qcml.circuits.decompose import rewrite
from qcml.circuits.simplify import simplify

__all__ = [
    "MAX_QUBITS",
    "StabilizerState",
    "bit_counts",
    "expectation",
    "sample",
    "simulate",
]

MAX_QUBITS = 5000


_KINDS = {"h": 0, "s": 1, "cx": 2}


class StabilizerState:
    """The state of ``n`` qubits as a tableau, starting with all qubits 0.

    Args:
        n_qubits: Number of qubits.

    Raises:
        ValueError: With fewer than 1 or more than 5000 qubits.
    """

    def __init__(self, n_qubits: int) -> None:
        if not 1 <= n_qubits <= MAX_QUBITS:
            raise ValueError(f"between 1 and {MAX_QUBITS} qubits, got {n_qubits}")
        n = self.n_qubits = int(n_qubits)
        self.x = np.zeros((2 * n + 1, n), dtype=bool)
        self.z = np.zeros((2 * n + 1, n), dtype=bool)
        # One column: the sign. More columns are used to sample many shots at
        # once (see _final_bits): the sign then depends on random bits.
        self.r = np.zeros((2 * n + 1, 1), dtype=bool)
        self.x[np.arange(n), np.arange(n)] = True
        self.z[np.arange(n, 2 * n), np.arange(n)] = True

    def _copy(self, columns: int = 1) -> StabilizerState:
        other = StabilizerState.__new__(StabilizerState)
        other.n_qubits = self.n_qubits
        other.x, other.z = self.x.copy(), self.z.copy()
        other.r = np.zeros((len(self.r), columns), dtype=bool)
        other.r[:, 0] = self.r[:, 0]
        return other

    def _gates(self, table: np.ndarray) -> None:
        """Rows ``(kind, a, b)`` with the kinds of ``_KINDS``."""
        _native.gates(self.x, self.z, self.r, table)

    def h(self, a: int) -> None:
        """Hadamard gate on qubit ``a``."""
        self._gates(np.array([(_KINDS["h"], a, a)], dtype=np.int64))

    def s(self, a: int) -> None:
        """Phase gate ``diag(1, i)`` on qubit ``a``."""
        self._gates(np.array([(_KINDS["s"], a, a)], dtype=np.int64))

    def cx(self, a: int, b: int) -> None:
        """CNOT with control ``a`` and target ``b``."""
        self._gates(np.array([(_KINDS["cx"], a, b)], dtype=np.int64))

    def _measure(self, a: int, new_sign) -> np.ndarray:
        """Measure qubit ``a``; ``new_sign()`` gives the sign of a random result."""
        row = _native.measure(self.x, self.z, self.r, a)
        if row is None:  # the result is certain
            return self.r[2 * self.n_qubits].copy()
        self.r[row] = new_sign()
        return self.r[row].copy()

    def measure(self, a: int, rng: np.random.Generator) -> int:
        """Measure qubit ``a`` and update the state; returns 0 or 1."""

        def coin():
            sign = np.zeros(self.r.shape[1], dtype=bool)
            sign[0] = rng.integers(2)
            return sign

        return int(self._measure(a, coin)[0])

    def expectation(self, word: str) -> float:
        """Expectation value of one Pauli word: -1, 0 or 1.

        Raises:
            ValueError: If the word does not fit.
        """
        _check_words([(word, 1.0)], self.n_qubits)
        n = self.n_qubits
        px = np.array([letter in "XY" for letter in word])
        pz = np.array([letter in "ZY" for letter in word])
        anticommutes = ((self.x[: 2 * n] & pz) ^ (self.z[: 2 * n] & px)).sum(axis=1)
        if np.any(anticommutes[n:] % 2):
            return 0.0
        # The word is +- a product of stabilizers: find its sign.
        chosen = np.flatnonzero(anticommutes[:n] % 2)
        _native.product(self.x, self.z, self.r, chosen)
        return -1.0 if self.r[2 * n, 0] else 1.0

    def stabilizers(self) -> list[str]:
        """The ``n`` signed Pauli words that leave the state unchanged."""
        n = self.n_qubits
        return [
            ("-" if self.r[i, 0] else "+")
            + "".join("IZXY"[2 * x + z] for x, z in zip(self.x[i], self.z[i]))
            for i in range(n, 2 * n)
        ]


def _joined(program: list) -> list:
    """The program with neighbouring gates as one table."""
    out: list = []
    for kind, found in itertools.groupby(program, key=lambda step: step[0] in _KINDS):
        if kind:
            rows = [(_KINDS[name], a, *(b or (a,))) for name, a, *b in found]
            out.append(("gates", np.array(rows, dtype=np.int64)))
        else:
            out += found
    return out


def _quarter_turns(angle) -> int:
    turns = float(angle) / (np.pi / 2)
    if abs(turns - round(turns)) > 1e-9:
        raise ValueError(f"not a Clifford gate: rotation by {float(angle)}")
    return round(turns) % 4


def _primitives(name: str, qubits, values) -> list:
    """One gate as ``("h", a)``, ``("s", a)`` and ``("cx", a, b)``."""
    if name == "h":
        return [("h", qubits[0])]
    if name == "s":
        return [("s", qubits[0])]
    if name == "cx":
        return [("cx", *qubits)]
    if name == "controlled" and values[0] == 1 and values[1] in ("x", "y", "z"):
        # Written out directly: the general rewriting uses eighth turns for some.
        a, b = qubits
        h, s = ("h", b), ("s", b)
        return {
            "x": [("cx", a, b)],
            "y": [s, s, s, ("cx", a, b), s],  # S X S^-1 = Y
            "z": [h, ("cx", a, b), h],
        }[values[1]]
    refusal = f"not a Clifford gate: {name!r}"
    if name in ("t", "unitary", "amplitudes"):
        raise ValueError(refusal)
    used = sorted(set(qubits))
    local = [(name, tuple(used.index(q) for q in qubits), *values)]
    if name not in ("rz", "ry"):
        local = rewrite(*local[0][:2], tuple(local[0][2:]))
    out: list = []
    # simplify adds up neighbouring rotations, so that only their sum counts.
    for gate, wires, *angles in simplify(Circuit(max(len(used), 1), local)).gates:
        wires = [used[w] for w in wires]
        if gate == "cx":
            out.append(("cx", *wires))
        elif gate == "gphase":
            continue  # a global phase cannot be measured
        else:
            try:
                turns = _quarter_turns(angles[0])
            except ValueError as error:
                raise ValueError(f"{refusal} ({error})") from None
            a = wires[0]
            if gate == "rz":
                out += [("s", a)] * turns
            else:  # ry(pi/2) is z followed by h
                out += [("s", a), ("s", a), ("h", a)] * turns
    return out


def _compile(gates) -> list:
    out: list = []
    for name, qubits, *values in gates:
        if name in ("if", "while"):
            blocks = [_compile(block) for block in values[1:]]
            out.append((name, values[0], *blocks))
        elif name == "measure":
            out.append(("measure", qubits[0], values[0]))
        elif name == "reset":
            out.append(("reset", qubits[0]))
        elif name == "set":
            out.append(("set", *values))
        elif name not in ("delay", "barrier"):
            out += _primitives(name, qubits, values)
    return _joined(out)


def _program(circuit: Circuit, params) -> list:
    params = np.asarray(circuit.check_params(params), dtype=float)
    if params.ndim != 1:
        raise ValueError("the stabilizer simulator takes no batch of parameters")
    return _compile(circuit.resolved(params))


def _run(program: list, state: StabilizerState, bits: list, rng) -> None:
    for operation, *rest in program:
        if operation == "gates":
            state._gates(*rest)
        elif operation == "measure":
            a, index = rest
            bits[index] = state.measure(a, rng)
        elif operation == "reset":
            a = rest[0]
            if state.measure(a, rng):
                for gate in (state.h, state.s, state.s, state.h):  # X = H Z H
                    gate(a)
        elif operation == "set":
            index, expression = rest
            bits[index] = int(evaluate(expression, bits)) & 1
        elif operation == "if":
            condition, then, other = rest
            _run(then if evaluate(condition, bits) else other, state, bits, rng)
        else:
            condition, body = rest
            for _ in range(MAX_LOOP):
                if not evaluate(condition, bits):
                    break
                _run(body, state, bits, rng)
            else:
                raise ValueError(
                    f"a while loop does not end: still running after {MAX_LOOP} rounds"
                )


def simulate(circuit: Circuit, params=None, seed: int = 0) -> StabilizerState:
    """The state after one run of a Clifford circuit.

    Args:
        circuit: The circuit, which may measure and react to results.
        params: Values of the parameters, one set.
        seed: Seed of the random measurement results.

    Raises:
        ValueError: For a gate that is not Clifford.

    Examples:
        >>> from qcml.circuits import Circuit
        >>> from qcml.stabilizer import simulate
        >>> bell = Circuit(2, [("h", (0,)), ("cx", (0, 1))])
        >>> simulate(bell).stabilizers()
        ['+XX', '+ZZ']
    """
    state = StabilizerState(circuit.n_qubits)
    bits = [0] * circuit.n_bits
    _run(_program(circuit, params), state, bits, np.random.default_rng(seed))
    return state


def expectation(circuit: Circuit, observable, params=None) -> float:
    """Exact expectation value of a sum of Pauli words.

    Args:
        circuit: A Clifford circuit without measurement.
        observable: Pauli words and their coefficients.
        params: Values of the parameters, one set.

    Raises:
        ValueError: For a circuit with measurement or a gate that is not
            Clifford.
    """
    if circuit.is_dynamic:
        raise ValueError("expectation needs a circuit without measurement")
    observable = list(observable)
    _check_words(observable, circuit.n_qubits)
    state = simulate(circuit, params)
    return float(sum(c * state.expectation(word) for word, c in observable))


def _final_bits(state: StabilizerState, shots: int, rng) -> np.ndarray:
    """Measure all qubits ``shots`` times, simulating the measurement once.

    Which rows change does not depend on the results, and every sign is a sum
    (modulo 2) of the random results. So the signs are kept as those sums.
    """
    n = state.n_qubits
    state = state._copy(columns=n + 1)
    drawn = 0

    def new_variable():
        nonlocal drawn
        drawn += 1
        sign = np.zeros(n + 1, dtype=bool)
        sign[drawn] = True
        return sign

    outcomes = np.stack([state._measure(a, new_variable) for a in range(n)])
    used = outcomes[:, 1 : drawn + 1].astype(float)
    coins = rng.integers(2, size=(shots, drawn)).astype(float)
    parity = (coins @ used.T).astype(np.int64) & 1
    return parity ^ outcomes[:, 0].astype(np.int64)


def _check_shots(shots) -> None:
    if int(shots) != shots or shots < 1:
        raise ValueError(f"shots must be a positive integer, got {shots!r}")


def sample(
    circuit: Circuit, params=None, shots: int = 1024, seed: int = 0
) -> np.ndarray:
    """Simulated measurements of every qubit at the end of the circuit.

    Args:
        circuit: A Clifford circuit.
        params: Values of the parameters, one set.
        shots: Number of runs.
        seed: Seed of the runs.

    Returns:
        Bits of shape ``(shots, n_qubits)``; column ``q`` is qubit ``q``.

    Raises:
        ValueError: For a gate that is not Clifford or bad ``shots``.

    Examples:
        >>> from qcml.circuits import Circuit
        >>> from qcml.stabilizer import sample
        >>> ghz = [("h", (0,))] + [("cx", (q, q + 1)) for q in range(99)]
        >>> bits = sample(Circuit(100, ghz), shots=10)
        >>> bool((bits == bits[:, :1]).all())
        True
    """
    _check_shots(shots)
    program = _program(circuit, params)
    rng = np.random.default_rng(seed)
    n = circuit.n_qubits
    if not circuit.is_dynamic:
        state = StabilizerState(n)
        _run(program, state, [], rng)
        return _final_bits(state, int(shots), rng)
    out = np.zeros((int(shots), n), dtype=np.int64)
    for shot in range(int(shots)):
        state = StabilizerState(n)
        _run(program, state, [0] * circuit.n_bits, rng)
        out[shot] = _final_bits(state, 1, rng)[0]
    return out


def bit_counts(
    circuit: Circuit, params=None, shots: int = 1024, seed: int = 0
) -> dict[str, int]:
    """How often each set of values of the classical bits appears.

    Args:
        circuit: A Clifford circuit with measurements.
        params: Values of the parameters, one set.
        shots: Number of runs; each one is simulated on its own.
        seed: Seed of the runs.

    Returns:
        ``{"10": 512, ...}``; the leftmost character is classical bit 0.

    Raises:
        ValueError: For a gate that is not Clifford or bad ``shots``.
    """
    _check_shots(shots)
    program = _program(circuit, params)
    rng = np.random.default_rng(seed)
    counts: dict = {}
    for _ in range(int(shots)):
        bits = [0] * circuit.n_bits
        _run(program, StabilizerState(circuit.n_qubits), bits, rng)
        key = "".join(map(str, bits))
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))
