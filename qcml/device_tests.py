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
"""Tests of how good a quantum device is.

Each takes ``run(circuit) -> probabilities``, so it works with a simulator or
with the measured frequencies of a real device.

* Randomized benchmarking: E. Magesan, J. Gambetta and J. Emerson, "Scalable and
  robust randomized benchmarking of quantum processes" (2011,
  arXiv:1009.3639).
* Linear cross-entropy benchmarking: F. Arute et al., "Quantum supremacy using a
  programmable superconducting processor" (2019, arXiv:1910.11333).
* Quantum volume: A. Cross, L. Bishop, S. Sheldon, P. Nation and J. Gambetta,
  "Validating quantum computers using randomized model circuits" (2019,
  arXiv:1811.12926).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cache
from typing import NamedTuple

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import unitary_group

from qcml.backends import get_backend
from qcml.circuits import Circuit
from qcml.circuits.matrices import gate_matrix

__all__ = [
    "QuantumVolumeResult",
    "RBResult",
    "XEBResult",
    "clifford_group",
    "cross_entropy_benchmarking",
    "linear_xeb",
    "quantum_volume",
    "quantum_volume_circuit",
    "random_circuit",
    "randomized_benchmarking",
    "rb_circuit",
]


def _positive(name: str, value, minimum: int = 1) -> int:
    if int(value) != value or value < minimum:
        raise ValueError(
            f"{name} must be an integer of at least {minimum}, got {value}"
        )
    return int(value)


def _key(matrix: np.ndarray) -> bytes:
    """The matrix up to a global phase, as a dictionary key."""
    flat = matrix.ravel()
    first = flat[np.argmax(np.abs(flat) > 0.1)]
    return (np.round(matrix * (abs(first) / first), 6) + (0.0 + 0.0j)).tobytes()


@cache
def _cliffords(n_qubits: int) -> tuple[list, dict]:
    """``[(gates, matrix)]`` of the Clifford group and the place of each matrix."""
    generators = [(g, (q,)) for q in range(n_qubits) for g in ("h", "s")]
    if n_qubits == 2:
        generators += [("cx", (0, 1)), ("cx", (1, 0))]
    identity = np.eye(2**n_qubits, dtype=complex)

    def full(gate) -> np.ndarray:
        name, qubits = gate
        if name != "cx":
            one = gate_matrix(name, 1, ())
            if n_qubits == 1:
                return one
            eye = np.eye(2)
            return np.kron(one, eye) if qubits == (0,) else np.kron(eye, one)
        matrix = gate_matrix("cx", 2, ())
        if qubits == (1, 0):
            swap = gate_matrix("swap", 2, ())
            matrix = swap @ matrix @ swap
        return matrix

    steps = [(gate, full(gate)) for gate in generators]
    elements = [((), identity)]
    places = {_key(identity): 0}
    for gates, matrix in elements:  # grows while we walk through it
        for gate, step in steps:
            product = step @ matrix
            key = _key(product)
            if key not in places:
                places[key] = len(elements)
                elements.append(((*gates, gate), product))
    return elements, places


def clifford_group(n_qubits: int) -> list[tuple[tuple, np.ndarray]]:
    """All Clifford gates on 1 or 2 qubits, up to a global phase.

    Returns:
        ``(gates, matrix)`` pairs, the gates made of ``h``, ``s`` and ``cx``:
        24 for one qubit and 11520 for two.

    Raises:
        ValueError: For another number of qubits.
    """
    if n_qubits not in (1, 2):
        raise ValueError(f"n_qubits must be 1 or 2, got {n_qubits}")
    return _cliffords(n_qubits)[0]


def _rb_circuit(n_qubits, length, rng, as_one_gate) -> Circuit:
    elements = clifford_group(n_qubits)
    places = _cliffords(n_qubits)[1]
    drawn = [int(i) for i in rng.integers(len(elements), size=length)]
    total = np.eye(2**n_qubits, dtype=complex)
    for i in drawn:
        total = elements[i][1] @ total
    drawn.append(places[_key(total.conj().T)])  # the one that undoes them all
    qubits = tuple(range(n_qubits))
    gates: list = []
    for i in drawn:
        if as_one_gate:
            gates.append(("unitary", qubits, elements[i][1]))
        else:
            gates += elements[i][0]
    return Circuit(n_qubits, gates)


def rb_circuit(
    n_qubits: int, length: int, seed: int = 0, as_one_gate: bool = False
) -> Circuit:
    """``length`` random Clifford gates followed by the one that undoes them.

    Without errors the qubits end in 0.

    Args:
        n_qubits: 1 or 2.
        length: Number of random Clifford gates.
        seed: Seed of the draws.
        as_one_gate: Keep each Clifford as one ``unitary`` gate, so that a noise
            model adds its error once per Clifford, in place of once per ``h``,
            ``s`` and ``cx``.

    Raises:
        ValueError: For bad arguments.
    """
    length = _positive("length", length, 0)
    return _rb_circuit(n_qubits, length, np.random.default_rng(seed), as_one_gate)


class RBResult(NamedTuple):
    """Result of :func:`randomized_benchmarking`.

    Attributes:
        lengths: The sequence lengths.
        survival: Mean chance to end in all zeros, for each length.
        decay: ``p`` of the fit ``survival = a * p**length + b``.
        error_per_clifford: ``r = (1 - p) (d - 1) / d`` with ``d = 2**n``.
        amplitude: ``a``.
        offset: ``b``.
    """

    lengths: np.ndarray
    survival: np.ndarray
    decay: float
    error_per_clifford: float
    amplitude: float
    offset: float


def randomized_benchmarking(
    run: Callable,
    n_qubits: int = 1,
    lengths: Sequence[int] = (1, 5, 10, 20, 50),
    sequences: int = 20,
    seed: int = 0,
    as_one_gate: bool = False,
) -> RBResult:
    """The average error of a Clifford gate (Magesan, Gambetta and Emerson).

    Random sequences of growing length are run; the chance to come back to all
    zeros falls as ``a * p**length + b`` (their equation 6), where ``a`` and
    ``b`` absorb errors of preparation and measurement. The error per Clifford
    is ``1 - p - (1 - p) / d`` (equation 5).

    Args:
        run: ``run(circuit) -> probabilities`` of all ``2**n`` results.
        n_qubits: 1 or 2.
        lengths: At least three different sequence lengths.
        sequences: Random sequences per length.
        seed: Seed of the draws.
        as_one_gate: As for :func:`rb_circuit`.

    Raises:
        ValueError: For bad arguments.
    """
    lengths = np.array([_positive("length", m, 0) for m in lengths])
    if len(set(lengths.tolist())) < 3:
        raise ValueError("give at least three different lengths")
    sequences = _positive("sequences", sequences)
    rng = np.random.default_rng(seed)
    survival = np.array(
        [
            np.mean(
                [
                    float(run(_rb_circuit(n_qubits, int(m), rng, as_one_gate))[0])
                    for _ in range(sequences)
                ]
            )
            for m in lengths
        ]
    )
    d = 2**n_qubits
    if np.ptp(survival) < 1e-9:  # no decay: nothing to fit
        return RBResult(lengths, survival, 1.0, 0.0, float(survival[0] - 1 / d), 1 / d)
    (a, p, b), _ = curve_fit(
        lambda m, a, p, b: a * p**m + b,
        lengths,
        survival,
        p0=(1 - 1 / d, 0.98, 1 / d),
        bounds=([-1.0, 0.0, -0.5], [1.5, 1.0, 1.5]),
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )
    error = (1 - p) * (d - 1) / d
    return RBResult(lengths, survival, float(p), float(error), float(a), float(b))


# Square roots of X, Y and W = (X + Y) / sqrt(2), the one-qubit gates of Arute
# et al.
def _square_root(pauli: np.ndarray) -> np.ndarray:
    return (np.eye(2) - 1j * pauli) / np.sqrt(2)


_X = np.array([[0, 1], [1, 0]])
_Y = np.array([[0, -1j], [1j, 0]])
_ROOTS = tuple(_square_root(p) for p in (_X, _Y, (_X + _Y) / np.sqrt(2)))


def random_circuit(n_qubits: int, depth: int, seed: int = 0) -> Circuit:
    """A random circuit for cross-entropy benchmarking.

    Each of the ``depth`` cycles puts on every qubit a square root of ``X``,
    ``Y`` or ``W = (X + Y) / sqrt(2)``, never the same twice in a row, and then
    ``cz`` on neighbouring pairs of a line, even and odd pairs in turn.

    Raises:
        ValueError: With fewer than 2 qubits or a negative depth.
    """
    n = _positive("n_qubits (the number of qubits)", n_qubits, 2)
    depth = _positive("depth", depth, 0)
    rng = np.random.default_rng(seed)
    previous = [-1] * n
    gates: list = []
    for cycle in range(depth):
        for q in range(n):
            choices = [k for k in range(3) if k != previous[q]]
            previous[q] = choices[int(rng.integers(len(choices)))]
            gates.append(("unitary", (q,), _ROOTS[previous[q]]))
        gates += [("cz", (q, q + 1)) for q in range(cycle % 2, n - 1, 2)]
    return Circuit(n, gates)


def linear_xeb(ideal, measured) -> float:
    """``2**n * sum_x measured(x) ideal(x) - 1`` (Arute et al., equation 1).

    Args:
        ideal: Probabilities without errors, length ``2**n``.
        measured: Frequencies of the device, the same length.

    Raises:
        ValueError: If the lengths differ.
    """
    ideal = np.asarray(ideal, dtype=float)
    measured = np.asarray(measured, dtype=float)
    if ideal.shape != measured.shape or ideal.ndim != 1:
        raise ValueError("ideal and measured must have the same length")
    return float(len(ideal) * np.dot(ideal, measured) - 1)


class XEBResult(NamedTuple):
    """Result of :func:`cross_entropy_benchmarking`.

    Attributes:
        fidelity: Mean linear XEB over the circuits.
        standard_error: Its typical statistical error.
        values: The value of each circuit.
    """

    fidelity: float
    standard_error: float
    values: np.ndarray


def cross_entropy_benchmarking(
    run: Callable,
    n_qubits: int,
    depth: int,
    circuits: int = 20,
    seed: int = 0,
    backend: str = "pennylane",
) -> XEBResult:
    """The linear cross-entropy benchmark on random circuits.

    It is near 1 for a perfect device and large random circuits, and 0 for
    results that are pure noise. For few qubits a perfect device gives about
    ``(2**n - 1) / (2**n + 1)``.

    Args:
        run: ``run(circuit) -> probabilities`` (or frequencies) of the device.
        n_qubits: Number of qubits, at least 2.
        depth: Cycles of :func:`random_circuit`.
        circuits: Number of random circuits, at least 2.
        seed: Seed of the circuits.
        backend: Backend that computes the ideal probabilities.

    Raises:
        ValueError: For bad arguments.
    """
    circuits = _positive("circuits", circuits, 2)
    ideal = get_backend(backend)
    values = []
    for number in range(circuits):
        circuit = random_circuit(n_qubits, depth, seed=[seed, number])
        values.append(linear_xeb(ideal.probabilities(circuit), run(circuit)))
    values = np.array(values)
    error = values.std(ddof=1) / np.sqrt(circuits)
    return XEBResult(float(values.mean()), float(error), values)


def quantum_volume_circuit(n_qubits: int, seed: int = 0) -> Circuit:
    """A model circuit of width and depth ``n_qubits`` (Cross et al.).

    Each layer pairs the qubits at random and applies a random ``SU(4)`` gate to
    each pair; with an odd number one qubit rests.

    Raises:
        ValueError: With fewer than 2 qubits.
    """
    n = _positive("n_qubits (the number of qubits)", n_qubits, 2)
    rng = np.random.default_rng(seed)
    gates = []
    for _ in range(n):
        order = rng.permutation(n)
        for k in range(n // 2):
            matrix = unitary_group.rvs(4, random_state=rng)
            matrix = matrix / np.linalg.det(matrix) ** 0.25
            pair = (int(order[2 * k]), int(order[2 * k + 1]))
            gates.append(("unitary", pair, matrix))
    return Circuit(n, gates)


class QuantumVolumeResult(NamedTuple):
    """Result of :func:`quantum_volume`.

    Attributes:
        heavy_fraction: Share of results that are heavy.
        lower_bound: What it is at least, with 97.5 % confidence.
        passed: Whether ``lower_bound`` is above 2/3, so that the device has a
            quantum volume of at least ``2**n``.
    """

    heavy_fraction: float
    lower_bound: float
    passed: bool


def quantum_volume(
    run: Callable,
    n_qubits: int,
    circuits: int = 100,
    shots: int = 1024,
    seed: int = 0,
    backend: str = "pennylane",
) -> QuantumVolumeResult:
    """Whether a device passes the quantum volume test on ``n_qubits`` qubits.

    A result is *heavy* if its ideal probability is above the median. A perfect
    device gives heavy results about 85 % of the time, pure noise 50 %. The test
    passes if, with confidence, more than two thirds are heavy (Cross et al.,
    algorithm 1). The quantum volume is ``2**n`` for the largest ``n`` that
    passes; call this for growing ``n``.

    Args:
        run: ``run(circuit) -> probabilities``: the frequencies of ``shots`` runs
            on the device.
        n_qubits: Width and depth of the circuits.
        circuits: Number of random circuits; the paper asks for at least 100.
        shots: Runs per circuit behind each answer of ``run``.
        seed: Seed of the circuits.
        backend: Backend that computes the ideal probabilities.

    Raises:
        ValueError: For bad arguments.
    """
    circuits = _positive("circuits", circuits)
    shots = _positive("shots", shots)
    ideal = get_backend(backend)
    heavy = 0.0
    for number in range(circuits):
        circuit = quantum_volume_circuit(n_qubits, seed=[seed, number])
        probabilities = np.asarray(ideal.probabilities(circuit), dtype=float)
        chosen = probabilities > np.median(probabilities)
        heavy += shots * float(np.asarray(run(circuit), dtype=float)[chosen].sum())
    total = circuits * shots
    spread = 2 * np.sqrt(max(heavy * (shots - heavy / circuits), 0.0))
    lower = (heavy - spread) / total
    return QuantumVolumeResult(float(heavy / total), float(lower), bool(lower > 2 / 3))
