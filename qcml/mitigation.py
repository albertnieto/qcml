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

"""Reducing the effect of errors on results: no extra qubits needed.

Versions read: arXiv:1612.02058v3, arXiv:2005.10921v2 (folding), arXiv:2006.14044v2,
arXiv:1512.01098v3, arXiv:2005.10189v3 and arXiv:quant-ph/9809071v2.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cache
from itertools import product
from typing import NamedTuple

import numpy as np

from qcml.circuits import Circuit
from qcml.circuits.ir import Parameter, walk
from qcml.circuits.matrices import gate_matrix
from qcml.noise import NoiseModel

__all__ = [
    "CancellationResult",
    "calibrate_readout",
    "clifford_data_regression",
    "correct_readout",
    "dynamical_decoupling",
    "fold",
    "pauli_twirl",
    "probabilistic_error_cancellation",
    "twirled_average",
    "zero_noise_extrapolation",
]


def fold(circuit: Circuit, scale: int) -> Circuit:
    """A circuit that does the same with ``scale`` times as many gates.

    ``U`` becomes ``U (U^-1 U)^((scale - 1) / 2)``. Without noise the result is
    unchanged; with gate noise the errors grow about ``scale`` times.

    Raises:
        ValueError: If ``scale`` is not a positive odd number, or the circuit
            cannot be inverted (measurement or ``amplitudes``).
    """
    if int(scale) != scale or scale < 1 or scale % 2 == 0:
        raise ValueError(f"scale must be a positive odd number, got {scale!r}")
    gates = list(circuit.gates)
    if scale > 1:
        # the barriers stop a hardware compiler from cancelling U^-1 U
        barrier = ("barrier", tuple(range(circuit.n_qubits)))
        step = [barrier, *circuit.inverse().gates, barrier, *circuit.gates]
        gates += step * (int(scale) // 2)
    return Circuit(circuit.n_qubits, gates)


def zero_noise_extrapolation(
    run: Callable[[Circuit], float],
    circuit: Circuit,
    scales: Sequence[int] = (1, 3, 5),
    method: str = "richardson",
) -> float:
    """Estimate the value without noise from values with more noise.

    Runs folded circuits and extends the trend back to noise scale 0 (Temme,
    Bravyi and Gambetta, 2017; folding: Giurgica-Tiron et al., 2020). It is an
    estimate, not an exact result: folding multiplies the errors only roughly by
    the scale, because not every error changes the value equally.

    Args:
        run: ``run(circuit) -> value``, for example a noisy expectation value.
        circuit: A circuit with all values filled in or bound by ``run``.
        scales: Odd noise scales, see :func:`fold`.
        method: ``"richardson"`` (the polynomial through all points) or
            ``"linear"`` (a straight line fitted to them).

    Raises:
        ValueError: For an unknown method or fewer than two distinct scales.
    """
    if method not in ("richardson", "linear"):
        raise ValueError(f"method must be 'richardson' or 'linear', got {method!r}")
    if len(set(scales)) != len(scales) or len(scales) < 2:
        raise ValueError(f"give at least two different scales, got {scales}")
    values = [float(run(fold(circuit, scale))) for scale in scales]
    degree = len(scales) - 1 if method == "richardson" else 1
    return float(np.polyval(np.polyfit(scales, values, degree), 0.0))


def calibrate_readout(run: Callable, n_qubits: int, full: bool = False) -> np.ndarray:
    """Measure how often each result is read wrongly.

    Bravyi, Sheldon, Kandala, McKay and Gambetta, "Mitigating measurement errors
    in multiqubit experiments" (2021, arXiv:2006.14044). Known basis states are
    prepared with ``x`` gates and measured.

    Args:
        run: ``run(circuit) -> probabilities`` of length ``2**n_qubits``.
        n_qubits: Number of qubits.
        full: Prepare all ``2**n_qubits`` basis states and return the whole
            matrix. By default each qubit is taken to err on its own (the
            paper's tensor product model), which needs only two states.

    Returns:
        ``(n_qubits, 2, 2)``, or ``(2**n, 2**n)`` with ``full``. Entry
        ``[read, prepared]`` is the chance to read ``read``.
    """

    def measure(bits) -> np.ndarray:
        gates = [("x", (q,)) for q, bit in enumerate(bits) if bit]
        return np.asarray(run(Circuit(n_qubits, gates)), dtype=float)

    if full:
        states = product((0, 1), repeat=n_qubits)
        return np.stack([measure(bits) for bits in states], axis=1)
    zeros = measure([0] * n_qubits).reshape((2,) * n_qubits)
    ones = measure([1] * n_qubits).reshape((2,) * n_qubits)
    out = []
    for q in range(n_qubits):
        others = tuple(i for i in range(n_qubits) if i != q)
        out.append(np.stack([zeros.sum(axis=others), ones.sum(axis=others)], axis=1))
    return np.stack(out)


def correct_readout(probabilities, error) -> np.ndarray:
    """Undo readout errors in measured probabilities.

    The known confusion matrix is inverted. With estimated probabilities the
    inverse can give small negative numbers; they are set to 0 and the rest
    rescaled.

    Args:
        probabilities: Length ``2**n``.
        error: The chance below 0.5 that a bit is wrong, the same for every
            qubit, or a matrix from :func:`calibrate_readout`.

    Raises:
        ValueError: If ``error`` does not fit.
    """
    probs = np.asarray(probabilities, dtype=float)
    n = probs.size.bit_length() - 1
    if probs.ndim != 1 or probs.size != 2**n:
        raise ValueError("probabilities must have length 2**n")
    if np.ndim(error) == 0:
        if not 0 <= error < 0.5:
            raise ValueError(f"the error rate must be in [0, 0.5), got {error}")
        error = np.tile([[1 - error, error], [error, 1 - error]], (n, 1, 1))
    matrix = np.asarray(error, dtype=float)
    if matrix.shape not in ((n, 2, 2), (2**n, 2**n)):
        raise ValueError(f"the calibration matrix does not fit {n} qubits")
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        raise ValueError("the calibration matrix cannot be inverted") from None
    if matrix.ndim == 2:
        out = inverse @ probs
    else:
        table = probs.reshape((2,) * n)
        for q in range(n):
            table = np.moveaxis(np.tensordot(inverse[q], table, axes=(1, q)), 0, q)
        out = table.reshape(-1)
    out = np.clip(out, 0, None)
    return out / out.sum()


_PAULI_NAMES = ("i", "x", "y", "z")


@cache
def _twirl_table(name: str) -> dict:
    """For each Pauli pair ``P`` the pair ``C P C^-1`` and its sign."""
    gate = gate_matrix(name, 2, ())
    one = [np.eye(2)] + [gate_matrix(p, 1, ()) for p in _PAULI_NAMES[1:]]
    pairs = list(product(range(4), repeat=2))
    table = {}
    for a, b in pairs:
        moved = gate @ np.kron(one[a], one[b]) @ gate.conj().T
        for c, d in pairs:
            overlap = np.trace(np.kron(one[c], one[d]).conj().T @ moved) / 4
            if abs(overlap) > 0.5:
                table[a, b] = (c, d, overlap.real < 0)
    return table


def _paulis(pair, qubits) -> list:
    return [(_PAULI_NAMES[k], (q,)) for k, q in zip(pair, qubits, strict=True) if k]


def _twirl(gates, rng) -> list:
    out = []
    for gate in gates:
        name, qubits = gate[:2]
        if name in ("if", "while"):
            blocks = [tuple(_twirl(block, rng)) for block in gate[3:]]
            out.append((*gate[:3], *blocks))
        elif name in ("cx", "cz"):
            a, b = (int(k) for k in rng.integers(4, size=2))
            c, d, negative = _twirl_table(name)[a, b]
            out += [*_paulis((a, b), qubits), gate, *_paulis((c, d), qubits)]
            if negative:
                out.append(("gphase", (), np.pi))
        else:
            out.append(gate)
    return out


def pauli_twirl(circuit: Circuit, seed: int = 0) -> Circuit:
    """A random circuit that does the same, with Paulis around ``cx`` and ``cz``.

    Each ``cx`` or ``cz`` gets random Pauli gates ``P`` before it and
    ``C P C^-1`` after it, which cancel if the gate is perfect. Averaged over
    many circuits, a systematic error of the gate becomes a random Pauli error,
    which adds up much more slowly (Wallman and Emerson, "Noise tailoring for
    scalable quantum computation via randomized compiling", 2016,
    arXiv:1512.01098). Unlike there, the Paulis are not merged into
    neighbouring gates, so they count as extra gates for the noise model.

    Examples:
        >>> from qcml.circuits import Circuit
        >>> from qcml.mitigation import pauli_twirl
        >>> twirled = pauli_twirl(Circuit(2, [("cx", (0, 1))]), seed=4)
        >>> ("cx", (0, 1)) in twirled.gates
        True
    """
    return Circuit(circuit.n_qubits, _twirl(circuit.gates, np.random.default_rng(seed)))


def twirled_average(
    run: Callable[[Circuit], float], circuit: Circuit, copies: int = 20, seed: int = 0
) -> float:
    """The mean of ``run`` over ``copies`` twirled circuits, see :func:`pauli_twirl`.

    Raises:
        ValueError: If ``copies`` is not a positive integer.
    """
    if int(copies) != copies or copies < 1:
        raise ValueError(f"copies must be a positive integer, got {copies!r}")
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(int(copies)):
        values.append(run(Circuit(circuit.n_qubits, _twirl(circuit.gates, rng))))
    return float(np.mean(values))


# Pieces of the waiting time, and the gates between them.
_SEQUENCES = {
    "xx": ((1 / 4, 1 / 2, 1 / 4), ("x", "x")),
    "xy4": ((1 / 8, 1 / 4, 1 / 4, 1 / 4, 1 / 8), ("x", "y", "x", "y")),
}


def _decouple(gates, sequence: str) -> list:
    parts, pulses = _SEQUENCES[sequence]
    out = []
    for gate in gates:
        name, qubits = gate[:2]
        if name in ("if", "while"):
            blocks = [tuple(_decouple(block, sequence)) for block in gate[3:]]
            out.append((*gate[:3], *blocks))
        elif name == "delay":
            duration = gate[2]
            for i, part in enumerate(parts):
                out.append(("delay", qubits, duration * part))
                if i < len(pulses):
                    out += [(pulses[i], (q,)) for q in qubits]
            if sequence == "xy4" and len(qubits) % 2:
                out.append(("gphase", (), np.pi))  # X Y X Y = -1
        else:
            out.append(gate)
    return out


def dynamical_decoupling(circuit: Circuit, sequence: str = "xy4") -> Circuit:
    """Add pulses inside every ``delay`` that cancel a slow drift.

    Viola, Knill and Lloyd, "Dynamical decoupling of open quantum systems"
    (1999, arXiv:quant-ph/9809071): flipping a waiting qubit at regular times
    averages out what the surroundings do to it, if that changes slowly compared
    with the time between pulses. It does not help against fast random noise,
    such as ``t1`` and ``t2`` of :class:`~qcml.noise.NoiseModel`.

    Args:
        circuit: The circuit; only its ``delay`` gates change.
        sequence: ``"xx"`` (two X pulses; against drift about Z) or ``"xy4"``
            (X, Y, X, Y; against drift about any axis).

    Raises:
        ValueError: For an unknown sequence.
    """
    if sequence not in _SEQUENCES:
        raise ValueError(f"sequence must be 'xx' or 'xy4', got {sequence!r}")
    return Circuit(circuit.n_qubits, _decouple(circuit.gates, sequence))


class CancellationResult(NamedTuple):
    """Result of :func:`probabilistic_error_cancellation`.

    Attributes:
        value: The estimate.
        standard_error: Its typical statistical error.
        overhead: ``gamma``; the error grows with it, and the number of runs
            needed for a given error with its square.
    """

    value: float
    standard_error: float
    overhead: float


def _quasi_probabilities(p: float) -> np.ndarray:
    """Weights of I, X, Y, Z that undo depolarizing noise of probability ``p``.

    The noise multiplies ``X``, ``Y`` and ``Z`` by ``f = 1 - 4p/3``. The weights
    add up to 1 and three of them are negative.
    """
    f = 1 - 4 * p / 3
    return np.array([1 + 3 / f] + [1 - 1 / f] * 3) / 4


def _insert_paulis(gate: tuple, paulis) -> tuple:
    """``gate`` followed by Paulis, as one gate, so that noise acts once."""
    if not any(paulis):
        return gate
    name, qubits, *values = gate
    matrix = np.ones((1, 1))
    for k in paulis:
        one = np.eye(2) if k == 0 else gate_matrix(_PAULI_NAMES[k], 1, ())
        matrix = np.kron(matrix, one)
    return ("unitary", qubits, matrix @ gate_matrix(name, len(qubits), values))


def probabilistic_error_cancellation(
    run: Callable[[Circuit], float],
    circuit: Circuit,
    noise: NoiseModel,
    samples: int = 1000,
    seed: int = 0,
) -> CancellationResult:
    """Undo known gate noise on average by running random variants.

    Temme, Bravyi and Gambetta, "Error mitigation for short-depth quantum
    circuits" (2017, arXiv:1612.02058): the perfect gate is written as a sum of
    noisy gates followed by Paulis, with some negative weights. Circuits are
    drawn with chance ``|weight| / gamma`` and their values added with the sign
    of the weight. The result is right on average; ``gamma`` grows
    exponentially with the number of gates.

    Args:
        run: ``run(circuit) -> value`` with the noise, such as a noisy
            expectation value.
        circuit: A circuit without measurement, with its values filled in.
        noise: The noise of ``run``: depolarizing errors (and readout errors,
            which are not corrected here).
        samples: Number of random circuits.
        seed: Seed of the draws.

    Raises:
        ValueError: For other kinds of noise, noise too strong to undo, or a
            circuit with measurement or parameters.
    """
    circuit.require_static()
    if circuit.n_params:
        raise ValueError("bind the parameters of the circuit first")
    if int(samples) != samples or samples < 2:
        raise ValueError(f"samples must be an integer above 1, got {samples!r}")
    if (
        noise.amplitude_damping
        or noise.two_qubit_zz
        or noise.errors
        or noise.leakage
        or noise.seepage
        or noise.slow
        or noise.native is not None
        or noise.durations is not None
    ):
        raise ValueError("only depolarizing noise can be cancelled")
    one = noise.depolarizing
    two = noise.two_qubit_depolarizing
    two = one if two is None else two
    if max(one, two) >= 0.75:
        raise ValueError("depolarizing noise of 0.75 or more cannot be undone")
    weights = {1: _quasi_probabilities(one), 2: _quasi_probabilities(two)}
    skipped = ("gphase", "delay", "barrier", "amplitudes")
    gamma = 1.0
    for name, qubits, *_ in circuit.gates:
        if name not in skipped:
            gamma *= np.abs(weights[min(len(qubits), 2)]).sum() ** len(qubits)
    rng = np.random.default_rng(seed)
    values = np.empty(int(samples))
    for i in range(int(samples)):
        gates, sign = [], 1.0
        for gate in circuit.gates:
            name, qubits = gate[:2]
            if name in skipped:
                gates.append(gate)
                continue
            q = weights[min(len(qubits), 2)]
            chance = np.abs(q) / np.abs(q).sum()
            drawn = rng.choice(4, size=len(qubits), p=chance)
            sign *= np.prod(np.sign(q[drawn]))
            gates.append(_insert_paulis(gate, drawn))
        value = run(Circuit(circuit.n_qubits, gates))
        values[i] = gamma * sign * value
    error = values.std(ddof=1) / np.sqrt(len(values))
    return CancellationResult(float(values.mean()), float(error), float(gamma))


_ROTATIONS = ("rx", "ry", "rz", "p", "rxx", "ryy", "rzz")
_QUARTERS = np.arange(4) * np.pi / 2


def _is_non_clifford(gate: tuple) -> bool:
    if gate[0] == "t":
        return True
    if gate[0] not in _ROTATIONS:
        return False
    turns = float(gate[2]) / (np.pi / 2)
    return abs(turns - round(turns)) > 1e-9


def _to_clifford(gate: tuple, rng) -> tuple:
    """A near Clifford rotation, drawn with weight ``exp(-distance^2 / 0.25)``."""
    name, qubits = gate[:2]
    name, angle = ("p", np.pi / 4) if name == "t" else (name, float(gate[2]))
    distance = np.angle(np.exp(1j * (_QUARTERS - angle)))
    weight = np.exp(-(distance**2) / 0.25)
    return (name, qubits, float(rng.choice(_QUARTERS, p=weight / weight.sum())))


def clifford_data_regression(
    run: Callable[[Circuit], float],
    exact: Callable[[Circuit], float],
    circuit: Circuit,
    n_circuits: int = 40,
    keep: int | None = None,
    seed: int = 0,
) -> float:
    """Learn the effect of noise from circuits that are easy to simulate.

    Czarnik, Arrasmith, Coles and Cincio, "Error mitigation with Clifford
    quantum-circuit data" (2021, arXiv:2005.10189). Training circuits are copies
    of ``circuit`` with most rotations and ``t`` gates replaced by nearby
    Clifford ones. For each, the noisy value from ``run`` and the exact value are
    computed, a line ``exact = a * noisy + b`` is fitted (equations 2 and 3),
    and applied to the noisy value of ``circuit``. It is a statistical estimate:
    it usually helps, but for a single circuit the result can be worse than the
    noisy value.

    Args:
        run: ``run(circuit) -> noisy value``.
        exact: ``exact(circuit) -> value without noise``, by simulation.
        circuit: The circuit, with its values filled in.
        n_circuits: Number of training circuits.
        keep: How many non-Clifford gates each training circuit keeps
            (default: half of them, at most 10). Keeping more usually gives a
            better fit, but makes ``exact`` more expensive on a simulator made
            for Clifford gates.
        seed: Seed of the random replacements.

    Raises:
        ValueError: For bad arguments, or training circuits that all give the
            same noisy value, so that no line can be fitted.
    """
    if int(n_circuits) != n_circuits or n_circuits < 2:
        raise ValueError(f"n_circuits must be an integer above 1, got {n_circuits!r}")
    if any(isinstance(v, Parameter) for g in walk(circuit.gates) for v in g[2:]):
        raise ValueError("bind the parameters of the circuit first")
    positions = [i for i, gate in enumerate(circuit.gates) if _is_non_clifford(gate)]
    keep = min(len(positions) // 2, 10) if keep is None else keep
    if not 0 <= keep <= len(positions):
        raise ValueError(f"keep must be between 0 and {len(positions)}, got {keep}")
    rng = np.random.default_rng(seed)
    noisy, ideal = [], []
    for _ in range(int(n_circuits)):
        gates = list(circuit.gates)
        for i in rng.permutation(positions)[keep:]:
            gates[i] = _to_clifford(gates[i], rng)
        training = Circuit(circuit.n_qubits, gates)
        noisy.append(float(run(training)))
        ideal.append(float(exact(training)))
    if np.ptp(noisy) < 1e-9:
        raise ValueError(
            "all training circuits give the same noisy value; keep more gates"
        )
    slope, offset = np.polyfit(noisy, ideal, 1)
    return float(slope * run(circuit) + offset)
