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

"""Amplitude amplification (with Grover's search) and amplitude estimation.

Brassard, Hoyer, Mosca and Tapp, "Quantum amplitude amplification and
estimation" (2000). A circuit ``A`` gives a wanted answer with chance ``a``;
``a = sin^2(theta)``. The step ``Q = -A S_0 A^-1 S_wanted`` turns the state by
``2 theta`` towards the wanted answers.

Source read: arXiv:quant-ph/0005055v1, Eq. (1) (``Q = -A S_0 A^-1 S_chi``, followed
exactly) and Theorems 11 and 12 (amplitude estimation).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qcml.algorithms._controlled import fixed_gates, read
from qcml.algorithms.common import as_backend
from qcml.algorithms.phase_estimation import phase_estimation
from qcml.backends import Backend
from qcml.circuits import Circuit
from qcml.noise import NoiseModel


def _marked(marked, n_qubits: int) -> list[str]:
    strings = list(dict.fromkeys(marked))
    if not strings or any(
        not isinstance(s, str) or len(s) != n_qubits or set(s) - {"0", "1"}
        for s in strings
    ):
        raise ValueError(
            f"marked must be a list of bit strings of length {n_qubits}, got {marked!r}"
        )
    return strings


def phase_oracle(n_qubits: int, marked) -> Circuit:
    """A circuit that flips the sign of the marked basis states.

    Args:
        n_qubits: Number of qubits.
        marked: Bit strings such as ``["101"]``; the leftmost is qubit 0.

    Raises:
        ValueError: For an empty list or a string that does not fit.
    """
    everyone = tuple(range(n_qubits))
    if n_qubits == 1:
        flip = ("z", everyone)
    elif n_qubits == 2:
        flip = ("cz", everyone)
    else:
        flip = ("controlled", everyone, n_qubits - 1, "z")
    gates: list[tuple] = []
    for bits in _marked(marked, n_qubits):
        zeros = [("x", (q,)) for q, bit in enumerate(bits) if bit == "0"]
        gates += [*zeros, flip, *zeros]
    return Circuit(n_qubits, gates)


def _step(preparation: Circuit, marked) -> Circuit:
    """``Q = -A S_0 A^-1 S_wanted``."""
    n = preparation.n_qubits
    return Circuit(
        n,
        [
            *phase_oracle(n, marked).gates,
            *preparation.inverse().gates,
            *phase_oracle(n, ["0" * n]).gates,
            *preparation.gates,
            ("gphase", (), np.pi),  # the minus sign matters for estimation
        ],
    )


def amplitude_amplification_circuit(
    state_preparation: Circuit, marked, iterations: int
) -> Circuit:
    """``Q^iterations A |0...0>``.

    Args:
        state_preparation: The circuit ``A``, without parameters or
            ``amplitudes``.
        marked: The wanted bit strings.
        iterations: Number of steps ``Q``.

    Raises:
        ValueError: For bad bit strings or a negative number of steps.
    """
    if int(iterations) != iterations or iterations < 0:
        raise ValueError(f"iterations must be 0 or more, got {iterations!r}")
    fixed_gates(state_preparation)  # it must be possible to undo it
    step = _step(state_preparation, marked)
    return Circuit(
        state_preparation.n_qubits,
        [*state_preparation.gates, *step.gates * int(iterations)],
    )


@dataclass
class AmplificationResult:
    """What :func:`amplitude_amplification` found.

    Attributes:
        probability: Chance of measuring a marked answer at the end.
        best_bits: The most likely answer.
        probabilities: The chance of every answer; frequencies with ``shots``.
        iterations: Number of steps used.
        circuit: The circuit that was run.
    """

    probability: float
    best_bits: str
    probabilities: np.ndarray
    iterations: int
    circuit: Circuit


def amplitude_amplification(
    state_preparation: Circuit,
    marked,
    *,
    iterations: int | None = None,
    backend: str | Backend = "qcml",
    noise: NoiseModel | None = None,
    shots: int | None = None,
    seed: int = 0,
) -> AmplificationResult:
    """Make the marked answers of a circuit more likely.

    After ``m`` steps their chance is ``sin^2((2 m + 1) theta)``. More steps are
    not always better: the chance falls again after the best number.

    Args:
        state_preparation: The circuit ``A``.
        marked: The wanted bit strings.
        iterations: Number of steps. Default: ``floor(pi / (4 theta))``, with
            ``theta`` computed by simulating ``A``; on real hardware it is not
            known, see :func:`amplitude_estimation`.
        backend: Name or :class:`~qcml.backends.Backend`.
        noise: Errors to add while simulating.
        shots: Return frequencies of this many runs instead of exact chances.
        seed: Seed of those runs.

    Raises:
        ValueError: For bad input, or if ``A`` never gives a marked answer.
    """
    n = state_preparation.n_qubits
    backend = as_backend(backend)
    wanted = [int(bits, 2) for bits in _marked(marked, n)]
    if iterations is None:
        start = np.asarray(backend.probabilities(state_preparation), dtype=float)
        a = min(float(start[wanted].sum()), 1.0)
        if a < 1e-12:
            raise ValueError("the circuit has no chance of a marked answer")
        iterations = int(np.pi / (4 * np.arcsin(np.sqrt(a))) + 1e-9)
    circuit = amplitude_amplification_circuit(state_preparation, marked, iterations)
    probabilities = read(backend, circuit, None, noise, shots, seed)
    return AmplificationResult(
        probability=float(probabilities[wanted].sum()),
        best_bits=format(int(np.argmax(probabilities)), f"0{n}b"),
        probabilities=probabilities,
        iterations=int(iterations),
        circuit=circuit,
    )


def grover(n_qubits: int, marked, **options) -> AmplificationResult:
    """Grover's search (1996): find marked bit strings among ``2**n_qubits``.

    Amplitude amplification that starts from the equal mix of all answers.

    Args:
        n_qubits: Length of the bit strings.
        marked: The wanted bit strings.
        **options: As for :func:`amplitude_amplification`.

    Example:
        >>> from qcml.algorithms import grover
        >>> result = grover(2, ["10"])
        >>> result.best_bits, result.iterations
        ('10', 1)
    """
    start = Circuit(n_qubits, [("h", (q,)) for q in range(n_qubits)])
    return amplitude_amplification(start, marked, **options)


@dataclass
class AmplitudeEstimationResult:
    """What :func:`amplitude_estimation` found.

    Attributes:
        probability: The estimate of the chance ``a`` of a marked answer.
        probabilities: The chance of each value of the phase register.
        circuit: The circuit that was run.
    """

    probability: float
    probabilities: np.ndarray
    circuit: Circuit


def amplitude_estimation(
    state_preparation: Circuit,
    marked,
    n_phase_qubits: int,
    *,
    backend: str | Backend = "qcml",
    noise: NoiseModel | None = None,
    shots: int | None = None,
    seed: int = 0,
) -> AmplitudeEstimationResult:
    """Estimate the chance ``a`` that a circuit gives a marked answer.

    Phase estimation of ``Q`` gives ``y`` and the estimate
    ``sin^2(pi y / M)`` with ``M = 2**n_phase_qubits``. With chance at least
    ``8 / pi^2`` it is within ``2 pi sqrt(a (1 - a)) / M + pi^2 / M^2`` of
    ``a``: the error falls like ``1 / M``, while counting samples only gets
    ``1 / sqrt(M)``.

    Args:
        state_preparation: The circuit ``A``.
        marked: The wanted bit strings.
        n_phase_qubits: Bits of the answer; ``Q`` is run ``M - 1`` times.
        backend: Name or :class:`~qcml.backends.Backend`.
        noise: Errors to add while simulating.
        shots: Use the most frequent of this many runs.
        seed: Seed of those runs.

    Raises:
        ValueError: For bad input.
    """
    fixed_gates(state_preparation)
    found = phase_estimation(
        _step(state_preparation, marked),
        n_phase_qubits,
        state_preparation,
        backend=backend,
        noise=noise,
        shots=shots,
        seed=seed,
    )
    return AmplitudeEstimationResult(
        probability=float(np.sin(np.pi * found.phase) ** 2),
        probabilities=found.probabilities,
        circuit=found.circuit,
    )
