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

"""Phase estimation: read ``phi`` in ``U |psi> = exp(2 pi i phi) |psi>``.

Versions read: arXiv:quant-ph/9708016v1 (Cleve et al., the circuit), quant-ph/9511007v1
(Griffiths and Niu, the semiclassical Fourier transform) and quant-ph/0610214v3
(Dobsicek et al., one qubit used again for each bit). Differs: the probabilities are
computed by a simulator, so no error bound or repeat count of those papers is used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qcml.algorithms._controlled import controlled, fixed_gates, frequencies, read
from qcml.algorithms.common import as_backend
from qcml.backends import Backend
from qcml.circuits import Circuit
from qcml.noise import NoiseModel


def qft(n_qubits: int) -> Circuit:
    """The quantum Fourier transform.

    It maps ``|j>`` to ``sum_k exp(2 pi i j k / N) |k> / sqrt(N)`` with
    ``N = 2**n_qubits``; qubit 0 is the most significant bit of ``j`` and ``k``.
    ``qft(n).inverse()`` undoes it.

    Args:
        n_qubits: Number of qubits.
    """
    gates: list[tuple] = []
    for j in range(n_qubits):
        gates.append(("h", (j,)))
        for k in range(j + 1, n_qubits):
            gates.append(("cp", (k, j), 2 * np.pi / 2 ** (k - j + 1)))
    gates += [("swap", (j, n_qubits - 1 - j)) for j in range(n_qubits // 2)]
    return Circuit(n_qubits, gates)


class _Powers:
    """``U**k`` as gates on the system qubits, which start at ``offset``."""

    def __init__(self, unitary, offset: int) -> None:
        if isinstance(unitary, Circuit):
            self.n_qubits = unitary.n_qubits
            self.gates = fixed_gates(unitary, offset)
            self.matrix = None
        else:
            self.matrix = np.asarray(unitary, dtype=complex)
            if self.matrix.ndim != 2:
                raise ValueError("this takes one circuit or one matrix")
            self.n_qubits = max(len(self.matrix).bit_length() - 1, 1)
            # Circuit refuses a matrix that is not unitary or has the wrong size.
            Circuit(
                self.n_qubits,
                [("unitary", tuple(range(self.n_qubits)), self.matrix)],
            )
        self.qubits = tuple(range(offset, offset + self.n_qubits))
        self.offset = offset

    def __call__(self, power: int) -> list[tuple]:
        if self.matrix is None:
            return self.gates * power
        matrix = np.linalg.matrix_power(self.matrix, power)
        return [("unitary", self.qubits, matrix)]

    def preparation(self, circuit: Circuit | None) -> list[tuple]:
        if circuit is None:
            return []
        if circuit.n_qubits != self.n_qubits:
            raise ValueError(
                f"state_preparation has {circuit.n_qubits} qubits, "
                f"the unitary {self.n_qubits}"
            )
        return fixed_gates(circuit, self.offset)


def _check_bits(n_bits: int) -> None:
    if int(n_bits) != n_bits or n_bits < 1:
        raise ValueError(f"the number of bits must be at least 1, got {n_bits!r}")


def phase_estimation_circuit(
    unitary, n_phase_qubits: int, state_preparation: Circuit | None = None
) -> Circuit:
    """The standard phase estimation circuit (Cleve et al., 1998).

    Qubits ``0 .. n_phase_qubits - 1`` end up holding the phase as a binary
    number, the rest hold the system.

    Args:
        unitary: A :class:`~qcml.circuits.Circuit` without parameters, or a
            unitary matrix. A circuit is repeated ``2**k`` times for the ``k``-th
            phase qubit, as on hardware; a matrix is raised to that power.
        n_phase_qubits: Bits of the answer.
        state_preparation: Circuit that makes the start state of the system
            (default: all zeros).

    Raises:
        ValueError: If the unitary or the sizes are not usable.
    """
    _check_bits(n_phase_qubits)
    t = int(n_phase_qubits)
    powers = _Powers(unitary, t)
    gates = powers.preparation(state_preparation)
    gates += [("h", (j,)) for j in range(t)]
    for j in range(t):
        gates += controlled(powers(2 ** (t - 1 - j)), (j,))
    gates += qft(t).inverse().gates
    return Circuit(t + powers.n_qubits, gates)


def iterative_phase_estimation_circuit(
    unitary, n_bits: int, state_preparation: Circuit | None = None
) -> Circuit:
    """Phase estimation with one extra qubit, used ``n_bits`` times.

    Qubit 0 is reset, used and measured once per bit, starting with the least
    significant one; each round turns the phase back by what is already known
    (Griffiths and Niu, 1996; Dobsicek et al., 2007). Classical bit 0 holds the
    most significant bit of the phase. The probabilities equal those of
    :func:`phase_estimation_circuit`.

    Args:
        unitary: As for :func:`phase_estimation_circuit`.
        n_bits: Bits of the answer.
        state_preparation: As for :func:`phase_estimation_circuit`.

    Raises:
        ValueError: If the unitary or the sizes are not usable.
    """
    _check_bits(n_bits)
    t = int(n_bits)
    powers = _Powers(unitary, 1)
    gates = powers.preparation(state_preparation)
    for bit in reversed(range(t)):
        gates += [("reset", (0,)), ("h", (0,))]
        gates += controlled(powers(2**bit), (0,))
        for known in range(bit + 1, t):
            turn = ("p", (0,), -2 * np.pi / 2 ** (known - bit + 1))
            gates.append(("if", (), ("bit", known), [turn], []))
        gates += [("h", (0,)), ("measure", (0,), bit)]
    return Circuit(1 + powers.n_qubits, gates)


@dataclass
class PhaseEstimationResult:
    """What :func:`phase_estimation` found.

    Attributes:
        phase: The most likely answer, in ``[0, 1)``.
        probabilities: The chance of each answer ``m / 2**t``, for
            ``m = 0 .. 2**t - 1``; frequencies with ``shots``.
        circuit: The circuit that was run.
    """

    phase: float
    probabilities: np.ndarray
    circuit: Circuit


def phase_estimation(
    unitary,
    n_phase_qubits: int,
    state_preparation: Circuit | None = None,
    *,
    iterative: bool = False,
    backend: str | Backend = "qcml",
    noise: NoiseModel | None = None,
    shots: int | None = None,
    seed: int = 0,
) -> PhaseEstimationResult:
    """The phase ``phi`` in ``U |psi> = exp(2 pi i phi) |psi>``, to ``t`` bits.

    The chance of the answer ``m`` is
    ``|sum_k exp(2 pi i k (phi - m / 2^t)) / 2^t|^2``: certain if ``phi`` is a
    multiple of ``1 / 2^t``. If the start state mixes several eigenstates, the
    answers mix with the squared sizes of their parts.

    Args:
        unitary: As for :func:`phase_estimation_circuit`.
        n_phase_qubits: Bits ``t`` of the answer.
        state_preparation: Circuit that makes ``|psi>`` (default: all zeros).
        iterative: Use one extra qubit and measurement instead of ``t`` qubits
            (:func:`iterative_phase_estimation_circuit`).
        backend: Name or :class:`~qcml.backends.Backend`.
        noise: Errors to add while simulating.
        shots: Return frequencies of this many runs instead of exact chances.
        seed: Seed of those runs.

    Raises:
        ValueError: If the unitary or the sizes are not usable.

    Example:
        >>> from qcml.algorithms import phase_estimation
        >>> from qcml.circuits import Circuit
        >>> t_gate = Circuit(1, [("t", (0,))])
        >>> one = Circuit(1, [("x", (0,))])
        >>> phase_estimation(t_gate, 3, one).phase
        0.125
    """
    backend = as_backend(backend)
    t = n_phase_qubits
    if iterative:
        circuit = iterative_phase_estimation_circuit(unitary, t, state_preparation)
        exact = np.zeros(2**t)
        for bits, chance in backend.bit_probabilities(circuit, noise=noise).items():
            exact[int(bits, 2)] = chance
        probabilities = frequencies(exact, shots, seed)
    else:
        circuit = phase_estimation_circuit(unitary, t, state_preparation)
        probabilities = read(backend, circuit, range(t), noise, shots, seed)
    return PhaseEstimationResult(
        phase=int(np.argmax(probabilities)) / 2**t,
        probabilities=probabilities,
        circuit=circuit,
    )
