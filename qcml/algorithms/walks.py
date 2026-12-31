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

"""Quantum walks: the quantum versions of a random walk on a graph.

Versions read: arXiv:quant-ph/9706062v2 (Farhi and Gutmann, continuous time),
quant-ph/0012090v2 (Aharonov et al., coined walks on graphs) and quant-ph/0401053v1
(Szegedy, Definition 1). Differs: one step here is SWAP times a reflection, so two
steps make Szegedy's operator.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qcml.algorithms._controlled import controlled, read
from qcml.algorithms.amplitude import phase_oracle
from qcml.algorithms.block_encoding import preparation_matrix
from qcml.algorithms.common import as_backend
from qcml.backends import Backend
from qcml.circuits import Circuit
from qcml.noise import NoiseModel


@dataclass
class WalkResult:
    """Where a walk ended.

    Attributes:
        probabilities: The chance of being at each place; frequencies with
            ``shots``.
        circuit: The circuit that was run.
    """

    probabilities: np.ndarray
    circuit: Circuit


def _start_gates(start: int, size: int, qubits: range) -> list[tuple]:
    if not 0 <= start < size:
        raise ValueError(f"start must be from 0 to {size - 1}, got {start}")
    n = len(qubits)
    return [("x", (q,)) for i, q in enumerate(qubits) if start >> (n - 1 - i) & 1]


def continuous_walk(
    adjacency,
    time: float,
    start: int = 0,
    *,
    backend: str | Backend = "qcml",
    noise: NoiseModel | None = None,
    shots: int | None = None,
    seed: int = 0,
) -> WalkResult:
    """Continuous-time walk: the state is ``exp(-i A t) |start>``.

    Farhi and Gutmann (1998). ``A`` is the adjacency matrix of the graph. The
    circuit is one ``unitary`` gate; for graphs given as sums of Pauli words,
    :func:`~qcml.algorithms.trotter_circuit` builds it from small gates.

    Args:
        adjacency: Symmetric (or Hermitian) matrix, at least 2 by 2.
        time: How long to walk.
        start: Node to start at.
        backend: Name or :class:`~qcml.backends.Backend`.
        noise: Errors to add while simulating. The circuit has ``2**n`` states;
            if the graph has fewer nodes, noise can move the walker to an unused
            one, and the chances add up to less than 1.
        shots: Return frequencies of this many runs instead of exact chances.
        seed: Seed of those runs.

    Raises:
        ValueError: For a matrix that is not symmetric or too small, or a start
            outside the graph.

    Example:
        >>> from qcml.algorithms import continuous_walk
        >>> walk = continuous_walk([[0, 1], [1, 0]], time=0.5)
        >>> walk.probabilities.round(4).tolist()
        [0.7702, 0.2298]
    """
    matrix = np.asarray(adjacency, dtype=complex)
    nodes = len(matrix)
    if matrix.shape != (nodes, nodes) or not np.allclose(matrix, matrix.conj().T):
        raise ValueError("the adjacency matrix must be square and symmetric")
    if nodes < 2:
        raise ValueError("the graph needs at least two nodes")
    n = (nodes - 1).bit_length()
    padded = np.zeros((2**n, 2**n), dtype=complex)  # extra states are not linked
    padded[:nodes, :nodes] = matrix
    values, vectors = np.linalg.eigh(padded)
    evolution = (vectors * np.exp(-1j * time * values)) @ vectors.conj().T
    circuit = Circuit(
        n,
        [
            *_start_gates(start, nodes, range(n)),
            ("unitary", tuple(range(n)), evolution),
        ],
    )
    probabilities = read(as_backend(backend), circuit, None, noise, shots, seed)
    return WalkResult(probabilities[:nodes], circuit)


def coined_walk_circuit(
    n_qubits: int, steps: int, start: int = 0, coin_state=()
) -> Circuit:
    """A coined walk on a ring of ``2**n_qubits`` places (Aharonov et al., 2001).

    Qubit 0 is the *coin*, the others hold the place. Each step applies a
    Hadamard gate to the coin, then moves one place up if the coin is 0 and one
    place down if it is 1.

    Args:
        n_qubits: Qubits of the place register.
        steps: Number of steps.
        start: Place to start at.
        coin_state: Gates on qubit 0 that make the first coin state (default 0).

    Raises:
        ValueError: For bad sizes.
    """
    if n_qubits < 1:
        raise ValueError(f"the ring needs at least one qubit, got {n_qubits}")
    if int(steps) != steps or steps < 0:
        raise ValueError(f"steps must be 0 or more, got {steps!r}")
    place = range(1, n_qubits + 1)
    # Adding one flips a bit when all the bits below it are 1.
    add = []
    for q in place:
        add += controlled([("x", (q,))], (0, *range(q + 1, n_qubits + 1)))
    subtract = add[::-1]
    step = [("h", (0,)), ("x", (0,)), *add, ("x", (0,)), *subtract]
    gates = [*_start_gates(start, 2**n_qubits, place), *coin_state]
    return Circuit(n_qubits + 1, gates + step * int(steps))


def coined_walk(
    n_qubits: int,
    steps: int,
    start: int = 0,
    coin_state=(),
    *,
    backend: str | Backend = "qcml",
    noise: NoiseModel | None = None,
    shots: int | None = None,
    seed: int = 0,
) -> WalkResult:
    """Run :func:`coined_walk_circuit` and read the place.

    After ``t`` steps the walker is typically about ``t`` places away, a random
    walk only about ``sqrt(t)``.

    Args:
        n_qubits: As for :func:`coined_walk_circuit`.
        steps: As for :func:`coined_walk_circuit`.
        start: As for :func:`coined_walk_circuit`.
        coin_state: As for :func:`coined_walk_circuit`.
        backend: Name or :class:`~qcml.backends.Backend`.
        noise: Errors to add while simulating.
        shots: Return frequencies of this many runs instead of exact chances.
        seed: Seed of those runs.
    """
    circuit = coined_walk_circuit(n_qubits, steps, start, coin_state)
    place = range(1, n_qubits + 1)
    probabilities = read(as_backend(backend), circuit, place, noise, shots, seed)
    return WalkResult(probabilities, circuit)


def szegedy_walk_circuit(transition) -> Circuit:
    """One step of Szegedy's walk for a Markov chain (2004).

    A *Markov chain* jumps from place ``x`` to place ``y`` with chance
    ``P[x, y]``. The walk uses two registers and one step is
    ``SWAP (2 Pi - I)``, where ``Pi`` projects onto the states
    ``|x> sum_y sqrt(P[x, y]) |y>``. Its phases are ``+-arccos(lambda)`` for the
    eigenvalues ``lambda`` of ``D[x, y] = sqrt(P[x, y] P[y, x])`` (plus trivial
    ones on the rest of the space). Two steps are Szegedy's original operator.

    Args:
        transition: Matrix ``P`` of size 2, 4, 8, ...; each row adds up to 1.

    Raises:
        ValueError: If it is not such a matrix.
    """
    chances = np.asarray(transition, dtype=float)
    size = len(chances)
    if chances.shape != (size, size) or size < 2 or size & (size - 1):
        raise ValueError(f"the size must be a power of two, got {chances.shape}")
    if (chances < 0).any() or not np.allclose(chances.sum(axis=1), 1, atol=1e-8):
        raise ValueError("the rows must be chances that add up to 1")
    m = size.bit_length() - 1
    prepare = np.zeros((size**2, size**2))
    for x, row in enumerate(chances):
        block = slice(x * size, (x + 1) * size)
        amplitudes = np.sqrt(row / row.sum())
        prepare[block, block] = preparation_matrix(amplitudes)
    everyone = tuple(range(2 * m))
    second = [
        (name, tuple(q + m for q in qubits), *values)
        for name, qubits, *values in phase_oracle(m, ["0" * m]).gates
    ]
    return Circuit(
        2 * m,
        [
            ("unitary", everyone, prepare),
            *second,
            ("gphase", (), np.pi),
            ("unitary", everyone, prepare),
            *[("swap", (q, q + m)) for q in range(m)],
        ],
    )
