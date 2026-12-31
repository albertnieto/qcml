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

"""Classical shadows: a state described by random measurements (Huang et al., 2020).

A *shot* measures every qubit in a random basis, X, Y or Z. It is recorded per
qubit as ``2 * basis + result`` with basis 0, 1, 2 for X, Y, Z and result 0 for
the eigenvalue +1, 1 for -1. One set of shots can estimate many quantities. The
shadow kernels in :mod:`qcml.kernels` use the same records.

Version read: arXiv:2002.08953v2 (random Pauli measurements). Differs: an estimate is a
plain mean unless ``blocks`` asks for the paper's median of means.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = [
    "classical_shadows",
    "estimate_observable",
    "estimate_pauli",
    "reduced_density_matrix",
]

# rotations that turn a measurement of X, Y or Z into a computational one
_BASIS_CHANGES = np.array(
    [
        np.array([[1, 1], [1, -1]]) / np.sqrt(2),
        np.array([[1, -1j], [1, 1j]]) / np.sqrt(2),
        np.eye(2),
    ]
)


def classical_shadows(states, shots: int, seed=0) -> np.ndarray:
    """Simulate random Pauli measurements of quantum states (Huang et al., 2020).

    For every shot each qubit is measured in a random basis (X, Y or Z). The
    record of bases and results is a *classical shadow*: a small description of
    the state from which many of its properties can be estimated.

    Args:
        states: State vectors, shape ``(n_states, 2**n_qubits)``, qubit 0 the
            most significant bit.
        shots: Number of measurements of each state.
        seed: Seed, or a list with one seed per state.

    Returns:
        ndarray: Integers of shape ``(n_states, shots, n_qubits)``. The value is
        ``2 * basis + result`` with basis 0, 1, 2 for X, Y, Z and result 0 for
        the eigenvalue +1, 1 for -1. These are also the states
        ``|+>, |->, |i>, |-i>, |0>, |1>`` the qubit is left in. Measurements
        from a real device in this form work with :func:`shadow_gram`.

    Raises:
        ValueError: If the states are not normalised vectors of length ``2**n``.
    """
    states = np.atleast_2d(np.asarray(states, dtype=complex))
    n_qubits = states.shape[1].bit_length() - 1
    if states.shape[1] != 2**n_qubits or n_qubits < 1:
        raise ValueError("Each state needs length 2**n_qubits.")
    if not np.allclose(np.linalg.norm(states, axis=1), 1.0, atol=1e-6):
        raise ValueError("The states must have norm 1.")
    if int(shots) != shots or shots < 1:
        raise ValueError(f"shots must be a positive integer, got {shots!r}.")
    shots = int(shots)
    seeds = seed if isinstance(seed, list) else [(seed, i) for i in range(len(states))]
    if len(seeds) != len(states):
        raise ValueError("Pass one seed per state.")
    out = np.empty((len(states), shots, n_qubits), dtype=np.int8)
    index = np.arange(2**n_qubits)
    for row, (state, one_seed) in enumerate(zip(states, seeds, strict=True)):
        rng = np.random.default_rng(one_seed)
        bases = rng.integers(3, size=(shots, n_qubits))
        psi = np.broadcast_to(state, (shots, len(state)))
        for q in range(n_qubits):
            gates = _BASIS_CHANGES[bases[:, q]]
            psi = np.einsum("tab,tibj->tiaj", gates, psi.reshape(shots, 2**q, 2, -1))
            psi = psi.reshape(shots, -1)
        cumulative = np.cumsum(np.abs(psi) ** 2, axis=1)
        draw = rng.random(shots) * cumulative[:, -1]
        outcome = (cumulative <= draw[:, None]).sum(axis=1)
        bits = (index[outcome, None] >> np.arange(n_qubits - 1, -1, -1)) & 1
        out[row] = 2 * bases + bits
    return out


def _records(shadows) -> np.ndarray:
    shadows = np.asarray(shadows)
    if shadows.ndim != 2 or not len(shadows):
        raise ValueError("pass the shots of one state, shape (shots, n_qubits)")
    return shadows


def estimate_pauli(shadows, word: str, blocks: int = 1) -> float:
    """Expectation value of a Pauli word, estimated from shots.

    A shot counts only if it measured every qubit of the word in the right
    basis; it then contributes ``3**w`` times the product of the ``+1``/``-1``
    results, where ``w`` is the number of letters that are not ``I``. The error
    grows with ``3**w``, so this suits words on few qubits.

    Args:
        shadows: Shape ``(shots, n_qubits)``, one state.
        word: One letter per qubit.
        blocks: Split the shots into this many groups and take the median of
            their means, which protects against rare large values.

    Raises:
        ValueError: If the word or ``blocks`` does not fit.
    """
    shadows = _records(shadows)
    shots, n = shadows.shape
    if len(word) != n or set(word) - set("IXYZ"):
        raise ValueError(f"the word {word!r} must have length {n}")
    if not 1 <= blocks <= shots:
        raise ValueError(f"blocks must be between 1 and {shots}, got {blocks}")
    values = np.ones(shots)
    for q, letter in enumerate(word):
        if letter != "I":
            fits = shadows[:, q] // 2 == "XYZ".index(letter)
            values *= 3 * fits * (1 - 2 * (shadows[:, q] % 2))
    return float(np.median([part.mean() for part in np.array_split(values, blocks)]))


def estimate_observable(
    shadows, observable: Sequence[tuple[str, float]], blocks: int = 1
) -> float:
    """``sum_k c_k <P_k>`` estimated from shots; see :func:`estimate_pauli`."""
    return sum(c * estimate_pauli(shadows, word, blocks) for word, c in observable)


def reduced_density_matrix(shadows, qubits: Sequence[int]) -> np.ndarray:
    """The state of a few qubits, estimated from shots.

    The average over shots of the product over ``qubits`` of
    ``3 |s><s| - I``, where ``|s>`` is the state the measurement left. It is an
    estimate: it may have small negative eigenvalues.

    Args:
        shadows: Shape ``(shots, n_qubits)``, one state.
        qubits: Distinct qubits, the first one the most significant.

    Raises:
        ValueError: If a qubit is repeated or missing, or there are more than 8.
    """
    shadows = _records(shadows)
    n = shadows.shape[1]
    if len(set(qubits)) != len(qubits) or any(not 0 <= q < n for q in qubits):
        raise ValueError(f"qubits {list(qubits)} must be distinct and below {n}")
    if len(qubits) > 8:
        raise ValueError("at most 8 qubits: the error grows with every qubit")
    # |s><s| for the six states X+, X-, Y+, Y-, Z+, Z-
    kets = _BASIS_CHANGES.conj().reshape(6, 2)  # the rows are the bras
    single = 3 * np.einsum("si,sj->sij", kets, kets.conj()) - np.eye(2)
    product = np.ones((len(shadows), 1, 1), dtype=complex)
    for q in qubits:
        product = np.einsum("tab,tcd->tacbd", product, single[shadows[:, q]]).reshape(
            len(shadows), 2 * product.shape[1], 2 * product.shape[2]
        )
    return product.mean(axis=0)
