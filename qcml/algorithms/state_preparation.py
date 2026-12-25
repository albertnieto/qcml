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

r"""Circuits that build a chosen state from all zeros.

Every function returns a :class:`~qcml.circuits.Circuit`; qubit 0 is the most
significant bit of the basis state.
"""

from __future__ import annotations

from math import acos, sqrt

import numpy as np

from qcml.circuits import Circuit
from qcml.circuits.decompose import multiplexed

__all__ = [
    "dicke_circuit",
    "ghz_circuit",
    "state_preparation_circuit",
    "uniform_circuit",
    "w_circuit",
]


def ghz_circuit(n_qubits: int) -> Circuit:
    """``(|00...0> + |11...1>) / sqrt(2)`` with one H and a chain of CNOTs."""
    if n_qubits < 1:
        raise ValueError(f"n_qubits must be at least 1, got {n_qubits}")
    chain = [("cx", (q, q + 1)) for q in range(n_qubits - 1)]
    return Circuit(n_qubits, [("h", (0,)), *chain])


def w_circuit(n_qubits: int) -> Circuit:
    """The equal superposition of all states with exactly one 1.

    This is the Dicke state with ``k = 1``, see :func:`dicke_circuit`.
    """
    return dicke_circuit(n_qubits, 1)


def _split_and_shift(m: int, k: int) -> list:
    """``SCS_{m,k}`` of Baertschi and Eidenbenz on the first ``m`` qubits."""
    last = m - 1
    gates = []
    for ell in range(1, k + 1):
        target = m - 1 - ell
        angle = 2 * acos(sqrt(ell / m))
        if ell == 1:
            rotation = ("controlled", (last, target), 1, "ry", angle)
        else:
            rotation = ("controlled", (target + 1, last, target), 2, "ry", angle)
        gates += [("cx", (target, last)), rotation, ("cx", (target, last))]
    return gates


def dicke_circuit(n_qubits: int, k: int) -> Circuit:
    r"""The Dicke state: all states with exactly ``k`` ones, equally weighted.

    Deterministic construction of Baertschi and Eidenbenz (2019,
    arXiv:1904.07358), Lemma 2: ``k`` X gates, then "split and cyclic shift"
    blocks. It uses ``O(k n)`` gates and no extra qubits.

    Args:
        n_qubits: Number of qubits.
        k: Number of ones, from 0 to ``n_qubits``.

    Examples:
        >>> from qcml.algorithms.state_preparation import dicke_circuit
        >>> from qcml.backends import get_backend
        >>> probs = get_backend("pennylane").probabilities(dicke_circuit(3, 2))
        >>> [round(float(p), 3) for p in probs]
        [0.0, 0.0, 0.0, 0.333, 0.0, 0.333, 0.333, 0.0]
    """
    if n_qubits < 1:
        raise ValueError(f"n_qubits must be at least 1, got {n_qubits}")
    if not 0 <= k <= n_qubits:
        raise ValueError(f"k must be from 0 to {n_qubits}, got {k}")
    gates = [("x", (q,)) for q in range(n_qubits - k, n_qubits)]
    if k:
        for m in range(n_qubits, k, -1):
            gates += _split_and_shift(m, k)
        for m in range(k, 1, -1):
            gates += _split_and_shift(m, m - 1)
    return Circuit(n_qubits, gates)


def uniform_circuit(n_states: int, n_qubits: int | None = None) -> Circuit:
    r"""``(|0> + |1> + ... + |M-1>) / sqrt(M)`` for any ``M``.

    Algorithm 1 of Shukla and Vedula (2024, arXiv:2306.11747). For a power of 2
    it is only H gates.

    Args:
        n_states: ``M``, the number of basis states in the superposition.
        n_qubits: Size of the circuit; default is the smallest that holds ``M``.
    """
    if n_states < 1:
        raise ValueError(f"n_states must be at least 1, got {n_states}")
    needed = max(1, (n_states - 1).bit_length())
    n = needed if n_qubits is None else n_qubits
    if n_states > 2**n:
        raise ValueError(f"{n_states} states do not fit on {n} qubits")
    # The paper's q_i is the bit of value 2**i: our qubit n - 1 - i.
    ones = [i for i in range(n_states.bit_length()) if n_states >> i & 1]
    if len(ones) == 1:
        return Circuit(n, [("h", (n - 1 - i,)) for i in range(ones[0])])
    gates = [("x", (n - 1 - i,)) for i in ones[1:]]
    gates += [("h", (n - 1 - i,)) for i in range(ones[0])]
    first = -2 * acos(sqrt(2 ** ones[0] / n_states))
    gates.append(("ry", (n - 1 - ones[1],), first))
    done = 0
    for m in range(len(ones) - 1):
        low, high = n - 1 - ones[m], n - 1 - ones[m + 1]
        if m:
            angle = -2 * acos(sqrt(2 ** ones[m] / (n_states - done)))
            gates += _if_zero(low, high, "ry", angle)
        for i in range(ones[m], ones[m + 1]):
            gates += _if_zero(high, n - 1 - i, "h")
        done += 2 ** ones[m]
    return Circuit(n, gates)


def _if_zero(control: int, target: int, name: str, *values) -> list:
    """``name`` on ``target`` when ``control`` is 0."""
    flip = ("x", (control,))
    return [flip, ("controlled", (control, target), 1, name, *values), flip]


def state_preparation_circuit(vector) -> Circuit:
    r"""Any state, from its ``2**n`` amplitudes.

    Moettoenen et al. (2004, arXiv:quant-ph/0407010): rotations whose angle
    depends on the earlier qubits set the sizes of the amplitudes (Eq. 8), then
    the same kind of ``rz`` rotations sets their phases (Eq. 5). It needs
    ``2**(n+1) - 2n - 2`` CNOT gates for a general complex vector.

    Args:
        vector: ``2**n`` numbers, not all zero; it is scaled to length 1.

    Returns:
        A circuit of ``ry``, ``rz``, ``cx`` and ``gphase``; the global phase is
        exact.
    """
    vector = np.asarray(vector, dtype=complex)
    n = len(vector).bit_length() - 1 if vector.ndim == 1 else 0
    if n < 1 or vector.shape != (2**n,):
        raise ValueError("the vector's length must be a power of 2, at least 2")
    if not np.isfinite(vector).all():
        raise ValueError("the vector must be finite")
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError("the vector is all zeros")
    sizes, phases = np.abs(vector) / norm, np.angle(vector)

    rz_angles = [None] * n
    for level in reversed(range(n)):
        pairs = phases.reshape(-1, 2)
        rz_angles[level] = pairs[:, 1] - pairs[:, 0]
        phases = pairs.mean(axis=1)

    gates = []
    for level in range(n):
        halves = np.linalg.norm(sizes.reshape(2**level, 2, -1), axis=2)
        ry_angles = 2 * np.arctan2(halves[:, 1], halves[:, 0])
        controls = list(range(level))
        ry = multiplexed("ry", ry_angles, controls, level)
        # Mirrored, so that the CNOT next to the ry gates cancels.
        rz = multiplexed("rz", rz_angles[level], controls, level)[::-1]
        if ry and rz and ry[-1] == rz[0]:
            ry, rz = ry[:-1], rz[1:]
        gates += ry + rz
    if abs(phases[0]) > 1e-12:
        gates.append(("gphase", (), float(phases[0])))
    return Circuit(n, gates)
