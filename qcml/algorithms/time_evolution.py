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

"""Circuits for ``exp(-i H t)``: product formulas and qDRIFT.

Sources: the product formulas are Eqs. (13) and (14) of Childs et al., arXiv:1912.08854v3,
followed exactly (Suzuki's recursion). qDRIFT is the pseudocode of Fig. 1 of Campbell,
arXiv:1811.08017v2, followed exactly, except that the number of steps is given by the
caller and not computed from a target error.
"""

from __future__ import annotations

import numpy as np

from qcml.algorithms.common import as_pauli_sum
from qcml.circuits import Circuit


def _rotation(word: str, angle: float) -> tuple:
    """``exp(-i angle P / 2)`` for the Pauli word ``P``, on its own qubits."""
    qubits = tuple(q for q, letter in enumerate(word) if letter != "I")
    if not qubits:
        return ("gphase", (), -angle / 2)
    return ("pauli_rot", qubits, angle, "".join(word[q] for q in qubits))


def _product(terms, time: float, order: int) -> list[tuple]:
    if order == 1:
        return [_rotation(word, 2 * c * time) for word, c in terms]
    if order == 2:
        half = _product(terms, time / 2, 1)
        return half + half[::-1]
    # Suzuki 1991: order 2k from five copies of order 2k - 2.
    p = 1 / (4 - 4 ** (1 / (order - 1)))
    outer = _product(terms, p * time, order - 2) * 2
    middle = _product(terms, (1 - 4 * p) * time, order - 2)
    return outer + middle + outer


def trotter_circuit(
    hamiltonian, time: float, steps: int = 1, order: int = 1
) -> Circuit:
    """A product formula for ``exp(-i H t)`` (Trotter; Suzuki 1991).

    For ``H = sum_k c_k P_k``, one step of order 1 is
    ``prod_k exp(-i c_k P_k t / steps)``. Order 2 runs the terms forwards and
    then backwards with half the time each, and higher even orders are built
    from order 2. The error shrinks like ``t^(order+1) / steps^order``; it is
    zero if all words commute.

    Args:
        hamiltonian: A :class:`~qcml.operators.PauliSum` or ``(word,
            coefficient)`` pairs.
        time: The time ``t``; negative runs backwards.
        steps: Number of steps.
        order: 1, or an even number. Each step of order ``2k`` has
            ``2 * 5**(k - 1)`` rotations per term.

    Raises:
        ValueError: For a step count below 1 or another order.

    Example:
        >>> from qcml.algorithms import trotter_circuit
        >>> from qcml.backends import get_backend
        >>> circuit = trotter_circuit([("X", 1.0)], time=0.5)
        >>> get_backend().probabilities(circuit).round(4).tolist()
        [0.7702, 0.2298]
    """
    if int(steps) != steps or steps < 1:
        raise ValueError(f"steps must be a positive integer, got {steps!r}")
    if order != 1 and (order < 2 or order % 2):
        raise ValueError(f"order must be 1 or an even number, got {order!r}")
    hamiltonian = as_pauli_sum(hamiltonian)
    step = _product(hamiltonian.terms, time / steps, int(order))
    return Circuit(hamiltonian.n_qubits, step * int(steps))


def qdrift_circuit(hamiltonian, time: float, n_samples: int, seed: int = 0) -> Circuit:
    """A random circuit for ``exp(-i H t)``: qDRIFT (Campbell, 2019).

    Each of the ``n_samples`` steps picks the term ``k`` with chance
    ``|c_k| / lambda``, where ``lambda = sum_k |c_k|``, and applies
    ``exp(-i sign(c_k) P_k lambda t / n_samples)``. Averaged over the random
    choices, the error is about ``2 (lambda t)^2 / n_samples``. The number of
    gates depends on ``lambda``, not on the number of terms.

    One circuit is one random choice: average the results of several seeds.

    Args:
        hamiltonian: A :class:`~qcml.operators.PauliSum` or ``(word,
            coefficient)`` pairs.
        time: The time ``t``.
        n_samples: Number of random rotations.
        seed: Seed of the choices.

    Raises:
        ValueError: If ``n_samples`` is below 1.
    """
    if int(n_samples) != n_samples or n_samples < 1:
        raise ValueError(f"n_samples must be a positive integer, got {n_samples!r}")
    hamiltonian = as_pauli_sum(hamiltonian)
    n = hamiltonian.n_qubits
    # The all-I term is a global phase: applied exactly, never drawn.
    gates = [_rotation(w, 2 * c * time) for w, c in hamiltonian if set(w) == {"I"}]
    terms = [(w, c) for w, c in hamiltonian if set(w) != {"I"}]
    if terms:
        weights = np.abs([c for _, c in terms])
        total = weights.sum()
        rng = np.random.default_rng(seed)
        picks = rng.choice(len(terms), size=int(n_samples), p=weights / total)
        angle = 2 * total * time / n_samples
        gates += [
            _rotation(terms[k][0], float(np.sign(terms[k][1]) * angle)) for k in picks
        ]
    return Circuit(n, gates)
