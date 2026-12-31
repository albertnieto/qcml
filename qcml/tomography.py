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

"""Rebuild the state of a circuit from measurements (state tomography).

Own implementation of the standard linear inversion over all Pauli bases; no paper was
read for it.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from qcml.backends import Backend
from qcml.circuits import Circuit
from qcml.measurement import basis_change, signs
from qcml.noise import NoiseModel
from qcml.operators import PauliSum

__all__ = ["fidelity", "state_tomography"]

_MAX_QUBITS = 6


def _physical(rho: np.ndarray) -> np.ndarray:
    """The nearest density matrix: no negative eigenvalues, trace 1.

    Eigenvalues are moved onto the probability simplex (Smolin, Gambetta and
    Smith, 2012).
    """
    values, vectors = np.linalg.eigh((rho + rho.conj().T) / 2)
    ordered = np.sort(values)[::-1]
    excess = (np.cumsum(ordered) - 1) / np.arange(1, len(ordered) + 1)
    shift = excess[np.nonzero(ordered > excess)[0][-1]]
    values = np.clip(values - shift, 0, None)
    return (vectors * values) @ vectors.conj().T


def state_tomography(
    backend: Backend,
    circuit: Circuit,
    params=None,
    shots: int | None = None,
    noise: NoiseModel | None = None,
    seed: int = 0,
) -> np.ndarray:
    """The density matrix of a circuit from measurements in all Pauli bases.

    Measures every qubit in each of the ``3**n`` choices of X, Y, Z, estimates
    all ``4**n`` Pauli words ``P`` and returns ``sum <P> P / 2**n``, made
    physical.

    Args:
        backend: The backend.
        circuit: At most 6 qubits.
        params: One set of parameters.
        shots: Runs per basis; ``None`` uses exact probabilities.
        noise: Errors to add. Readout errors are part of what is measured, and
            so are the errors of the gates that turn the measurement to X or Y.
        seed: Seed of the simulated runs.

    Raises:
        ValueError: With more than 6 qubits, or a bad number of shots.
    """
    n = circuit.n_qubits
    if n > _MAX_QUBITS:
        raise ValueError(f"tomography of {n} qubits is too large (limit {_MAX_QUBITS})")
    if shots is not None and (int(shots) != shots or shots < 1):
        raise ValueError(f"shots must be a positive integer, got {shots!r}")
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for number, basis in enumerate(product("XYZ", repeat=n)):
        rotated = Circuit(n, [*circuit.gates, *basis_change("".join(basis))])
        probs = np.asarray(
            backend.probabilities(rotated, params, noise=noise), dtype=float
        )
        if shots is not None:
            rng = np.random.default_rng([seed, number])
            probs = rng.multinomial(shots, probs / probs.sum()) / shots
        # This basis also gives every word with some of its letters replaced by I.
        for keep in product((False, True), repeat=n):
            word = "".join(b if k else "I" for b, k in zip(basis, keep, strict=True))
            sums[word] = sums.get(word, 0.0) + float(probs @ signs(word))
            counts[word] = counts.get(word, 0) + 1
    terms = [(word, total / counts[word]) for word, total in sums.items()]
    return _physical(PauliSum(terms, n).matrix() / 2**n)


def fidelity(rho, other) -> float:
    """How close two states are: 1 for equal, 0 for completely different.

    ``(tr sqrt(sqrt(rho) sigma sqrt(rho)))**2``; for a state vector ``psi`` this
    is ``<psi| rho |psi>``.

    Args:
        rho: Density matrix.
        other: Density matrix or state vector.
    """
    rho, other = np.asarray(rho), np.asarray(other)
    if other.ndim == 1:
        return float(np.vdot(other, rho @ other).real)
    values, vectors = np.linalg.eigh(rho)
    root = (vectors * np.sqrt(np.clip(values, 0, None))) @ vectors.conj().T
    inner = np.linalg.eigvalsh(root @ other @ root)
    return float(np.sum(np.sqrt(np.clip(inner, 0, None))) ** 2)
