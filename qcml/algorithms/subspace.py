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

r"""Energy levels from a small subspace.

A few states are chosen with a quantum computer, and the energy operator ``H``
is solved exactly in the space they span, on an ordinary computer.

* Quantum subspace expansion (McClean et al., 2017, arXiv:1603.05681): the
  states are ``O_i |psi>`` for simple operators ``O_i``.
* Quantum Krylov (Stair, Huang and Evangelista, 2019, arXiv:1911.05163): the
  states are ``exp(-i H n dt) |reference>``.
* QSCI (Kanno et al., 2023, arXiv:2302.11320): the states are the bit strings
  seen most often when measuring a trial state.

States are not orthogonal in the first two, so ``H c = E S c`` is solved with
the thresholding of Epperly, Lin and Nakatsukasa (2021, arXiv:2110.07492).

The matrix elements are computed from state vectors. With ``shots``, each
measured number gets the sampling noise it would have on hardware.

Versions read: arXiv:1603.05681v1 (Eqs. 6 and 7), arXiv:1911.05163v1 (Eqs. 6 and 7,
Figure 2), arXiv:2302.11320v1 (Eqs. 2 to 5) and arXiv:2110.07492v2 (Algorithm 1.1).
Differs: matrix elements come from state vectors, with sampling noise added when asked.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
from scipy.linalg import expm

from qcml.algorithms._controlled import controlled
from qcml.algorithms.chemistry import _ladders, _multiply, _product, _words
from qcml.algorithms.common import as_backend, as_pauli_sum
from qcml.algorithms.time_evolution import trotter_circuit
from qcml.backends import Backend
from qcml.circuits import Circuit

__all__ = [
    "QSCIResult",
    "SubspaceResult",
    "excitation_operators",
    "krylov_overlap_circuit",
    "qsci",
    "quantum_krylov",
    "solve_subspace",
    "subspace_expansion",
]


@dataclass
class SubspaceResult:
    """Energies found in a subspace.

    Attributes:
        energies: Lowest first; each is an upper limit of the true level if
            the matrix elements are exact.
        coefficients: One column per energy, over the chosen states.
        hamiltonian: The matrix ``H_ij`` of the states.
        overlap: The matrix ``S_ij``.
    """

    energies: np.ndarray
    coefficients: np.ndarray
    hamiltonian: np.ndarray
    overlap: np.ndarray


def solve_subspace(hamiltonian, overlap, threshold: float = 1e-10) -> SubspaceResult:
    r"""Solve ``H c = E S c`` when the states are nearly dependent.

    Algorithm 1.1 of Epperly et al.: drop the eigenvectors of ``S`` with
    eigenvalue at most ``threshold`` and solve in the rest. Noisy matrices need
    a threshold above the size of the noise.

    Args:
        hamiltonian: ``H``, Hermitian.
        overlap: ``S``, Hermitian.
        threshold: Smallest eigenvalue of ``S`` that is kept.

    Raises:
        ValueError: If nothing is above the threshold.

    Examples:
        >>> from qcml.algorithms import solve_subspace
        >>> same_state_twice = [[1, 1], [1, 1]]
        >>> solve_subspace([[3, 3], [3, 3]], same_state_twice).energies.round(6)
        array([3.])
    """
    h = np.asarray(hamiltonian, dtype=complex)
    s = np.asarray(overlap, dtype=complex)
    values, vectors = np.linalg.eigh(s)
    keep = values > threshold
    if not keep.any():
        raise ValueError(f"no eigenvalue of the overlap is above {threshold}")
    basis = vectors[:, keep] / np.sqrt(values[keep])
    energies, inner = np.linalg.eigh(basis.conj().T @ h @ basis)
    return SubspaceResult(energies, basis @ inner, h, s)


def _apply_word(word: str, state: np.ndarray) -> np.ndarray:
    """The Pauli word applied to a state vector."""
    n = len(word)
    index = np.arange(len(state))
    out = state.astype(complex)
    flip = 0
    for q, letter in enumerate(word):
        bit = (index >> (n - 1 - q)) & 1
        if letter in "YZ":
            out = out * (1 - 2 * bit)
        if letter in "XY":
            flip |= 1 << (n - 1 - q)
        if letter == "Y":
            out = out * 1j
    return out[index ^ flip]


def _sampled(value: float, shots: int | None, rng) -> float:
    """The average of ``shots`` results of +1 or -1 with mean ``value``."""
    if shots is None:
        return value
    return 2 * rng.binomial(shots, np.clip((1 + value) / 2, 0, 1)) / shots - 1


def krylov_overlap_circuit(first: Circuit, second: Circuit) -> Circuit:
    """The circuit of Figure 2 of the quantum Krylov paper.

    ``first`` and ``second`` prepare two states. Qubit 0 is the extra qubit, and
    its ``<X> + i <Y>`` is ``<first|second>``.
    """
    n = first.n_qubits
    if second.n_qubits != n:
        raise ValueError("both circuits need the same number of qubits")

    def shifted(circuit):
        return [(g[0], tuple(q + 1 for q in g[1]), *g[2:]) for g in circuit.gates]

    gates = [
        ("h", (0,)),
        *controlled(shifted(first), (0,)),
        ("x", (0,)),
        *controlled(shifted(second), (0,)),
    ]
    return Circuit(n + 1, gates)


def quantum_krylov(
    hamiltonian,
    references,
    n_steps: int,
    time_step: float,
    *,
    trotter_steps: int | None = None,
    threshold: float | None = None,
    shots: int | None = None,
    seed: int = 0,
    backend: str | Backend = "qcml",
) -> SubspaceResult:
    r"""Energy levels in the space of ``exp(-i H n dt) |phi>``, ``n = 0 .. n_steps``.

    ``S_ab = <psi_a|psi_b>`` and ``H_ab = sum_l h_l <psi_a|V_l|psi_b>``
    (Eqs. 6 and 7), for one or several reference states ``phi``.

    Args:
        hamiltonian: ``H`` as a :class:`~qcml.operators.PauliSum`.
        references: A circuit that prepares a reference state, or a list.
        n_steps: ``s``; each reference gives ``s + 1`` states.
        time_step: ``dt``.
        trotter_steps: ``m`` of Eq. 10, repetitions of the first-order product
            formula for each time. ``None`` evolves exactly.
        threshold: See :func:`solve_subspace`. Default ``1e-10``, or with
            ``shots`` ten times their noise, ``10 / sqrt(shots)``.
        shots: Runs per measured number; ``None`` for exact values.
        seed: Seed of the runs.
        backend: Name or :class:`~qcml.backends.Backend`.
    """
    hamiltonian = as_pauli_sum(hamiltonian)
    if isinstance(references, Circuit):
        references = [references]
    n = hamiltonian.n_qubits
    if not references or any(r.n_qubits != n for r in references):
        raise ValueError(f"need reference circuits on {n} qubits")
    if n_steps < 0 or time_step <= 0:
        raise ValueError("need n_steps >= 0 and time_step > 0")
    backend = as_backend(backend)
    states = []
    step = None
    if trotter_steps is None:
        step = expm(-1j * time_step * hamiltonian.matrix())
    for reference in references:
        state = np.asarray(backend.state(reference))
        for k in range(n_steps + 1):
            if trotter_steps is None:
                states.append(np.linalg.matrix_power(step, k) @ state)
            elif k == 0:
                states.append(state)
            else:
                evolve = trotter_circuit(hamiltonian, k * time_step, trotter_steps)
                circuit = Circuit(n, [*reference.gates, *evolve.gates])
                states.append(np.asarray(backend.state(circuit)))

    rng = np.random.default_rng(seed)
    size = len(states)
    s = np.eye(size, dtype=complex)
    h = np.zeros((size, size), dtype=complex)
    words = [(_word, c) for _word, c in hamiltonian]

    def measured(a, b):
        value = np.vdot(a, b)
        return complex(
            _sampled(value.real, shots, rng), _sampled(value.imag, shots, rng)
        )

    for a in range(size):
        for b in range(a, size):
            if a != b:
                s[a, b] = measured(states[a], states[b])
                s[b, a] = np.conj(s[a, b])
            total = sum(
                c * measured(states[a], _apply_word(word, states[b]))
                for word, c in words
            )
            h[a, b] = total.real if a == b else total
            h[b, a] = np.conj(h[a, b])
    if threshold is None:
        threshold = 1e-10 if shots is None else 10 / np.sqrt(shots)
    return solve_subspace(h, s, threshold)


def excitation_operators(
    n_orbitals: int, mapping: str = "jordan_wigner", level: int = 1
) -> list:
    r"""The operators ``a+_i a_j`` of Eq. 6 of the subspace expansion paper.

    Args:
        n_orbitals: Spin orbitals (qubits).
        mapping: As in :mod:`qcml.algorithms.chemistry`.
        level: 1 for single jumps ("linear response"), 2 to add pairs of jumps
            (Eq. 8), and so on.

    Returns:
        A list of operators, each a list of ``(Pauli word, complex number)``,
        starting with the identity.
    """
    if n_orbitals < 1 or level < 0:
        raise ValueError("need n_orbitals >= 1 and level >= 0")
    ladders = _ladders(n_orbitals, mapping)
    out = [[("I" * n_orbitals, 1 + 0j)]]
    jumps = list(product(range(n_orbitals), repeat=2))
    for size in range(1, level + 1):
        for chosen in combinations(jumps, size):
            factors = [f for i, j in chosen for f in ((i, True), (j, False))]
            words = _words(_product(ladders, factors), n_orbitals)
            terms = [(w, v) for w, v in words.items() if abs(v) > 1e-12]
            if terms:
                out.append(terms)
    return out


def _operator(terms) -> dict:
    """``{(x, z): value}`` of a list of Pauli words, as in the chemistry module."""
    out: dict = {}
    for word, value in terms:
        x = sum(1 << j for j, letter in enumerate(word) if letter in "XY")
        z = sum(1 << j for j, letter in enumerate(word) if letter in "YZ")
        out[x, z] = out.get((x, z), 0) + value * 1j ** (x & z).bit_count()
    return out


def _adjoint(operator: dict) -> dict:
    return {
        (x, z): (-1) ** (x & z).bit_count() * np.conj(v)
        for (x, z), v in operator.items()
    }


def subspace_expansion(
    hamiltonian,
    circuit: Circuit,
    operators,
    params=None,
    *,
    threshold: float | None = None,
    shots: int | None = None,
    seed: int = 0,
    backend: str | Backend = "qcml",
) -> SubspaceResult:
    r"""Ground and excited states around a prepared state.

    ``H_ij = <psi|O_i^+ H O_j|psi>`` and ``S_ij = <psi|O_i^+ O_j|psi>``
    (Eq. 7). The products are written as Pauli words, and each word is measured
    once.

    Args:
        hamiltonian: ``H`` as a :class:`~qcml.operators.PauliSum`.
        circuit: Prepares ``|psi>``, for example a trained VQE ansatz.
        operators: The ``O_i``, each a :class:`~qcml.operators.PauliSum` or a
            list of ``(word, complex number)``, see
            :func:`excitation_operators`.
        params: Values of the circuit's parameters.
        threshold: As in :func:`quantum_krylov`.
        shots: Runs per Pauli word; ``None`` for exact values.
        seed: Seed of the runs.
        backend: Name or :class:`~qcml.backends.Backend`.
    """
    hamiltonian = as_pauli_sum(hamiltonian)
    n = hamiltonian.n_qubits
    if circuit.n_qubits != n:
        raise ValueError(f"the circuit must have {n} qubits")
    kets = [_operator(list(o)) for o in operators]
    if not kets:
        raise ValueError("need at least one operator")
    state = np.asarray(as_backend(backend).state(circuit, params))
    rng = np.random.default_rng(seed)
    measured: dict[str, float] = {}

    def average(operator: dict) -> complex:
        total = 0j
        for word, value in _words(operator, n).items():
            if abs(value) < 1e-12:
                continue
            if word not in measured:
                exact = np.vdot(state, _apply_word(word, state)).real
                trivial = word == "I" * n
                measured[word] = 1.0 if trivial else _sampled(exact, shots, rng)
            total += value * measured[word]
        return total

    energy = _operator(list(hamiltonian))
    size = len(kets)
    s = np.zeros((size, size), dtype=complex)
    h = np.zeros((size, size), dtype=complex)
    for i in range(size):
        bra = _adjoint(kets[i])
        left = _multiply(bra, energy)
        for j in range(i, size):
            s[i, j] = average(_multiply(bra, kets[j]))
            h[i, j] = average(_multiply(left, kets[j]))
            if i == j:
                s[i, i], h[i, i] = s[i, i].real, h[i, i].real
            s[j, i], h[j, i] = np.conj(s[i, j]), np.conj(h[i, j])
    if threshold is None:
        threshold = 1e-10 if shots is None else 10 / np.sqrt(shots)
    return solve_subspace(h, s, threshold)


@dataclass
class QSCIResult:
    """What :func:`qsci` found.

    Attributes:
        energy: Lowest energy in the subspace, never below the true one.
        coefficients: Amplitude of each bit string in ``configurations``.
        configurations: The chosen basis states, as integers (qubit 0 is the
            most significant bit), most frequent first.
    """

    energy: float
    coefficients: np.ndarray
    configurations: np.ndarray


def _subspace_matrix(hamiltonian, states: np.ndarray) -> np.ndarray:
    """``<x|H|y>`` (Eq. 4), from the words: ``P|y>`` is one basis state."""
    n = hamiltonian.n_qubits
    position = {int(x): i for i, x in enumerate(states)}
    out = np.zeros((len(states), len(states)), dtype=complex)
    for word, c in hamiltonian:
        flip = sum(1 << (n - 1 - q) for q, a in enumerate(word) if a in "XY")
        sign = sum(1 << (n - 1 - q) for q, a in enumerate(word) if a in "YZ")
        phase = c * 1j ** word.count("Y")
        for column, y in enumerate(states):
            row = position.get(int(y) ^ flip)
            if row is not None:
                out[row, column] += phase * (-1) ** (int(y) & sign).bit_count()
    return out


def qsci(
    hamiltonian,
    circuit: Circuit,
    n_configurations: int,
    params=None,
    *,
    shots: int | None = None,
    n_electrons: int | None = None,
    spin: float | None = None,
    seed: int = 0,
    backend: str | Backend = "qcml",
) -> QSCIResult:
    r"""Quantum-selected configuration interaction.

    Measure the trial state, keep the ``R`` most frequent bit strings and solve
    ``H`` among them (Eqs. 2 to 5).

    Args:
        hamiltonian: ``H`` as a :class:`~qcml.operators.PauliSum`.
        circuit: Prepares the trial state.
        n_configurations: ``R``; fewer are used if fewer were seen.
        params: Values of the circuit's parameters.
        shots: Measurements; ``None`` takes the ``R`` most likely bit strings
            (the paper's "idealized sampling").
        n_electrons: Discard bit strings with another number of ones
            (Jordan-Wigner only).
        spin: Discard bit strings with another ``S_z`` (Jordan-Wigner, even
            qubits spin up, odd qubits spin down).
        seed: Seed of the measurements.
        backend: Name or :class:`~qcml.backends.Backend`.

    Raises:
        ValueError: If no bit string is left.
    """
    hamiltonian = as_pauli_sum(hamiltonian)
    n = hamiltonian.n_qubits
    if circuit.n_qubits != n:
        raise ValueError(f"the circuit must have {n} qubits")
    if n_configurations < 1:
        raise ValueError("n_configurations must be at least 1")
    probs = np.asarray(as_backend(backend).probabilities(circuit, params), dtype=float)
    probs = probs / probs.sum()
    if shots is not None:
        probs = np.random.default_rng(seed).multinomial(shots, probs) / shots
    allowed = probs > 1e-12
    index = np.arange(2**n)
    bits = (index[:, None] >> np.arange(n - 1, -1, -1)) & 1
    if n_electrons is not None:
        allowed &= bits.sum(axis=1) == n_electrons
    if spin is not None:
        allowed &= (bits[:, ::2].sum(axis=1) - bits[:, 1::2].sum(axis=1)) / 2 == spin
    if not allowed.any():
        raise ValueError("no measured bit string has this number of electrons or spin")
    order = np.argsort(-probs, kind="stable")
    chosen = order[allowed[order]][:n_configurations]
    values, vectors = np.linalg.eigh(_subspace_matrix(hamiltonian, chosen))
    return QSCIResult(float(values[0]), vectors[:, 0], chosen)
