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

"""ADAPT-VQE (Grimsley et al., 2019): build the circuit one operator at a time.

Source: Grimsley et al., arXiv:1812.11173v2, section II, the outline of the algorithm
(Fig. 1). The idea of a pool of Pauli words with an odd number of ``Y`` is from Tang et
al., arXiv:1911.10205v2 ("qubit-ADAPT"). Differs: the default pool here (``Y``, ``XY``,
``ZY`` on any qubits) is own design and not one of the pools of either paper, which use
fermionic excitations (Grimsley) or minimal qubit pools (Tang).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from qcml.algorithms.common import as_backend, as_pauli_sum, best_of
from qcml.backends import Backend
from qcml.circuits import Circuit, Parameter


@dataclass
class AdaptVQEResult:
    """What :func:`adapt_vqe` found.

    Attributes:
        energy: The final ``<psi|H|psi>``.
        params: One angle per added operator.
        circuit: The start circuit and the added rotations, values filled in.
        operators: The Pauli words added, in order.
        energies: Energy before the first and after every added operator.
        gradients: Largest pool gradient seen before each step and at the end.
        converged: Whether that gradient fell below ``gradient_tol``.
    """

    energy: float
    params: np.ndarray
    circuit: Circuit
    operators: list[str]
    energies: np.ndarray
    gradients: np.ndarray
    converged: bool


def qubit_pool(n_qubits: int) -> list[str]:
    """Pauli words for ADAPT-VQE: ``Y`` on one qubit, ``XY`` and ``ZY`` on two.

    Each has an odd number of ``Y``, so it keeps real amplitudes real, which is
    enough for a real Hamiltonian (Tang et al., 2021).
    """

    def word(letters: dict[int, str]) -> str:
        return "".join(letters.get(q, "I") for q in range(n_qubits))

    pool = [word({q: "Y"}) for q in range(n_qubits)]
    for a, b in combinations(range(n_qubits), 2):
        for first, second in (("X", "Y"), ("Y", "X"), ("Z", "Y"), ("Y", "Z")):
            pool.append(word({a: first, b: second}))
    return pool


def _default_pool(hamiltonian) -> list[str]:
    n = hamiltonian.n_qubits
    # A word with an odd number of Y makes the matrix complex.
    if all(word.count("Y") % 2 == 0 for word, _ in hamiltonian):
        return qubit_pool(n)
    return [
        "".join(letters)
        for letters in product("IXYZ", repeat=n)
        if 1 <= n - letters.count("I") <= 2
    ]


def _rotation(word: str, parameter) -> tuple:
    qubits = tuple(q for q, letter in enumerate(word) if letter != "I")
    return ("pauli_rot", qubits, parameter, "".join(word[q] for q in qubits))


def adapt_vqe(
    hamiltonian,
    pool: Sequence[str] | None = None,
    *,
    initial: Circuit | None = None,
    backend: str | Backend = "qcml",
    gradient_tol: float = 1e-3,
    max_operators: int = 30,
    method: str = "L-BFGS-B",
    max_iterations: int = 500,
    tol: float = 1e-10,
) -> AdaptVQEResult:
    """A short circuit for the lowest energy, grown step by step.

    Each step computes, for every word ``P`` of the pool, how fast the energy
    would change if ``exp(-i t P / 2)`` were added at ``t = 0``. The fastest one
    is added, then all angles are optimized again.

    "Converged" means that no word of the pool lowers the energy further from
    the current state. The energy can still be above the lowest one; compare
    with another start circuit (``initial``) or pool.

    Args:
        hamiltonian: A :class:`~qcml.operators.PauliSum` or ``(word,
            coefficient)`` pairs.
        pool: Pauli words to choose from. Default: :func:`qubit_pool`; if the
            Hamiltonian has complex numbers, every word on one or two qubits.
        initial: Circuit without parameters that prepares the start state
            (default: all qubits 0). If every gradient is zero there, the method
            stops at once.
        backend: Name or :class:`~qcml.backends.Backend`.
        gradient_tol: Stop when no pool gradient is larger.
        max_operators: Most operators to add.
        method: Optimizer, see :func:`qcml.optim.minimize`.
        max_iterations: Iteration limit of each optimization.
        tol: Stop an optimization when an iteration improves by less.

    Raises:
        ValueError: If a word or the start circuit does not fit.
    """
    hamiltonian = as_pauli_sum(hamiltonian)
    n = hamiltonian.n_qubits
    pool = _default_pool(hamiltonian) if pool is None else list(pool)
    for word in pool:
        if len(word) != n or set(word) - set("IXYZ") or set(word) <= {"I"}:
            raise ValueError(f"pool word {word!r} does not fit {n} qubits")
    initial = Circuit(n, []) if initial is None else initial
    if initial.n_qubits != n or initial.n_params:
        raise ValueError(f"initial must have {n} qubits and no parameter")
    backend = as_backend(backend)

    operators: list[str] = []
    params = np.zeros(0)
    circuit = initial
    energies = [float(backend.expectation(initial, hamiltonian))]
    gradients = []
    while True:
        bound = circuit.bind(params) if operators else initial
        # For a Pauli rotation: dE/dt = (E(pi/2) - E(-pi/2)) / 2.
        slopes = []
        for word in pool:
            up, down = (
                Circuit(n, [*bound.gates, _rotation(word, angle)])
                for angle in (np.pi / 2, -np.pi / 2)
            )
            difference = backend.expectation(up, hamiltonian) - backend.expectation(
                down, hamiltonian
            )
            slopes.append(float(difference) / 2)
        best = int(np.argmax(np.abs(slopes)))
        gradients.append(abs(slopes[best]))
        converged = gradients[-1] < gradient_tol
        if converged or len(operators) == max_operators:
            break
        operators.append(pool[best])
        rotation = _rotation(pool[best], Parameter(len(params)))
        circuit = Circuit(n, [*circuit.gates, rotation])
        found = best_of(
            circuit,
            backend.expectation_objective(circuit, hamiltonian),
            [np.append(params, 0.0)],
            method,
            max_iterations=max_iterations,
            tol=tol,
        )
        params = found.x
        energies.append(found.value)

    if not converged:
        warnings.warn(
            f"gradient still {gradients[-1]:.2g} after max_operators="
            f"{max_operators} operators",
            ConvergenceWarning,
            stacklevel=2,
        )
    return AdaptVQEResult(
        energies[-1],
        params,
        circuit.bind(params) if operators else initial,
        operators,
        np.array(energies),
        np.array(gradients),
        converged,
    )
