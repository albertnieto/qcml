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

from __future__ import annotations

import itertools

import numpy as np
import pytest

from qcml.backends import get_backend
from qcml.circuits import Circuit, synthesize

I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])


def matrix_of(circuit: Circuit) -> np.ndarray:
    backend = get_backend("pennylane")
    n = circuit.n_qubits
    columns = []
    for b in range(2**n):
        ones = [("x", (q,)) for q in range(n) if b >> (n - 1 - q) & 1]
        columns.append(np.asarray(backend.state(Circuit(n, [*ones, *circuit.gates]))))
    return np.array(columns).T


def random_unitary(size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(size, size, 2)) @ [1, 1j])
    return q * (np.diag(r) / np.abs(np.diag(r)))


def interaction(a: float, b: float, c: float) -> np.ndarray:
    """``N(a, b, c) = exp(i (a XX + b YY + c ZZ))`` (Vatan and Williams, eq. 1)."""
    hamiltonian = a * np.kron(X, X) + b * np.kron(Y, Y) + c * np.kron(Z, Z)
    values, vectors = np.linalg.eigh(hamiltonian)
    return (vectors * np.exp(1j * values)) @ vectors.conj().T


def dressed(core: np.ndarray, seed: int) -> np.ndarray:
    """``core`` between random one-qubit gates: the same number of CNOTs."""
    a, b, c, d = (random_unitary(2, seed + k) for k in range(4))
    return np.kron(a, b) @ core @ np.kron(c, d)


def check(matrix: np.ndarray, cnots: int) -> None:
    circuit = synthesize(matrix)
    np.testing.assert_allclose(matrix_of(circuit), matrix, atol=1e-8)
    assert sum(gate[0] == "cx" for gate in circuit.gates) == cnots
    rotations = sum(gate[0] in ("rz", "ry") for gate in circuit.gates)
    # 15 for three CNOTs (Vatan and Williams, theorem 5); the two-CNOT circuit
    # has a rotation about x in the middle, which costs one more.
    assert rotations <= (16 if cnots == 2 else 15)


@pytest.mark.parametrize("seed", range(20))
def test_a_random_two_qubit_gate_needs_three_cnots(seed):
    check(random_unitary(4, seed), 3)


CNOT = np.eye(4)[[0, 1, 3, 2]]
SWAP = np.eye(4)[[0, 2, 1, 3]]
CZ = np.diag([1, 1, 1, -1])
ISWAP = np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]])


@pytest.mark.parametrize(
    ("matrix", "cnots"),
    [
        (np.eye(4), 0),
        (1j * np.eye(4), 0),
        (np.kron(X, Z), 0),
        (CNOT, 1),
        (CNOT[::-1], 1),
        (CZ, 1),
        (ISWAP, 2),
        (SWAP, 3),
    ],
    ids=["identity", "phase", "local", "cnot", "cnot-x", "cz", "iswap", "swap"],
)
def test_named_gates_use_as_few_cnots_as_possible(matrix, cnots):
    check(matrix, cnots)


@pytest.mark.parametrize(
    ("coordinates", "cnots"),
    [
        *[((0.0, 0.0, 0.0), 0), ((np.pi / 2, 0.0, -np.pi), 0)],
        *[
            (c, 1)
            for s in (1, -1)
            for c in set(itertools.permutations((s * np.pi / 4, 0.0, 0.0)))
        ],
        *[(c, 2) for c in set(itertools.permutations((0.3, 0.0, 0.0)))],
        *[(c, 2) for c in set(itertools.permutations((0.3, -0.6, 0.0)))],
        ((np.pi / 4, np.pi / 4, 0.0), 2),
        ((0.3, -0.6, np.pi / 2), 2),
        ((np.pi / 4, np.pi / 4, np.pi / 4), 3),
        ((0.3, 0.3, 0.3), 3),
        ((1.9, -2.4, 3.3), 3),
    ],
)
def test_the_interaction_decides_the_number_of_cnots(coordinates, cnots):
    core = interaction(*coordinates)
    check(core, cnots)
    check(dressed(core, 7), cnots)


def test_larger_matrices_use_the_two_qubit_circuit_at_the_bottom():
    matrix = random_unitary(8, 3)
    circuit = synthesize(matrix)
    np.testing.assert_allclose(matrix_of(circuit), matrix, atol=1e-8)
    # four two-qubit blocks of 3 and three multiplexed rotations of 4
    assert sum(gate[0] == "cx" for gate in circuit.gates) == 24
