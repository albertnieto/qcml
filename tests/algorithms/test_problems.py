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

"""PauliSum and the problem builders, checked against hand-written matrices."""

import itertools

import numpy as np
import pytest

from qcml.operators import PauliSum
from qcml.problems import (
    heisenberg,
    independent_set,
    ising,
    maxcut,
    qubo,
    transverse_field_ising,
)

I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])


def kron(*matrices):
    out = np.eye(1)
    for m in matrices:
        out = np.kron(out, m)
    return out


def test_pauli_sum_combines_terms_and_builds_the_matrix():
    total = PauliSum([("XI", 1.0), ("ZZ", 0.5), ("XI", 2.0), ("YY", 0.0)])
    assert total.terms == (("XI", 3.0), ("ZZ", 0.5))
    np.testing.assert_allclose(total.matrix(), 3 * kron(X, I) + 0.5 * kron(Z, Z))
    np.testing.assert_allclose(
        total.eigenvalues(), np.linalg.eigvalsh(total.matrix()), atol=1e-12
    )
    assert total.ground_energy() == pytest.approx(total.eigenvalues()[0])
    assert (2 * total - total).terms == total.terms
    assert len((total - total).terms) == 0
    assert (total - total).n_qubits == 2


@pytest.mark.parametrize(
    ("terms", "message"),
    [
        ([("XQ", 1.0)], "letters"),
        ([("X", 1.0), ("XX", 1.0)], "length"),
        ([("X", 1j)], "real"),
        ([], "n_qubits"),
    ],
)
def test_pauli_sum_rejects(terms, message):
    with pytest.raises(ValueError, match=message):
        PauliSum(terms)


def test_spin_models():
    np.testing.assert_allclose(
        transverse_field_ising(2, coupling=1.5, field=0.5).matrix(),
        -1.5 * kron(Z, Z) - 0.5 * (kron(X, I) + kron(I, X)),
    )
    ring = transverse_field_ising(3, periodic=True)
    assert dict(ring.terms)["ZIZ"] == -1.0
    np.testing.assert_allclose(
        heisenberg(2, jx=1, jy=2, jz=3, field=0.5).matrix(),
        kron(X, X) + 2 * kron(Y, Y) + 3 * kron(Z, Z) + 0.5 * (kron(Z, I) + kron(I, Z)),
    )
    with pytest.raises(ValueError, match="periodic"):
        transverse_field_ising(2, periodic=True)


def bits_of(n):
    return list(itertools.product((0, 1), repeat=n))


def test_maxcut_energy_is_minus_the_cut_weight():
    edges = [(0, 1), (1, 2, 2.0), (0, 2)]
    energies = maxcut(edges).diagonal()
    for i, bits in enumerate(bits_of(3)):
        cut = sum(
            (e[2] if len(e) == 3 else 1.0) for e in edges if bits[e[0]] != bits[e[1]]
        )
        assert energies[i] == pytest.approx(-cut)


def test_qubo_ising_and_independent_set():
    Q = np.array([[1.0, -2.0, 0.0], [0.5, -1.0, 3.0], [0.0, 0.0, 2.0]])
    for i, bits in enumerate(bits_of(3)):
        x = np.array(bits)
        assert qubo(Q).diagonal()[i] == pytest.approx(x @ Q @ x)
    h, couplings = [0.5, -1.0], {(0, 1): 2.0}
    np.testing.assert_allclose(
        ising(h, couplings, constant=3.0).matrix(),
        0.5 * kron(Z, I) - kron(I, Z) + 2 * kron(Z, Z) + 3 * np.eye(4),
    )
    path = independent_set([(0, 1), (1, 2)])
    assert bits_of(3)[int(np.argmin(path.diagonal()))] == (1, 0, 1)
    assert path.ground_energy() == pytest.approx(-2)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: maxcut([(0, 0)]), "does not fit"),
        (lambda: maxcut([(0, 3)], n_nodes=2), "does not fit"),
        (lambda: qubo(np.zeros((2, 3))), "square"),
        (lambda: ising([1.0], {(0, 1): 1.0}), "does not fit"),
    ],
)
def test_problem_mistakes(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_diagonal_needs_only_z_and_i():
    with pytest.raises(ValueError, match="only I and Z"):
        PauliSum([("X", 1.0)]).diagonal()
