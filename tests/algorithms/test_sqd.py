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


"""Sample-based quantum diagonalization, against the paper and exact answers."""

import numpy as np
import pytest

from qcml.algorithms import (
    hydrogen_integrals,
    molecular_hamiltonian,
    recover_configurations,
    sqd,
)
from qcml.algorithms.sqd import _flip_weight, _Projected, _reachable
from qcml.algorithms.state_preparation import state_preparation_circuit
from qcml.backends import get_backend


@pytest.fixture(scope="module")
def h4():
    mol = hydrogen_integrals([(0, 0, 1.8 * k) for k in range(4)])
    operator = molecular_hamiltonian(mol.one_body, mol.two_body, mol.nuclear_repulsion)
    return mol, operator.matrix().real


def every_bit_string(n):
    return (np.arange(2**n)[:, None] >> np.arange(n - 1, -1, -1)) & 1


def with_electrons(n_orbitals, n_up, n_down):
    bits = every_bit_string(2 * n_orbitals)
    up, down = bits[:, ::2].sum(axis=1), bits[:, 1::2].sum(axis=1)
    return np.flatnonzero((up == n_up) & (down == n_down))


def sector(matrix, n_up, n_down):
    keep = with_electrons(int(np.log2(len(matrix))) // 2, n_up, n_down)
    return np.linalg.eigh(matrix[np.ix_(keep, keep)]), keep


def solve(mol, samples, n_up=2, n_down=2, **options):
    return sqd(
        mol.one_body,
        mol.two_body,
        samples,
        n_up,
        n_down,
        mol.nuclear_repulsion,
        **options,
    )


def ground_state_samples(matrix, shots, signal=1.0, seed=0):
    """Measurements of the ground state after ``signal P + (1 - signal) / 2^n``."""
    (_, vectors), keep = sector(matrix, 2, 2)
    probs = np.zeros(len(matrix))
    probs[keep] = vectors[:, 0] ** 2
    probs = signal * probs + (1 - signal) / len(probs)
    index = np.random.default_rng(seed).choice(len(probs), shots, p=probs)
    return every_bit_string(8)[index]


def test_flip_weight_is_equation_18():
    delta = 0.01
    for h in (0.2, 0.5, 0.8):
        assert _flip_weight(np.array(0.0), h) == 0
        assert _flip_weight(np.array(h), h) == pytest.approx(delta)
        assert _flip_weight(np.array(1.0), h) == pytest.approx(1)
        y = h / 2
        assert _flip_weight(np.array(y), h) == pytest.approx(delta * y / h)
        y = (1 + h) / 2
        assert _flip_weight(np.array(y), h) == pytest.approx(delta + (1 - delta) / 2)


def test_repair_changes_only_wrong_results_and_only_as_much_as_needed():
    bits = np.random.default_rng(0).integers(0, 2, size=(500, 10))
    filling = np.random.default_rng(1).uniform(size=(2, 5))
    fixed = recover_configurations(bits, filling, 3, 1, seed=2)
    for spin, electrons in ((0, 3), (1, 1)):
        before, after = bits[:, spin::2], fixed[:, spin::2]
        assert (after.sum(axis=1) == electrons).all()
        missing = np.abs(before.sum(axis=1) - electrons)
        np.testing.assert_array_equal((before != after).sum(axis=1), missing)


@pytest.mark.parametrize("row", [[1, 1, 1, 1, 0], [1, 0, 0, 0, 0]])
def test_repair_draws_one_by_one_without_replacement(row):
    """Frequency of every outcome against the exact sequential probabilities."""
    electrons, row = 2 if sum(row) == 4 else 3, np.array(row)
    filling = np.array([0.9, 0.7, 0.2, 0.6, 0.45])
    weight = _flip_weight(np.abs(row - filling), electrons / 5)
    options = np.flatnonzero(row == (sum(row) > electrons))
    expected = {}
    for a in options:
        for b in options[options != a]:
            rest = weight[options].sum()
            chance = weight[a] / rest * weight[b] / (rest - weight[a])
            pair = tuple(sorted((int(a), int(b))))
            expected[pair] = expected.get(pair, 0) + chance
    shots = 40_000
    samples = np.zeros((shots, 10), dtype=int)
    samples[:, ::2] = row
    fixed = recover_configurations(samples, [filling, filling], electrons, 0)[:, ::2]
    for pair, chance in expected.items():
        changed = (fixed != row)[:, list(pair)].all(axis=1).mean()
        assert changed == pytest.approx(chance, abs=5 * 0.5 / np.sqrt(shots))


@pytest.mark.parametrize("electrons", [(2, 2), (3, 1), (1, 2), (0, 2), (4, 1), (1, 0)])
def test_projection_matches_the_qubit_operator(h4, electrons):
    """Every eigenvalue in the full space of each number of electrons."""
    mol, matrix = h4
    keep = with_electrons(4, *electrons)
    bits = every_bit_string(8)[keep]
    up, down = np.unique(bits[:, ::2], axis=0), np.unique(bits[:, 1::2], axis=0)
    problem = _Projected(mol.one_body, mol.two_body, up, down)
    size = len(up) * len(down)
    full = np.stack(
        [problem.energy(e.reshape(len(up), len(down))).ravel() for e in np.eye(size)]
    )
    np.testing.assert_allclose(full, full.T, atol=1e-12)
    exact = np.linalg.eigvalsh(matrix[np.ix_(keep, keep)])
    np.testing.assert_allclose(
        np.linalg.eigvalsh(full) + mol.nuclear_repulsion, exact, atol=1e-10
    )


def test_subspace_energy_matches_the_projected_matrix(h4):
    """A subspace of some patterns only, against P H P from the qubit operator."""
    mol, matrix = h4
    samples = ground_state_samples(matrix, 6, seed=3)
    result = solve(mol, samples, iterations=1)
    index = [
        int("".join(str(x) for pair in zip(u, d, strict=True) for x in pair), 2)
        for u in result.up
        for d in result.down
    ]
    assert len(index) < 36
    values = np.linalg.eigvalsh(matrix[np.ix_(index, index)])
    assert result.energy == pytest.approx(values[0], abs=1e-10)


def test_all_configurations_give_the_exact_answer(h4):
    mol, matrix = h4
    (values, vectors), keep = sector(matrix, 2, 2)
    bits = every_bit_string(8)[keep]
    result = solve(mol, bits, iterations=2, variance=True)
    assert result.energy == pytest.approx(values[0], abs=1e-10)
    assert result.variance == pytest.approx(0, abs=1e-12)
    assert result.spin_squared == pytest.approx(0, abs=1e-10)
    filling = (vectors[:, 0] ** 2 @ bits).reshape(4, 2).T
    np.testing.assert_allclose(result.occupancies, filling, atol=1e-10)


def test_iterative_solver_matches_exact_diagonalization():
    """Six atoms: 400 pairs of patterns, above the size solved in one go."""
    mol = hydrogen_integrals([(0, 0, 1.8 * k) for k in range(6)])
    patterns = np.unique(
        every_bit_string(6)[every_bit_string(6).sum(axis=1) == 3], axis=0
    )
    samples = np.empty((20, 12), dtype=int)
    samples[:, ::2] = samples[:, 1::2] = patterns
    result = solve(mol, samples, 3, 3, iterations=1)
    problem = _Projected(mol.one_body, mol.two_body, patterns, patterns)
    full = np.stack([problem.energy(e.reshape(20, 20)).ravel() for e in np.eye(400)])
    exact = np.linalg.eigvalsh(full)[0] + mol.nuclear_repulsion
    assert result.energy == pytest.approx(exact, abs=1e-9)


def test_variance_matches_the_qubit_operator(h4):
    mol, matrix = h4
    result = solve(
        mol, ground_state_samples(matrix, 6, seed=3), iterations=1, variance=True
    )
    # Rebuild the state on the qubits, with the sign of reordering up and down.
    state = np.zeros(256)
    for a, u in enumerate(result.up):
        for b, d in enumerate(result.down):
            swaps = sum(u[p + 1 :].sum() for p in np.flatnonzero(d))
            word = np.stack([u, d], axis=1).ravel()
            index = int("".join(map(str, word)), 2)
            state[index] = result.coefficients[a, b] * (-1) ** swaps
    energy = state @ matrix @ state
    assert energy == pytest.approx(result.energy, abs=1e-10)
    exact = state @ matrix @ matrix @ state - energy**2
    assert result.variance == pytest.approx(exact, abs=1e-10)
    assert exact > 1e-6


def test_reachable_patterns():
    start = np.array([[1, 1, 1, 0, 0, 0]])
    found = _reachable(start)
    assert len(found) == 19  # of 20: only 000111 is three jumps away


def test_spin_penalty_selects_the_triplet(h4):
    mol, matrix = h4
    (values, vectors), keep = sector(matrix, 2, 2)
    bits = every_bit_string(8)[keep]
    triplet = solve(mol, bits, iterations=1, spin=1, spin_penalty=5.0)
    assert triplet.spin_squared == pytest.approx(2, abs=1e-8)
    # The lowest triplet also exists with three up and one down.
    (other, _), _ = sector(matrix, 3, 1)
    assert triplet.energy == pytest.approx(other[0], abs=1e-8)
    singlet = solve(mol, bits, iterations=1, spin=0)
    assert singlet.energy == pytest.approx(values[0], abs=1e-10)


def test_repair_beats_throwing_noisy_results_away(h4):
    """The point of the paper (Fig. 2), with its noise ``a P + (1 - a) / 2^n``."""
    mol, matrix = h4
    (values, _), _ = sector(matrix, 2, 2)
    repaired, thrown = [], []
    for seed in range(8):
        samples = ground_state_samples(matrix, 40, signal=0.2, seed=seed)
        options = {"samples_per_batch": 3, "n_batches": 5, "seed": seed}
        thrown.append(solve(mol, samples, iterations=1, **options).energy)
        result = solve(mol, samples, iterations=5, **options)
        repaired.append(result.energy)
        assert len(result.history) == 5
        assert min(result.history) == result.energy
    assert min(repaired + thrown) >= values[0] - 1e-10
    assert np.mean(repaired) - values[0] < 0.5 * (np.mean(thrown) - values[0])


def test_samples_of_a_backend_and_seeds(h4):
    mol, matrix = h4
    (values, vectors), keep = sector(matrix, 2, 2)
    state = np.zeros(256)
    state[keep] = vectors[:, 0]
    circuit = state_preparation_circuit(state)
    samples = get_backend("pennylane").sample(circuit, shots=2000, seed=0)
    first = solve(mol, samples, samples_per_batch=4, n_batches=3, seed=1)
    again = solve(mol, samples, samples_per_batch=4, n_batches=3, seed=1)
    assert first.energy == again.energy
    assert first.history == again.history
    assert solve(mol, samples).energy == pytest.approx(values[0], abs=1e-3)


def test_first_guess_of_the_filling_replaces_missing_results(h4):
    mol, _ = h4
    bad = np.array([[1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 1, 0, 0]])
    with pytest.raises(ValueError, match="no sample has"):
        solve(mol, bad)
    guess = [[1, 1, 0, 0], [1, 1, 0, 0]]
    result = solve(mol, bad, occupancies=guess)
    assert result.energy <= mol.hartree_fock_energy + 1e-10


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"samples": np.zeros((3, 7))}, "samples must be bits"),
        ({"samples": np.full((3, 8), 2)}, "samples must be bits"),
        ({"samples": np.zeros((3, 6))}, "need integrals"),
        ({"n_up": 5}, "cannot put"),
        ({"iterations": 0}, "at least 1"),
        ({"samples_per_batch": 0}, "at least 1"),
        ({"occupancies": np.zeros((4, 2))}, "shape"),
    ],
)
def test_wrong_input(h4, change, message):
    arguments = {"samples": np.array([[1, 1, 1, 1, 0, 0, 0, 0]]), **change}
    with pytest.raises(ValueError, match=message):
        solve(h4[0], **arguments)


def test_against_pyscf_with_a_molecule_of_unlike_spins():
    """Open-shell O2 (triplet) in 6 orbitals, 5 up and 3 down."""
    pytest.importorskip("pyscf")
    from pyscf import fci

    from qcml.algorithms.integrals import molecule_integrals

    mol = molecule_integrals(
        [("O", (0, 0, 0)), ("O", (0, 0, 2.3))],
        basis="sto-3g",
        active_electrons=8,
        active_orbitals=6,
    )
    ups = [p for p in every_bit_string(6) if p.sum() == 5]
    downs = [p for p in every_bit_string(6) if p.sum() == 3]
    samples = np.array([np.stack([u, d], axis=1).ravel() for u in ups for d in downs])
    result = solve(mol, samples, 5, 3, iterations=1)
    exact, _ = fci.direct_spin1.kernel(
        mol.one_body, mol.two_body, 6, (5, 3), ecore=mol.nuclear_repulsion, tol=1e-12
    )
    assert result.energy == pytest.approx(exact, abs=1e-8)
    assert result.spin_squared == pytest.approx(2, abs=1e-6)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"one_body": np.triu(np.ones((2, 2)))}, "one_body must be symmetric"),
        ({"two_body": np.arange(16.0).reshape(2, 2, 2, 2)}, "two_body must"),
        ({"one_body": np.full((2, 2), np.nan)}, "one_body must be finite"),
        ({"two_body": np.full((2, 2, 2, 2), np.inf)}, "two_body must be finite"),
        ({"constant": np.nan}, "constant must be finite"),
        ({"spin": -1}, "spin"),
        ({"spin": 0.3}, "spin"),
        ({"spin": np.nan}, "spin"),
        ({"spin_penalty": -1}, "spin_penalty"),
        ({"spin_penalty": np.nan}, "spin_penalty"),
        ({"n_up": 1.5}, "n_up"),
        ({"n_down": -1}, "n_down"),
        ({"iterations": 1.5}, "iterations"),
        ({"occupancies": np.full((2, 2), np.nan)}, "occupancies"),
    ],
)
def test_bad_input_is_refused(change, message):
    """Issue #41."""
    call = {
        "one_body": np.eye(2),
        "two_body": np.zeros((2, 2, 2, 2)),
        "samples": [[1, 1, 0, 0]],
        "n_up": 1,
        "n_down": 1,
    } | change
    with pytest.raises(ValueError, match=message):
        sqd(**call)
