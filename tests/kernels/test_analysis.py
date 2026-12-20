"""Tests for kernel comparison tools (Huang et al., 2021; Cristianini et al., 2001)."""

import numpy as np
import pytest

from qcml.kernels import (
    effective_dimension,
    geometric_difference,
    kernel_target_alignment,
    model_complexity,
    normalize_trace,
    rbf_kernel,
)


def _gram(n=12, gamma=0.5, seed=0):
    X = np.random.default_rng(seed).normal(size=(n, 3))
    return np.array([[rbf_kernel(a, b, gamma=gamma) for b in X] for a in X])


def test_alignment_is_one_for_the_label_kernel_and_minus_one_for_its_opposite():
    y = np.array([1.0, 1.0, -1.0, -1.0, 1.0])
    assert kernel_target_alignment(np.outer(y, y), y) == pytest.approx(1.0)
    assert kernel_target_alignment(-np.outer(y, y), y) == pytest.approx(-1.0)


def test_alignment_formula_by_hand():
    K = np.array([[1.0, 0.5], [0.5, 1.0]])
    y = np.array([1.0, -1.0])
    # y^T K y = 1 - 0.5 - 0.5 + 1 = 1; ||K||_F = sqrt(2.5); ||y||^2 = 2
    assert kernel_target_alignment(K, y) == pytest.approx(1 / (np.sqrt(2.5) * 2))


def test_centered_alignment_ignores_a_constant_shift_of_the_kernel():
    K = _gram()
    y = np.sign(np.random.default_rng(1).normal(size=len(K)))
    assert kernel_target_alignment(K + 5.0, y, centered=True) == pytest.approx(
        kernel_target_alignment(K, y, centered=True)
    )


def test_model_complexity_matches_the_direct_formula():
    K = normalize_trace(_gram())
    y = np.random.default_rng(2).normal(size=len(K))
    assert model_complexity(K, y) == pytest.approx(y @ np.linalg.solve(K, y))
    lam = 0.3
    inv = np.linalg.inv(K + lam * np.eye(len(K)))
    assert model_complexity(K, y, regularization=lam) == pytest.approx(
        y @ inv @ K @ inv @ y
    )


def test_model_complexity_of_the_identity_kernel_is_the_squared_norm_of_y():
    y = np.array([1.0, -2.0, 3.0])
    assert model_complexity(np.eye(3), y) == pytest.approx(14.0)


def test_model_complexity_is_the_squared_norm_of_the_trained_weights():
    """Kernel ridge regression: w = sum_i alpha_i phi(x_i), ||w||^2 = alpha^T K alpha."""
    K = normalize_trace(_gram())
    y = np.random.default_rng(3).normal(size=len(K))
    lam = 0.1
    alpha = np.linalg.solve(K + lam * np.eye(len(K)), y)
    assert model_complexity(K, y, regularization=lam) == pytest.approx(
        alpha @ K @ alpha
    )


def test_geometric_difference_of_a_kernel_with_itself_is_one():
    K = _gram()
    assert geometric_difference(K, K) == pytest.approx(1.0)


def test_geometric_difference_of_diagonal_kernels_by_hand():
    K1 = np.diag([1.0, 3.0])  # trace 4 -> normalised to trace 2: diag(0.5, 1.5)
    K2 = np.eye(2)
    # sqrt(K2) K1^-1 sqrt(K2) = diag(2, 2/3), largest eigenvalue 2 -> g = sqrt(2)
    assert geometric_difference(K1, K2) == pytest.approx(np.sqrt(2.0))


@pytest.mark.parametrize("seed", range(5))
def test_the_complexity_bound_of_the_paper_holds(seed):
    """s(K1) <= g(K1 || K2)^2 * s(K2) for any labels y (Huang et al., Eq. 5-6)."""
    K1 = normalize_trace(_gram(gamma=2.0, seed=seed))
    K2 = normalize_trace(_gram(gamma=0.2, seed=seed) + 0.1 * np.eye(12))
    g = geometric_difference(K1, K2)
    for trial in range(10):
        y = np.random.default_rng(100 * seed + trial).normal(size=12)
        s1 = model_complexity(K1, y)
        s2 = model_complexity(K2, y)
        assert s1 <= g**2 * s2 * (1 + 1e-9)


def test_the_bound_is_reached_by_the_constructed_labels():
    """Appendix G: y = sqrt(K2) v with v the top eigenvector gives s(K1) = g^2 s(K2)."""
    K1 = normalize_trace(_gram(gamma=2.0, seed=7))
    K2 = normalize_trace(_gram(gamma=0.2, seed=7) + 0.1 * np.eye(12))
    w, U = np.linalg.eigh(K2)
    root2 = (U * np.sqrt(w)) @ U.T
    middle = root2 @ np.linalg.inv(K1) @ root2
    values, vectors = np.linalg.eigh((middle + middle.T) / 2)
    y = root2 @ vectors[:, -1]
    g = geometric_difference(K1, K2)
    assert model_complexity(K2, y) == pytest.approx(1.0)
    assert model_complexity(K1, y) == pytest.approx(g**2, rel=1e-6)


def test_regularisation_makes_singular_kernels_usable_and_shrinks_g():
    K = np.ones((4, 4))  # rank one: not invertible
    with pytest.raises(ValueError, match="singular"):
        model_complexity(K, np.ones(4))
    with pytest.raises(ValueError, match="singular"):
        geometric_difference(K, np.eye(4))
    g_small = geometric_difference(K, np.eye(4), regularization=0.01)
    g_large = geometric_difference(K, np.eye(4), regularization=1.0)
    assert g_large < g_small


def test_effective_dimension_limits_from_the_paper():
    n = 6
    assert effective_dimension(np.eye(n)) == pytest.approx(n)  # orthogonal states
    assert effective_dimension(np.ones((n, n))) == pytest.approx(1.0)  # identical
    d = effective_dimension(_gram(n=n))
    assert 1.0 < d < n


def test_input_validation():
    with pytest.raises(ValueError, match="square"):
        normalize_trace(np.ones((2, 3)))
    with pytest.raises(ValueError, match="symmetric"):
        normalize_trace(np.array([[1.0, 0.0], [1.0, 1.0]]))
    with pytest.raises(ValueError, match="positive semi-definite"):
        model_complexity(np.array([[1.0, 2.0], [2.0, 1.0]]), np.ones(2), 0.1)
    with pytest.raises(ValueError, match="same shape"):
        geometric_difference(np.eye(2), np.eye(3))
    with pytest.raises(ValueError, match="entries"):
        kernel_target_alignment(np.eye(3), np.ones(2))
