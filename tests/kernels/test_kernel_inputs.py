# Copyright 2026 Albert Nieto

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Kernels say what is wrong with their inputs (issues #9, #10, #11)."""

from __future__ import annotations

import functools
import importlib.util

import numpy as np
import pytest
from sklearn.svm import SVC

from qcml import kernels
from qcml.utils.kernel import compute_gram_matrix

KERNEL_NAMES = sorted(
    name for name in kernels.classical.__all__ if name.endswith("_kernel")
)

FEATURE_MAP_KERNELS = [
    "separable_kernel",
    "angle_embedding_kernel",
    "amplitude_embedding_kernel",
    "iqp_embedding_kernel",
    "pauli_feature_map_kernel",
    "z_feature_map_kernel",
    "zz_feature_map_kernel",
    "hardware_efficient_kernel",
    "covariant_kernel",
]


@pytest.mark.parametrize("name", FEATURE_MAP_KERNELS)
def test_vectors_of_different_length_are_rejected(name):
    kernel = getattr(kernels, name)
    x, z = np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.7, 0.5])
    with pytest.raises(ValueError, match="features"):
        kernel(x, z)
    X = np.ones((3, 4))
    with pytest.raises(ValueError, match="features"):
        compute_gram_matrix(X, X[:, :2], kernel)


def test_amplitude_embedding_rejects_a_zero_vector():
    with pytest.raises(ValueError, match="all zeros"):
        kernels.amplitude_embedding_kernel(np.zeros(4), np.ones(4))


@pytest.mark.parametrize(
    "name",
    ["rbf_kernel", "gaussian_kernel", "laplacian_kernel", "exponential_chi2_kernel"],
)
def test_negative_gamma_is_rejected(name):
    x = np.array([0.5, 0.2])
    with pytest.raises(ValueError, match="gamma"):
        getattr(kernels, name)(x, x + 0.1, gamma=-1)
    assert getattr(kernels, name)(x, x + 0.1, gamma=0) == pytest.approx(1.0)


def test_gamma_can_still_be_differentiated():
    import jax

    x = np.array([0.5, 0.2])
    slope = jax.grad(lambda g: kernels.rbf_kernel(x, x + 1, "jax", gamma=g))(0.5)
    assert slope < 0


def _backends():
    torch = importlib.util.find_spec("torch") is not None
    return ["numpy", "jax"] + (["torch"] if torch else [])


@pytest.mark.parametrize("backend", _backends())
@pytest.mark.parametrize("name", KERNEL_NAMES)
def test_two_matrices_give_the_gram_matrix(name, backend):
    rng = np.random.default_rng(0)
    X, Y = np.abs(rng.normal(size=(5, 3))), np.abs(rng.normal(size=(4, 3)))
    kernel = getattr(kernels, name)
    expected = [[float(kernel(x, y, backend=backend)) for y in Y] for x in X]
    K = kernel(X, Y, backend=backend)
    np.testing.assert_allclose(np.asarray(K), expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(kernel(X.tolist(), Y.tolist(), backend=backend)), np.asarray(K)
    )
    # one vector against a matrix: one value per row
    row = kernel(X[0], Y, backend=backend)
    np.testing.assert_allclose(np.asarray(row), expected[0], rtol=1e-5, atol=1e-6)


def test_a_large_gram_matrix_is_built_in_blocks():
    X = np.random.default_rng(0).normal(size=(230, 3))
    K = kernels.rbf_kernel(X, X[:105])
    squared = ((X[:, None, :] - X[None, :105, :]) ** 2).sum(axis=-1)
    np.testing.assert_allclose(K, np.exp(-squared / 3))
    with pytest.raises(ValueError, match="features"):
        kernels.rbf_kernel(X, X[:, :2])


@pytest.mark.parametrize("name", [*FEATURE_MAP_KERNELS, "projected_quantum_kernel"])
def test_quantum_kernels_give_the_gram_matrix_for_two_matrices(name):
    kernel = getattr(kernels, name)
    rng = np.random.default_rng(0)
    X, Y = rng.uniform(0.1, 1, (5, 4)), rng.uniform(0.1, 1, (3, 4))
    expected = np.asarray(kernel.gram_matrix(X, Y))
    assert expected.shape == (5, 3)
    np.testing.assert_allclose(np.asarray(kernel(X, Y)), expected, atol=1e-10)
    if name != "projected_quantum_kernel":  # one pair needs gamma there
        np.testing.assert_allclose(np.asarray(kernel(X[0], Y)), expected[0])
        np.testing.assert_allclose(np.asarray(kernel(X, Y[0])), expected[:, 0])
        assert np.ndim(kernel(X[0], Y[0])) == 0


def test_custom_quantum_kernels_give_the_gram_matrix_for_two_matrices():
    import pennylane as qml

    def embedding(x, wires, params=None):
        qml.AngleEmbedding(x, wires=wires, rotation="Y")

    X = np.random.default_rng(0).uniform(-1, 1, (4, 2))
    built = [
        kernels.fidelity_kernel(embedding),
        kernels.noisy_fidelity_kernel(embedding),
        kernels.projected_kernel(embedding, gamma=1.0),
    ]
    for kernel in built:
        np.testing.assert_allclose(
            np.asarray(kernel(X, X[:3])), np.asarray(kernel.gram_matrix(X, X[:3]))
        )
        assert np.ndim(kernel(X[0], X[1])) == 0


@pytest.mark.parametrize(
    "kernel",
    [
        kernels.rbf_kernel,
        kernels.linear_kernel,
        functools.partial(kernels.polynomial_kernel, degree=2),
        kernels.sum_kernel(kernels.rbf_kernel, kernels.linear_kernel),
        kernels.angle_embedding_kernel,
        kernels.projected_quantum_kernel,
    ],
    ids=["rbf", "linear", "polynomial", "sum", "angle", "projected"],
)
def test_kernels_work_in_scikit_learn(kernel):
    X = np.random.default_rng(0).uniform(-1, 1, (24, 4))
    y = np.where(X[:, 0] + X[:, 1] > 0, 1, -1)
    assert SVC(kernel=kernel).fit(X, y).score(X, y) > 0.8


def test_rbf_in_svc_matches_scikit_learn():
    X = np.random.default_rng(0).uniform(-1, 1, (24, 4))
    y = np.where(X[:, 0] + X[:, 1] > 0, 1, -1)
    ours = SVC(kernel=kernels.rbf_kernel).fit(X, y)
    theirs = SVC(kernel="rbf", gamma=0.25).fit(X, y)
    np.testing.assert_allclose(ours.decision_function(X), theirs.decision_function(X))


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="PyTorch is not installed"
)
@pytest.mark.torch
@pytest.mark.parametrize("name", KERNEL_NAMES)
def test_torch_backend_takes_numpy_arrays(name):
    import torch

    kernel = getattr(kernels, name)
    x, z = np.array([1.0, 2.0, 3.0]), np.array([2.0, 0.5, 1.0])
    expected = float(kernel(x, z))
    for a, b in ((x, z), (x, torch.tensor(z)), (x.tolist(), z.tolist())):
        value = kernel(a, b, backend="torch")
        assert isinstance(value, torch.Tensor)
        assert float(value) == pytest.approx(expected, rel=1e-6)
    ints = kernel(np.array([1, 2, 3]), np.array([2, 1, 1]), backend="torch")
    assert float(ints) == pytest.approx(
        float(kernel(np.array([1.0, 2, 3]), np.array([2.0, 1, 1]))), rel=1e-6
    )
