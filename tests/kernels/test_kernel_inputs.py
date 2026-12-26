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


@pytest.mark.parametrize("name", KERNEL_NAMES)
def test_two_matrices_are_not_silently_compared_row_by_row(name):
    X = np.abs(np.random.default_rng(0).normal(size=(5, 3)))
    with pytest.raises(ValueError, match="compute_gram_matrix"):
        getattr(kernels, name)(X, X)


def test_scikit_learn_works_the_way_the_error_message_says():
    X = np.random.default_rng(0).uniform(-1, 1, (24, 4))
    y = np.where(X[:, 0] + X[:, 1] > 0, 1, -1)
    with pytest.raises(ValueError, match="SVCCustom"):
        SVC(kernel=kernels.rbf_kernel).fit(X, y)
    gram = functools.partial(compute_gram_matrix, kernel_func=kernels.rbf_kernel)
    assert SVC(kernel=gram).fit(X, y).score(X, y) > 0.8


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
