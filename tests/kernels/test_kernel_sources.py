"""The classical kernels are the functions that their docstrings name."""

import importlib

import numpy as np
import pytest
from sklearn.gaussian_process import kernels as gp
from sklearn.metrics import pairwise

X, Y = np.random.default_rng(0).uniform(0.05, 2.0, (2, 6, 4))

SOURCES = {
    "linear": lambda: pairwise.linear_kernel(X, Y),
    "polynomial": lambda: pairwise.polynomial_kernel(X, Y, degree=3, gamma=1, coef0=1),
    "rbf": lambda: pairwise.rbf_kernel(X, Y),
    "gaussian": lambda: pairwise.rbf_kernel(X, Y, gamma=1),
    "sigmoid": lambda: pairwise.sigmoid_kernel(X, Y, gamma=1, coef0=0),
    "laplacian": lambda: pairwise.laplacian_kernel(X, Y, gamma=1),
    "cosine": lambda: pairwise.cosine_similarity(X, Y),
    "exponential_chi2": lambda: pairwise.chi2_kernel(X, Y, gamma=1),
    "matern": lambda: gp.Matern(1.0, nu=1.5)(X, Y),
    "rational_quadratic": lambda: gp.RationalQuadratic(1.0, 1.0)(X, Y),
    "periodic": lambda: gp.ExpSineSquared(1.0, 1.0)(X, Y),
}


@pytest.mark.parametrize("name", SOURCES)
def test_kernel_is_that_of_scikit_learn(name):
    module = importlib.import_module(f"qcml.kernels.classical.numpy.{name}_kernel")
    values = getattr(module, f"{name}_kernel")(X[:, None, :], Y[None, :, :])
    np.testing.assert_allclose(values, SOURCES[name](), atol=1e-10)
