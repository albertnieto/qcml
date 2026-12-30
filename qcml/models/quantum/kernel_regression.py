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

"""Kernel regressors whose kernel is a quantum circuit.

The fit is ordinary linear algebra. The input is scaled to angles in ``[-pi/2, pi/2]``,
times ``scaling``, with the range of the training data.
"""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import MinMaxScaler

from qcml.kernels import quantum_kernels
from qcml.models.classical.kernel_models import (
    GaussianProcessCustom,
    KernelRidgeCustom,
    SVRCustom,
)
from qcml.utils.kernel import compute_gram_matrix

__all__ = ["QuantumGaussianProcess", "QuantumKernelRidge", "QuantumSVR"]


def _angle_scaler(X) -> MinMaxScaler:
    return MinMaxScaler(feature_range=(-np.pi / 2, np.pi / 2)).fit(X)


class _QuantumKernel:
    """Replaces the kernel handling of the regressors in ``kernel_models``."""

    def _prepare_kernel(self, X):
        kernel = self.kernel
        if isinstance(kernel, str):
            kernel = getattr(quantum_kernels, kernel, None)
        if not hasattr(kernel, "gram_matrix"):
            raise ValueError(
                f"kernel must be a quantum kernel or its name in "
                f"qcml.kernels.quantum_kernels, got {self.kernel!r}."
            )
        self.kernel_func_ = kernel
        self.kernel_args_ = dict(self.kernel_params or {})
        if self.backend is not None:
            self.kernel_args_["backend"] = self.backend
        self.scaler_ = _angle_scaler(X)
        self.X_fit_ = X
        self.n_features_in_ = X.shape[1]

    def _gram(self, A, B):
        A, B = (self.scaler_.transform(np.asarray(Z)) * self.scaling for Z in (A, B))
        return np.asarray(
            compute_gram_matrix(A, B, self.kernel_func_, **self.kernel_args_)
        )


class QuantumKernelRidge(_QuantumKernel, KernelRidgeCustom):
    """Kernel ridge regression with a quantum kernel.

    See :class:`~qcml.models.classical.kernel_models.KernelRidgeCustom`.

    Args:
        kernel: A kernel of :mod:`qcml.kernels.quantum_kernels`, or its name.
        alpha (float): Regularisation: larger gives a smoother function.
        scaling (float): Multiplies the angles; larger makes the kernel narrower.
        kernel_params: Settings of the kernel, such as ``{"repeats": 1}``.
        backend: Where to run the circuits (a qcml backend or its name).
        fit_intercept (bool): Fit around the mean of ``y``.

    Example:
        >>> import numpy as np
        >>> X = np.linspace(-2, 2, 30).reshape(-1, 1)
        >>> model = QuantumKernelRidge(alpha=1e-4).fit(X, np.sin(X[:, 0]))
        >>> bool(model.score(X, np.sin(X[:, 0])) > 0.98)  # 1 is perfect
        True
    """

    def __init__(
        self,
        kernel="iqp_embedding_kernel",
        alpha=0.01,
        scaling=1.0,
        kernel_params=None,
        backend=None,
        fit_intercept=True,
    ):
        self.kernel = kernel
        self.alpha = alpha
        self.scaling = scaling
        self.kernel_params = kernel_params
        self.backend = backend
        self.fit_intercept = fit_intercept


class QuantumSVR(_QuantumKernel, SVRCustom):
    """Support vector regression with a quantum kernel.

    Args:
        C (float): Larger means less regularisation.
        epsilon (float): Errors smaller than this are ignored.
        kernel, scaling, kernel_params, backend: As for
            :class:`QuantumKernelRidge`.
        tol, max_iter: As in :class:`sklearn.svm.SVR`.

    Example:
        >>> import numpy as np
        >>> X = np.linspace(-2, 2, 30).reshape(-1, 1)
        >>> model = QuantumSVR(C=100, epsilon=0.01).fit(X, np.sin(X[:, 0]))
        >>> bool(model.score(X, np.sin(X[:, 0])) > 0.98)
        True
    """

    def __init__(
        self,
        C=1.0,
        epsilon=0.1,
        kernel="iqp_embedding_kernel",
        scaling=1.0,
        kernel_params=None,
        backend=None,
        tol=0.001,
        max_iter=-1,
    ):
        self.C = C
        self.epsilon = epsilon
        self.kernel = kernel
        self.scaling = scaling
        self.kernel_params = kernel_params
        self.backend = backend
        self.tol = tol
        self.max_iter = max_iter


class QuantumGaussianProcess(_QuantumKernel, GaussianProcessCustom):
    """Gaussian process regression with a quantum kernel: predictions with error
    bars.

    See :class:`~qcml.models.classical.kernel_models.GaussianProcessCustom`.

    Args:
        noise (float): Variance of the noise on ``y``, above 0.
        signal_variance (float): How far the function moves from its mean.
        kernel, scaling, kernel_params, backend: As for
            :class:`QuantumKernelRidge`.
        fit_intercept (bool): Use the mean of ``y`` as the prior mean.

    Example:
        >>> import numpy as np
        >>> X = np.linspace(-1, 1, 20).reshape(-1, 1)
        >>> model = QuantumGaussianProcess(noise=1e-4).fit(X, X[:, 0] ** 2)
        >>> mean, std = model.predict([[0.0]], return_std=True)
        >>> bool(abs(mean[0]) < 0.05 and std[0] < 0.1)
        True
    """

    def __init__(
        self,
        kernel="iqp_embedding_kernel",
        noise=0.01,
        signal_variance=1.0,
        scaling=1.0,
        kernel_params=None,
        backend=None,
        fit_intercept=True,
    ):
        self.kernel = kernel
        self.noise = noise
        self.signal_variance = signal_variance
        self.scaling = scaling
        self.kernel_params = kernel_params
        self.backend = backend
        self.fit_intercept = fit_intercept
