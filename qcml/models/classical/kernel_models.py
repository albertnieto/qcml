# Copyright 2024 Albert Nieto

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

r"""Kernel models beyond the SVM classifier: regression, Gaussian processes and
a classifier that learns which kernels to use.

All take the same kernels and kernel settings as
:class:`~qcml.models.classical.svc.SVCCustom`, quantum kernels included.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVC, SVR
from sklearn.utils import check_array, check_X_y
from sklearn.utils.validation import check_is_fitted

from qcml.kernels.classical import rbf_kernel
from qcml.kernels.multiple import learn_kernel_weights
from qcml.models.classical.svc import _KernelModel
from qcml.utils.kernel import compute_gram_matrix

__all__ = [
    "KernelRidgeCustom",
    "SVRCustom",
    "GaussianProcessCustom",
    "MultipleKernelSVC",
]


def _check_new(model, X) -> np.ndarray:
    check_is_fitted(model)
    X = check_array(X, dtype=float)
    if X.shape[1] != model.n_features_in_:
        raise ValueError(
            f"X has {X.shape[1]} features, but {type(model).__name__} is "
            f"expecting {model.n_features_in_} features as input."
        )
    return X


class KernelRidgeCustom(_KernelModel, RegressorMixin, BaseEstimator):
    r"""Kernel ridge regression with a qcml kernel.

    Solves :math:`(K + \alpha I)\,a = y - \bar y` and predicts
    :math:`\bar y + k(x, X)\,a`.

    Args:
        kernel: A kernel name or callable, as for ``SVCCustom``.
        alpha (float): Regularisation: larger gives a smoother function.
        gamma, degree, coef0, kernel_params: As for ``SVCCustom``.
        fit_intercept (bool): Subtract the mean of ``y`` before solving, and add
            it back. With ``False`` predictions are pulled towards 0, as in
            :class:`sklearn.kernel_ridge.KernelRidge`.

    Example:
        >>> import numpy as np
        >>> X = np.linspace(-2, 2, 40).reshape(-1, 1)
        >>> y = 10 + np.sin(2 * X[:, 0])
        >>> model = KernelRidgeCustom(alpha=1e-3, gamma=1.0).fit(X, y)
        >>> bool(np.abs(model.predict(X) - y).max() < 0.05)
        True
    """

    def __init__(
        self,
        kernel="rbf",
        alpha=1.0,
        gamma="scale",
        degree=3,
        coef0=0.0,
        kernel_params=None,
        fit_intercept=True,
    ):
        self.kernel = kernel
        self.alpha = alpha
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.kernel_params = kernel_params
        self.fit_intercept = fit_intercept

    def fit(self, X, y):
        """Solve the regression on the training kernel matrix."""
        X, y = check_X_y(X, y, dtype=float, y_numeric=True, multi_output=True)
        self._prepare_kernel(X)
        self.intercept_ = y.mean(axis=0) if self.fit_intercept else 0.0
        self.ridge_ = KernelRidge(alpha=self.alpha, kernel="precomputed")
        self.ridge_.fit(self._training_gram(X), y - self.intercept_)
        return self

    def predict(self, X):
        """Predicted values."""
        X = _check_new(self, X)
        return self.ridge_.predict(self._gram(X, self.X_fit_)) + self.intercept_


class SVRCustom(_KernelModel, RegressorMixin, BaseEstimator):
    """Support vector regression with a qcml kernel.

    Args:
        C (float): Larger means less regularisation.
        epsilon (float): Errors smaller than this are ignored.
        kernel: A kernel name or callable, as for ``SVCCustom``.
        gamma, degree, coef0, kernel_params: As for ``SVCCustom``.
        tol, max_iter: As in :class:`sklearn.svm.SVR`.

    Example:
        >>> import numpy as np
        >>> X = np.linspace(-2, 2, 40).reshape(-1, 1)
        >>> model = SVRCustom(C=10, epsilon=0.01).fit(X, X[:, 0] ** 2)
        >>> bool(np.abs(model.predict(X) - X[:, 0] ** 2).max() < 0.2)
        True
    """

    def __init__(
        self,
        C=1.0,
        epsilon=0.1,
        kernel="rbf",
        gamma="scale",
        degree=3,
        coef0=0.0,
        kernel_params=None,
        tol=0.001,
        max_iter=-1,
    ):
        self.C = C
        self.epsilon = epsilon
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.kernel_params = kernel_params
        self.tol = tol
        self.max_iter = max_iter

    def fit(self, X, y):
        """Fit the SVR on the training kernel matrix."""
        X, y = check_X_y(X, y, dtype=float, y_numeric=True)
        self._prepare_kernel(X)
        self.svr_ = SVR(
            C=self.C,
            epsilon=self.epsilon,
            kernel="precomputed",
            tol=self.tol,
            max_iter=self.max_iter,
        )
        self.svr_.fit(self._training_gram(X), y)
        return self

    def predict(self, X):
        """Predicted values."""
        X = _check_new(self, X)
        return self.svr_.predict(self._gram(X, self.X_fit_))


class GaussianProcessCustom(_KernelModel, RegressorMixin, BaseEstimator):
    r"""Gaussian process regression with a qcml kernel: predictions with error bars.

    The function is assumed to be drawn from a Gaussian process with covariance
    :math:`\sigma^2 k`, observed with noise of variance :math:`\lambda`
    (Rasmussen and Williams, 2006, Algorithm 2.1). The predicted mean is that of
    kernel ridge regression with ``alpha = λ / σ²``; in addition there is a
    standard deviation.

    The error bars are only as good as ``signal_variance``, ``noise`` and the
    kernel. Compare settings with ``log_marginal_likelihood_`` (higher is
    better).

    Args:
        kernel: A kernel name or callable, as for ``SVCCustom``.
        noise (float): ``λ``, the variance of the noise on ``y``, above 0.
        signal_variance (float): ``σ²``, how far the function moves from its
            mean.
        gamma, degree, coef0, kernel_params: As for ``SVCCustom``.
        fit_intercept (bool): Use the mean of ``y`` as the prior mean (else 0).

    Attributes:
        log_marginal_likelihood_: :math:`\log p(y \mid X)` of the training data.

    Example:
        >>> import numpy as np
        >>> X = np.linspace(-2, 2, 20).reshape(-1, 1)
        >>> model = GaussianProcessCustom(noise=1e-3, gamma=1.0).fit(X, np.sin(X[:, 0]))
        >>> mean, std = model.predict([[0.0], [6.0]], return_std=True)
        >>> bool(std[1] > 10 * std[0])  # unsure far from the data
        True
    """

    def __init__(
        self,
        kernel="rbf",
        noise=0.01,
        signal_variance=1.0,
        gamma="scale",
        degree=3,
        coef0=0.0,
        kernel_params=None,
        fit_intercept=True,
    ):
        self.kernel = kernel
        self.noise = noise
        self.signal_variance = signal_variance
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.kernel_params = kernel_params
        self.fit_intercept = fit_intercept

    def fit(self, X, y):
        """Factorise the training covariance matrix."""
        X, y = check_X_y(X, y, dtype=float, y_numeric=True)
        if not self.noise > 0 or not self.signal_variance > 0:
            raise ValueError("noise and signal_variance must be positive.")
        self._prepare_kernel(X)
        self.intercept_ = float(y.mean()) if self.fit_intercept else 0.0
        K = self.signal_variance * self._training_gram(X).astype(float)
        K[np.diag_indices_from(K)] += self.noise
        try:
            self.cholesky_ = cholesky(K, lower=True)
        except np.linalg.LinAlgError as exc:
            raise ValueError(
                "The covariance matrix is not positive definite: increase noise, "
                "or check that the kernel is valid."
            ) from exc
        centred = y - self.intercept_
        self.weights_ = cho_solve((self.cholesky_, True), centred)
        self.log_marginal_likelihood_ = float(
            -0.5 * centred @ self.weights_
            - np.log(np.diag(self.cholesky_)).sum()
            - 0.5 * len(y) * np.log(2 * np.pi)
        )
        return self

    def _prior_variance(self, X) -> np.ndarray:
        """``k(x, x)`` of each row."""
        blocks = (X[i : i + 100] for i in range(0, len(X), 100))
        return np.concatenate(
            [np.diag(np.asarray(self._gram(block, block))) for block in blocks]
        )

    def predict(self, X, return_std=False):
        """Predicted mean, and with ``return_std=True`` the standard deviation of
        the function (without the noise)."""
        X = _check_new(self, X)
        K = self.signal_variance * self._gram(X, self.X_fit_).astype(float)
        mean = K @ self.weights_ + self.intercept_
        if not return_std:
            return mean
        v = solve_triangular(self.cholesky_, K.T, lower=True)
        variance = self.signal_variance * self._prior_variance(X) - (v**2).sum(axis=0)
        return mean, np.sqrt(np.clip(variance, 0.0, None))


class MultipleKernelSVC(ClassifierMixin, BaseEstimator):
    """SVM on a weighted sum of kernels; the weights are learned in ``fit``.

    See :func:`~qcml.kernels.learn_kernel_weights`. Because the weights are
    learned inside ``fit``, cross-validation stays honest.

    Args:
        kernels: List of kernels or ``(kernel, params)`` pairs. ``None``: three
            RBF kernels with ``gamma`` 0.1, 1 and 10 times
            ``1 / (n_features * X.var())``.
        method (str): ``"alignf"``, ``"align"`` or ``"uniform"``.
        C (float): Regularisation of the SVM.

    Attributes:
        weights_: The learned weight of each kernel (they add to 1).
        kernel_: The combined kernel.

    Example:
        >>> import numpy as np
        >>> X = np.random.default_rng(0).normal(size=(40, 2))
        >>> y = np.where(X[:, 0] > 0, 1, -1)
        >>> model = MultipleKernelSVC().fit(X, y)
        >>> round(float(model.weights_.sum()), 6), bool(model.score(X, y) > 0.9)
        (1.0, True)
    """

    def __init__(self, kernels=None, method="alignf", C=1.0):
        self.kernels = kernels
        self.method = method
        self.C = C

    def fit(self, X, y):
        """Learn the kernel weights, then fit the SVM."""
        X, y = check_X_y(X, y, dtype=float)
        kernels = self.kernels
        if kernels is None:
            variance = X.var()
            scale = 1.0 / (X.shape[1] * variance) if variance > 0 else 1.0
            kernels = [(rbf_kernel, {"gamma": c * scale}) for c in (0.1, 1.0, 10.0)]
        self.kernel_ = learn_kernel_weights(kernels, X, y, method=self.method)
        self.weights_ = self.kernel_.weights
        self.X_fit_ = X
        self.n_features_in_ = X.shape[1]
        self.svc_ = SVC(C=self.C, kernel="precomputed")
        self.svc_.fit(compute_gram_matrix(X, X, self.kernel_), y)
        self.classes_ = self.svc_.classes_
        return self

    def decision_function(self, X):
        """Signed distance to the separating hyperplane."""
        X = _check_new(self, X)
        return self.svc_.decision_function(
            compute_gram_matrix(X, self.X_fit_, self.kernel_)
        )

    def predict(self, X):
        """Predict the class of each sample."""
        X = _check_new(self, X)
        return self.svc_.predict(compute_gram_matrix(X, self.X_fit_, self.kernel_))
