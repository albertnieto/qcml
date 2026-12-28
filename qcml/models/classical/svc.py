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

"""Support vector classifier that uses the kernels of :mod:`qcml.kernels`."""

from __future__ import annotations

import inspect

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.svm import SVC as SVC_base
from sklearn.utils import check_array
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted

from qcml._validation import check_parameters
from qcml.kernels import (
    anova_kernel,
    arc_cosine_kernel,
    cauchy_kernel,
    chi_squared_kernel,
    cosine_kernel,
    exponential_chi2_kernel,
    gaussian_kernel,
    histogram_intersection_kernel,
    inverse_multiquadric_kernel,
    laplacian_kernel,
    linear_kernel,
    matern_kernel,
    median_gamma,
    periodic_kernel,
    polynomial_kernel,
    rational_quadratic_kernel,
    rbf_kernel,
    sigmoid_kernel,
    spectral_mixture_kernel,
)
from qcml.kernels.analysis import _warn_if_concentrated
from qcml.utils.kernel import compute_gram_matrix

_PROBABILITY_DEFAULT = (
    inspect.signature(SVC_base.__init__).parameters["probability"].default
)

_DISTANCE_KERNELS = ("rbf", "gaussian", "laplacian")

KERNELS = {
    "inverse_multiquadric": inverse_multiquadric_kernel,
    "cauchy": cauchy_kernel,
    "exponential_chi2": exponential_chi2_kernel,
    "arc_cosine": arc_cosine_kernel,
    "spectral_mixture": spectral_mixture_kernel,
    "sigmoid": sigmoid_kernel,
    "laplacian": laplacian_kernel,
    "anova": anova_kernel,
    "chi_squared": chi_squared_kernel,
    "cosine": cosine_kernel,
    "matern": matern_kernel,
    "rational_quadratic": rational_quadratic_kernel,
    "periodic": periodic_kernel,
    "histogram_intersection": histogram_intersection_kernel,
    "linear": linear_kernel,
    "polynomial": polynomial_kernel,
    "gaussian": gaussian_kernel,
    "rbf": rbf_kernel,
}


def _check_new(model, X) -> np.ndarray:
    check_is_fitted(model)
    X = check_array(X, dtype=float)
    if X.shape[1] != model.n_features_in_:
        raise ValueError(
            f"X has {X.shape[1]} features, but {type(model).__name__} is "
            f"expecting {model.n_features_in_} features as input."
        )
    return X


class _KernelModel:
    """Turns ``kernel``, ``gamma``, ``degree``, ``coef0`` and ``kernel_params``
    into Gram matrices; shared by the kernel models."""

    def _resolve_gamma(self, X, name):
        gamma = self.gamma
        if isinstance(gamma, str):
            if gamma == "scale":
                variance = X.var()
                return 1.0 / (X.shape[1] * variance) if variance > 0 else 1.0
            if gamma == "auto":
                return 1.0 / X.shape[1]
            if gamma == "median" and name in _DISTANCE_KERNELS:
                metric = "manhattan" if name == "laplacian" else "sqeuclidean"
                return median_gamma(X, metric=metric)
            raise ValueError(f"gamma={gamma!r} is not available for kernel {name!r}.")
        if np.ndim(gamma) == 0:
            return float(gamma)
        if name not in _DISTANCE_KERNELS:
            raise ValueError(f"The {name} kernel takes one gamma, not one per feature.")
        return np.asarray(gamma, dtype=float)

    def _kernel_arguments(self, X):
        name = self.kernel if isinstance(self.kernel, str) else None
        params = {}
        if name in (*_DISTANCE_KERNELS, "exponential_chi2"):
            params["gamma"] = self._resolve_gamma(X, name)
        elif name == "sigmoid":
            params.update(alpha=self._resolve_gamma(X, name), c=self.coef0)
        elif name == "polynomial":
            params.update(degree=self.degree, coef0=self.coef0)
        params.update(self.kernel_params or {})
        return params

    def _gram(self, A, B):
        A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
        # Uses ``kernel.gram_matrix`` when the kernel has one (all quantum kernels
        # do: every data point is simulated once), else broadcasting.
        return np.asarray(
            compute_gram_matrix(A, B, self.kernel_func_, **self.kernel_args_)
        )

    def _training_gram(self, X):
        K = self._gram(X, X)
        _warn_if_concentrated(K)
        return K

    def _prepare_kernel(self, X):
        """Set ``kernel_func_``, ``kernel_args_`` and ``X_fit_`` from ``X``."""
        if isinstance(self.kernel, str):
            if self.kernel not in KERNELS:
                raise ValueError(
                    f"Unknown kernel {self.kernel!r}; use one of {sorted(KERNELS)} "
                    "or a callable."
                )
            self.kernel_func_ = KERNELS[self.kernel]
        elif callable(self.kernel):
            self.kernel_func_ = self.kernel
        else:
            raise ValueError(
                f"kernel must be a name or a callable, got {self.kernel!r}."
            )
        self.kernel_args_ = self._kernel_arguments(X)
        self.X_fit_ = X
        self.n_features_in_ = X.shape[1]


class SVCCustom(_KernelModel, ClassifierMixin, BaseEstimator):
    """Support vector classifier with a kernel from :mod:`qcml.kernels`.

    The kernel matrix is computed with the qcml kernel and passed to
    :class:`sklearn.svm.SVC` with ``kernel="precomputed"`` (stored in ``svc_``).

    The usual SVC settings reach the kernel:

    - ``gamma`` is the ``gamma`` of ``"rbf"``, ``"gaussian"``,
      ``"exponential_chi2"`` and ``"laplacian"``, and the ``alpha`` of ``"sigmoid"``. As in scikit-learn,
      ``"scale"`` means ``1 / (n_features * X.var())`` and ``"auto"`` means
      ``1 / n_features``, computed on the training data. ``"median"`` uses
      :func:`~qcml.kernels.median_gamma`. For ``"rbf"``, ``"gaussian"`` and
      ``"laplacian"`` it can also be an array with one value per feature.
    - ``degree`` and ``coef0`` are those of ``"polynomial"``; ``coef0`` is the
      ``c`` of ``"sigmoid"``.

    So ``SVCCustom(kernel="rbf", gamma=g)`` gives the same model as
    ``sklearn.svm.SVC(kernel="rbf", gamma=g)``. Other kernel parameters (such
    as ``d`` and ``sigma`` of ``"anova"``) go in ``kernel_params``, which
    overrides the values above.

    Args:
        C: Regularisation strength (larger means less regularisation).
        kernel: A name from :data:`KERNELS` (``"rbf"``, ``"laplacian"``,
            ``"anova"``, ...), or a callable ``k(x1, x2, **params)`` that
            reduces over the last axis like the qcml kernels.
        degree: Degree of the ``"polynomial"`` kernel.
        gamma: Bandwidth, see above.
        coef0: Constant term of ``"polynomial"`` and ``"sigmoid"``.
        shrinking, tol, max_iter, random_state: As in :class:`sklearn.svm.SVC`.
        probability: As in :class:`sklearn.svm.SVC` (deprecated there from
            scikit-learn 1.9).
        kernel_params: Extra keyword arguments for the kernel.

    Example:
        >>> import numpy as np
        >>> X = np.array([[0.0, 0.0], [0.1, 0.0], [1.0, 1.0], [0.9, 1.0]])
        >>> y = np.array([-1, -1, 1, 1])
        >>> model = SVCCustom(kernel="laplacian", gamma=0.5).fit(X, y)
        >>> model.predict([[0.95, 0.9]])
        array([1])
    """

    def __init__(
        self,
        C=1.0,
        kernel="rbf",
        degree=3,
        gamma="scale",
        coef0=0.0,
        shrinking=True,
        probability=_PROBABILITY_DEFAULT,
        tol=0.001,
        max_iter=-1,
        random_state=None,
        kernel_params=None,
        **kwargs,
    ):
        if kwargs:
            raise TypeError(
                f"Unexpected arguments {sorted(kwargs)}. Since qcml 0.2, kernel "
                f"parameters go in kernel_params, e.g. "
                f"SVCCustom(kernel='anova', kernel_params={{'d': 3}})."
            )
        self.C = C
        self.kernel = kernel
        self.degree = degree
        self.gamma = gamma
        self.coef0 = coef0
        self.shrinking = shrinking
        self.probability = probability
        self.tol = tol
        self.max_iter = max_iter
        self.random_state = random_state
        self.kernel_params = kernel_params

    def fit(self, X, y):
        """Compute the training kernel matrix and fit the SVC on it."""
        check_parameters(self)
        X = check_array(X, dtype=float)
        self._prepare_kernel(X)
        self.svc_ = SVC_base(
            C=self.C,
            kernel="precomputed",
            shrinking=self.shrinking,
            probability=self.probability,
            tol=self.tol,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        self.svc_.fit(self._training_gram(X), y)
        self.n_iter_ = self.svc_.n_iter_
        self.classes_ = self.svc_.classes_
        self.n_features_in_ = X.shape[1]
        return self

    def decision_function(self, X):
        """Signed distance of each sample to the separating hyperplane."""
        X = _check_new(self, X)
        return self.svc_.decision_function(self._gram(X, self.X_fit_))

    def predict(self, X):
        """Predict the class of each sample."""
        X = _check_new(self, X)
        return self.svc_.predict(self._gram(X, self.X_fit_))

    @available_if(lambda self: self.probability is True)
    def predict_proba(self, X):
        """Class probabilities (needs ``probability=True``)."""
        X = _check_new(self, X)
        return self.svc_.predict_proba(self._gram(X, self.X_fit_))

    @property
    def support_(self):
        """Indices of the support vectors in the training data."""
        return self.svc_.support_

    @property
    def dual_coef_(self):
        """Dual coefficients of the support vectors."""
        return self.svc_.dual_coef_
