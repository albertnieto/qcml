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

r"""Approximate kernels for large data sets.

A kernel method on ``n`` points builds an ``n x n`` matrix, which gets too slow
and too large for big ``n``. Both classes here turn each point into ``m``
numbers ``z(x)`` with :math:`z(x)\cdot z(y) \approx k(x, y)`. Then train any
**linear** model on ``z``: the cost grows with ``n``, not with ``n²``.

- :class:`NystromFeatures` (Williams and Seeger, 2001): for **any** kernel,
  quantum ones included.
- :class:`RandomFourierFeatures` (Rahimi and Recht, 2007): for a few
  shift-invariant kernels, without using the data.

The methods of Williams and Seeger (2001) and Rahimi and Recht (2007), implemented from
their standard forms; the papers were not read.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils import check_array, check_random_state
from sklearn.utils.validation import check_is_fitted

from qcml.kernels.bandwidth import median_gamma

__all__ = ["NystromFeatures", "RandomFourierFeatures"]


def _check_features(estimator, X) -> np.ndarray:
    check_is_fitted(estimator)
    X = check_array(X, dtype=float)
    if X.shape[1] != estimator.n_features_in_:
        raise ValueError(
            f"X has {X.shape[1]} features, but {type(estimator).__name__} is "
            f"expecting {estimator.n_features_in_} features as input."
        )
    return X


class NystromFeatures(TransformerMixin, BaseEstimator):
    r"""Features from the similarities to a few training points (Nyström).

    ``m`` training points ``L`` ("landmarks") are chosen at random, and

    .. math::
        z(x) = K_{LL}^{-1/2}\, k(L, x),

    so that :math:`z(x)\cdot z(y) = k(x, L) K_{LL}^{-1} k(L, y)`. This is exact
    when ``x`` or ``y`` is a landmark, and exact everywhere when ``m`` equals the
    number of training points. A quantum kernel needs ``n * m`` overlaps
    instead of ``n * n``.

    Args:
        kernel (callable or None): A qcml kernel (classical or quantum) or your
            own. ``None``: :func:`~qcml.kernels.rbf_kernel`.
        n_components (int): Number of landmarks ``m`` (at most the number of
            training points is used). More is more accurate and slower.
        kernel_params (dict or None): Keyword arguments of the kernel.
        random_state (int, RandomState or None): Seed for the landmarks.

    Attributes:
        landmarks_: The chosen points.
        n_features_out_: Columns of the result: ``m``, or fewer if the landmark
            matrix has a lower rank.

    Example:
        >>> import numpy as np
        >>> X = np.random.default_rng(0).normal(size=(50, 2))
        >>> Z = NystromFeatures(n_components=20, random_state=0).fit_transform(X)
        >>> Z.shape[0], Z.shape[1] <= 20
        (50, True)
    """

    def __init__(
        self,
        kernel: Callable | None = None,
        n_components: int = 100,
        kernel_params: dict | None = None,
        random_state=None,
    ):
        self.kernel = kernel
        self.n_components = n_components
        self.kernel_params = kernel_params
        self.random_state = random_state

    def _gram(self, A: np.ndarray) -> np.ndarray:
        from qcml.kernels.classical import rbf_kernel
        from qcml.utils.kernel import compute_gram_matrix

        kernel = rbf_kernel if self.kernel is None else self.kernel
        params = self.kernel_params or {}
        return np.asarray(compute_gram_matrix(A, self.landmarks_, kernel, **params))

    def fit(self, X, y=None):
        """Choose the landmarks and factorise their kernel matrix."""
        X = check_array(X, dtype=float)
        if self.n_components < 1:
            raise ValueError("n_components must be at least 1.")
        rng = check_random_state(self.random_state)
        m = min(self.n_components, len(X))
        self.landmarks_ = X[np.sort(rng.choice(len(X), m, replace=False))]
        K = self._gram(self.landmarks_)
        w, U = np.linalg.eigh((K + K.T).astype(float) / 2)
        precision = np.finfo(K.dtype if K.dtype.kind == "f" else float).eps
        largest = max(w.max(), 0.0)
        if w.min() < -max(1e-6, 100 * m * precision) * largest:
            raise ValueError(
                "The kernel matrix of the landmarks is not positive semi-definite, "
                "so this is not a valid kernel on this data."
            )
        keep = w > largest * m * precision
        if not keep.any():
            raise ValueError("The kernel matrix of the landmarks is zero.")
        self.normalization_ = U[:, keep] / np.sqrt(w[keep])
        self.n_features_out_ = int(keep.sum())
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        """The features ``z(x)`` of each row of ``X``."""
        X = _check_features(self, X)
        return self._gram(X).astype(float) @ self.normalization_


class RandomFourierFeatures(TransformerMixin, BaseEstimator):
    r"""Random waves whose dot product approximates a kernel (Rahimi and Recht).

    A kernel that only depends on ``x - y`` is the average of
    :math:`\cos(\omega\cdot(x-y))` over random frequencies :math:`\omega` from a
    distribution that belongs to the kernel. With ``D`` frequencies,

    .. math::
        z_j(x) = \sqrt{2/D}\,\cos(\omega_j\cdot x + b_j), \qquad
        b_j \sim U[0, 2\pi].

    The error shrinks like :math:`1/\sqrt{D}`.

    Args:
        kernel (str): ``"rbf"``, ``"laplacian"``, ``"matern"`` or ``"cauchy"``,
            matching the qcml kernel of the same name.
        n_components (int): Number of frequencies ``D``.
        gamma (str, float or array): For ``"rbf"`` and ``"laplacian"``: a number,
            one per feature, ``"scale"`` (``1 / (n_features * X.var())``) or
            ``"median"`` (:func:`~qcml.kernels.median_gamma`).
        length_scale (float or array): For ``"matern"`` and ``"cauchy"``.
        nu (float): Smoothness of ``"matern"``, any positive number.
        random_state (int, RandomState or None): Seed.

    Example:
        >>> import numpy as np
        >>> X = np.array([[0.0, 0.0], [1.0, 0.0]])
        >>> features = RandomFourierFeatures(
        ...     gamma=1.0, n_components=20000, random_state=0
        ... )
        >>> Z = features.fit_transform(X)
        >>> round(float(Z[0] @ Z[1]), 1)  # exp(-1) = 0.368
        0.4
    """

    def __init__(
        self,
        kernel="rbf",
        n_components=100,
        gamma="scale",
        length_scale=1.0,
        nu=1.5,
        random_state=None,
    ):
        self.kernel = kernel
        self.n_components = n_components
        self.gamma = gamma
        self.length_scale = length_scale
        self.nu = nu
        self.random_state = random_state

    def _positive(self, value, name: str, n_features: int) -> np.ndarray:
        value = np.asarray(value, dtype=float)
        if value.shape not in ((), (n_features,)):
            raise ValueError(f"{name} must be a number or have one value per feature.")
        if not (value >= 0).all() or (name == "length_scale" and not (value > 0).all()):
            raise ValueError(f"{name} must be positive, got {value}.")
        return value

    def fit(self, X, y=None):
        """Draw the random frequencies (only ``X``'s size is used, or its spread
        when ``gamma`` is ``"scale"`` or ``"median"``)."""
        X = check_array(X, dtype=float)
        d = X.shape[1]
        if self.n_components < 1:
            raise ValueError("n_components must be at least 1.")
        rng = check_random_state(self.random_state)
        shape = (self.n_components, d)
        if self.kernel in ("rbf", "laplacian"):
            gamma = self.gamma
            if isinstance(gamma, str) and gamma == "scale":
                variance = X.var()
                gamma = 1.0 / (d * variance) if variance > 0 else 1.0
            elif isinstance(gamma, str) and gamma == "median":
                metric = "manhattan" if self.kernel == "laplacian" else "sqeuclidean"
                gamma = median_gamma(X, metric=metric)
            gamma = self._positive(gamma, "gamma", d)
            if self.kernel == "rbf":
                self.frequencies_ = rng.standard_normal(shape) * np.sqrt(2 * gamma)
            else:
                self.frequencies_ = rng.standard_cauchy(shape) * gamma
        elif self.kernel in ("matern", "cauchy"):
            scale = self._positive(self.length_scale, "length_scale", d)
            normal = rng.standard_normal(shape)
            if self.kernel == "matern":
                if not self.nu > 0:
                    raise ValueError(f"nu must be positive, got {self.nu}.")
                mix = 2 * self.nu / rng.chisquare(2 * self.nu, size=shape[0])
            else:
                mix = 2 * rng.exponential(size=shape[0])
            self.frequencies_ = normal * np.sqrt(mix)[:, None] / scale
        else:
            raise ValueError(
                "kernel must be 'rbf', 'laplacian', 'matern' or 'cauchy', "
                f"got {self.kernel!r}."
            )
        self.phases_ = rng.uniform(0, 2 * np.pi, size=self.n_components)
        self.n_features_in_ = d
        return self

    def transform(self, X):
        """The features ``z(x)`` of each row of ``X``."""
        X = _check_features(self, X)
        waves = np.cos(X @ self.frequencies_.T + self.phases_)
        return np.sqrt(2.0 / len(self.phases_)) * waves
