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

import functools
import warnings

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_array, check_X_y
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted

from qcml import _native
from qcml.kernels.classical import rbf_kernel
from qcml.utils.kernel import compute_gram_matrix


def _passes(n_iter, max_iter) -> int:
    """``max_iter``, unless the deprecated ``n_iter`` sets another number (not -1)."""
    if n_iter is None:
        return max(max_iter, 0)
    warnings.warn(
        "n_iter is deprecated and will be removed in qcml 2.0; use max_iter, the "
        "number of passes (training stops by itself after a pass without mistakes).",
        FutureWarning,
        stacklevel=3,
    )
    return max(max_iter if n_iter == -1 else n_iter, 0)


class KernelPerceptron(ClassifierMixin, BaseEstimator):
    """
    Kernel Perceptron classifier.

    Parameters:
    kernel (str or callable): ``"rbf"`` (default), which is
        ``qcml.kernels.rbf_kernel`` with ``gamma=1 / n_features``; any kernel
        ``k(x1, x2, **params)``; or ``"precomputed"``: then ``fit``
        takes the symmetric matrix ``K[i, j] = k(x_i, x_j)`` and ``predict`` the
        matrix between the new points and the training points.
    n_iter (int): Deprecated; if given (and not -1), used instead of ``max_iter``.
    random_state (int): Not used (training is deterministic). Kept for
        backward compatibility.
    params (dict): Parameters to pass to the kernel function.
    max_iter (int): Passes over the training data. Training stops before that after a
        pass without a mistake, since no later pass would change anything.
    """

    def __init__(
        self,
        kernel="rbf",
        n_iter=None,
        random_state=42,
        params=None,
        max_iter=1000,
    ):
        self.kernel = kernel
        self.n_iter = n_iter
        self.max_iter = max_iter
        self.params = params
        self.random_state = random_state

    # What ``fit`` learns, under the names used before qcml 0.3.3.
    alpha = property(lambda self: getattr(self, "alpha_", None))
    sv = property(lambda self: getattr(self, "sv_", None))
    sv_y = property(lambda self: getattr(self, "sv_y_", None))
    original_labels = property(lambda self: getattr(self, "classes_", None))
    fitted = property(lambda self: "alpha_" in vars(self))

    def _is_fitted(self):
        """Check if the model is fitted."""
        return self.fitted

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        # With a kernel matrix, cross-validation must split rows and columns.
        tags.input_tags.pairwise = self.kernel == "precomputed"
        tags.classifier_tags.multi_class = False
        return tags

    def __sklearn_is_fitted__(self):
        return self.fitted

    def _kernel_matrix(self, X1, X2):
        """Kernel values between every row of ``X1`` and every row of ``X2``."""
        params = self.params or {}
        kernel = rbf_kernel if self.kernel == "rbf" else self.kernel
        function = kernel
        while isinstance(function, functools.partial):
            function = function.func
        module = getattr(function, "__module__", None) or type(function).__module__
        if module.startswith("qcml."):
            return np.asarray(compute_gram_matrix(X1, X2, kernel, **params))

        import jax

        def kernel_func(x_, y_):
            return kernel(x_, y_, **params)

        row = jax.vmap(kernel_func, in_axes=(None, 0))
        return np.asarray(jax.vmap(row, in_axes=(0, None))(X1, X2))

    def fit(self, X, y):
        """
        Fit the model to the training data.

        Parameters:
        X (array): Training data, or the kernel matrix with
            ``kernel="precomputed"``.
        y (array): Training labels: any two different values.

        Raises:
        ValueError: For NaN or infinite values, a number of classes other than
            two, or a precomputed matrix that is not square and symmetric.
        """
        vars(self).pop("alpha_", None)
        if not callable(self.kernel) and self.kernel not in ("rbf", "precomputed"):
            raise ValueError(
                f'kernel must be "rbf", "precomputed" or a function, got {self.kernel!r}.'
            )
        X, y = check_X_y(X, y, dtype=[np.float64, np.float32])
        check_classification_targets(y)
        classes = np.unique(y)
        if len(classes) != 2:
            raise ValueError(
                "Only binary classification is supported: KernelPerceptron needs "
                f"exactly two classes, got {classes.tolist()} in n_samples={len(y)}."
            )

        if self.kernel == "precomputed":
            _check_kernel_matrix(X)
            K = X
        else:
            if self.kernel == "rbf" and _looks_like_kernel_matrix(X):
                warnings.warn(
                    "X is square and symmetric with ones on the diagonal, like a "
                    "kernel matrix, but kernel='rbf' reads it as data. Pass "
                    "kernel='precomputed' if it is a kernel matrix.",
                    stacklevel=2,
                )
            K = self._kernel_matrix(X, X)

        y_transformed = np.where(y == classes[1], 1, -1)
        alpha = np.zeros(len(K))
        passes = _native.kernel_perceptron(
            np.ascontiguousarray(K, dtype=float),
            y_transformed.astype(float),
            _passes(self.n_iter, self.max_iter),
            alpha,
        )

        sv = alpha > 0
        self.alpha_ = alpha[sv]
        self.sv_ = X[sv] if self.kernel != "precomputed" else np.arange(K.shape[0])[sv]
        self.sv_y_ = y_transformed[sv]
        self.classes_ = classes
        self.n_features_in_ = X.shape[1]
        self.n_iter_ = passes
        return self

    def project(self, X):
        """
        Project the input data using the fitted model.

        Parameters:
        X (array): Input data.

        Returns:
        array: Projected values.
        """
        check_is_fitted(self)
        X = check_array(X, dtype=[np.float64, np.float32])
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but KernelPerceptron is expecting "
                f"{self.n_features_in_} features as input."
            )
        if self.kernel == "precomputed":
            K = X[:, self.sv]
        else:
            K = self._kernel_matrix(X, self.sv)
        return K @ (self.alpha * self.sv_y)

    def predict(self, X):
        """
        Predict the class labels for the input data.

        Parameters:
        X (array): Input data. One sample may be given as a 1D array.

        Returns:
        array: Predicted class labels, taken from ``classes_``.
        """
        check_is_fitted(self)
        if isinstance(X, (list, tuple, np.ndarray)) and np.ndim(X) == 1:
            X = np.reshape(X, (1, -1))
        positive = np.asarray(self.project(X) >= 0)
        return self.classes_[positive.astype(int)]

    def predict_proba(self, X):
        """
        Predict class probabilities for the input data.

        Parameters:
        X (array): Input data.

        Returns:
        array: Predicted class probabilities.
        """
        p = expit(self.project(X))
        return np.vstack((1 - p, p)).T

    def score(self, X, y):
        """
        Calculate the accuracy of the model.

        Parameters:
        X (array): Test data.
        y (array): True labels for the test data.

        Returns:
        float: Accuracy of the model.
        """
        return float(np.mean(self.predict(X) == np.asarray(y)))


def _looks_like_kernel_matrix(X) -> bool:
    """Square, symmetric, with a unit diagonal: what ``"precomputed"`` was given."""
    return (
        X.shape[0] == X.shape[1]
        and np.allclose(X, X.T)
        and np.allclose(np.diag(X), 1.0)
    )


def _check_kernel_matrix(K) -> None:
    """A precomputed training matrix is square and symmetric.

    Without the second check, data with as many samples as features would
    silently be used as a kernel matrix.
    """
    hint = (
        "kernel='precomputed' expects K[i, j] = k(x_i, x_j). To pass the data "
        "itself, set a kernel, for example kernel=qcml.kernels.rbf_kernel."
    )
    if K.shape[0] != K.shape[1]:
        raise ValueError(f"Precomputed kernel must be a square matrix. {hint}")
    tolerance = 1e-5 * max(1.0, float(np.abs(K).max()))
    if not np.allclose(K, K.T, rtol=0.0, atol=tolerance):
        raise ValueError(
            f"Precomputed kernel must be symmetric. {hint} For a kernel estimated "
            "with random noise, pass (K + K.T) / 2."
        )
