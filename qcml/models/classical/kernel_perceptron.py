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

import jax
import jax.numpy as jnp
import numpy as np
from jax import jit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_array, check_X_y
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted

from qcml.kernels.classical import rbf_kernel
from qcml.utils.kernel import compute_gram_matrix


class KernelPerceptron(ClassifierMixin, BaseEstimator):
    """
    Kernel Perceptron classifier.

    Parameters:
    kernel (str or callable): ``"rbf"`` (default), which is
        ``qcml.kernels.rbf_kernel`` with ``gamma=1 / n_features``; any kernel
        ``k(x1, x2, **params)``; or ``"precomputed"``: then ``fit``
        takes the symmetric matrix ``K[i, j] = k(x_i, x_j)`` and ``predict`` the
        matrix between the new points and the training points.
    n_iter (int): Number of iterations for training. If -1, the algorithm will run until convergence or max_iter.
    random_state (int): Not used (training is deterministic). Kept for
        backward compatibility.
    params (dict): Parameters to pass to the kernel function.
    max_iter (int): Maximum number of iterations to run if n_iter is -1.
    """

    def __init__(
        self,
        kernel="rbf",
        n_iter=-1,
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
            return jnp.asarray(compute_gram_matrix(X1, X2, kernel, **params))

        def kernel_func(x_, y_):
            return kernel(x_, y_, **params)

        return jax.vmap(lambda x: jax.vmap(lambda y: kernel_func(x, y))(X2))(X1)

    @staticmethod
    @jit
    def _fit_iteration(K, y, alpha):
        """
        Perform a single iteration of the perceptron training.

        Parameters:
        K (array): Kernel matrix.
        y (array): Labels.
        alpha (array): Alpha values.

        Returns:
        array: Updated alpha values.
        """

        def body_fun(i, alpha):
            condition = jnp.sign(jnp.sum(K[:, i] * alpha * y)) != y[i]
            return jax.lax.cond(
                condition, lambda a: a.at[i].add(1.0), lambda a: a, alpha
            )

        alpha = jax.lax.fori_loop(0, K.shape[0], body_fun, alpha)
        return alpha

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
            K = jnp.asarray(X)
        else:
            if self.kernel == "rbf" and _looks_like_kernel_matrix(X):
                warnings.warn(
                    "X is square and symmetric with ones on the diagonal, like a "
                    "kernel matrix, but kernel='rbf' reads it as data. Pass "
                    "kernel='precomputed' if it is a kernel matrix.",
                    stacklevel=2,
                )
            K = self._kernel_matrix(X, X)

        y_transformed = jnp.where(jnp.asarray(y == classes[1]), 1, -1)
        alpha = jnp.zeros(K.shape[0])
        converged = False
        iter_idx = 0

        if self.n_iter != -1:
            for _ in range(self.n_iter):
                alpha = self._fit_iteration(K, y_transformed, alpha)
            iter_idx = self.n_iter
        else:
            while not converged and iter_idx < self.max_iter:
                alpha_new = self._fit_iteration(K, y_transformed, alpha)
                converged = jnp.allclose(alpha_new, alpha, atol=1e-5)
                alpha = alpha_new
                iter_idx += 1

        sv = np.asarray(alpha > 1e-5)
        self.alpha_ = alpha[sv]
        self.sv_ = X[sv] if self.kernel != "precomputed" else np.arange(K.shape[0])[sv]
        self.sv_y_ = y_transformed[sv]
        self.classes_ = classes
        self.n_features_in_ = X.shape[1]
        self.n_iter_ = iter_idx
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
            K = jnp.asarray(X)[:, self.sv]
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
        decision_function = self.project(X)
        proba_class_1 = 1 / (1 + jnp.exp(-decision_function))
        proba_class_0 = 1 - proba_class_1
        y_pred_proba = jnp.vstack((proba_class_0, proba_class_1)).T
        return y_pred_proba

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
