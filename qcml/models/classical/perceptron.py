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

import jax
import jax.numpy as jnp
import numpy as np
from jax import jit
from sklearn.base import BaseEstimator, ClassifierMixin


class Perceptron(BaseEstimator, ClassifierMixin):
    """Linear perceptron (Rosenblatt) trained for a fixed number of passes.

    The weights start at zero and the data is visited in order, so training is
    deterministic. For every misclassified point, ``w += y_i x_i`` and
    ``b += y_i``, with the two classes mapped to ``-1`` and ``+1``.

    Args:
        n_iter (int): Number of passes over the training data.
        random_state (int): Not used (training is deterministic). Kept for
            backward compatibility.
        max_iter (int): Not used. Kept for backward compatibility.
    """

    def __init__(self, n_iter=5, random_state=42, max_iter=1000):
        self.n_iter = n_iter
        self.max_iter = max_iter
        self.random_state = random_state

    @staticmethod
    @jit
    def _fit_iteration(X, y, n_iter, weights, bias):
        def body_fun(i, params):
            w, b = params
            condition = y[i] * (jnp.dot(X[i], w) + b) <= 0
            new_w = jax.lax.cond(condition, lambda w: w + y[i] * X[i], lambda w: w, w)
            new_b = jax.lax.cond(condition, lambda b: b + y[i], lambda b: b, b)
            return new_w, new_b

        def iter_body(_, params):
            return jax.lax.fori_loop(0, X.shape[0], body_fun, params)

        weights, bias = jax.lax.fori_loop(0, n_iter, iter_body, (weights, bias))
        return weights, bias

    def fit(self, X, y):
        """Fit the perceptron.

        Args:
            X: Training data of shape ``(n_samples, n_features)``.
            y: Two class labels of any kind, e.g. ``0/1`` or ``-1/1``.

        Returns:
            self

        Raises:
            ValueError: If ``y`` does not contain exactly two classes.
        """
        X = jnp.asarray(X, dtype=float)
        self.classes_ = np.unique(np.asarray(y))
        if len(self.classes_) != 2:
            raise ValueError(
                f"Perceptron needs exactly two classes, got {list(self.classes_)}."
            )
        y_pm = jnp.where(jnp.asarray(y) == self.classes_[1], 1.0, -1.0)
        self.weights, self.bias = self._fit_iteration(
            X, y_pm, self.n_iter, jnp.zeros(X.shape[1]), 0.0
        )
        self.fitted = True
        return self

    def _is_fitted(self):
        return getattr(self, "fitted", False)

    def project(self, X):
        return jnp.dot(X, self.weights) + self.bias

    def predict(self, X):
        X = jnp.atleast_2d(X)
        return self.classes_[(np.asarray(self.project(X)) > 0).astype(int)]

    def predict_proba(self, X):
        decision_function = self.project(X)
        proba_class_1 = 1 / (1 + jnp.exp(-decision_function))
        proba_class_0 = 1 - proba_class_1
        y_pred_proba = jnp.vstack((proba_class_0, proba_class_1)).T
        return y_pred_proba

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))
