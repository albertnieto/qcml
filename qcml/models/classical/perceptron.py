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

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin

from qcml import _native
from qcml.models.classical.kernel_perceptron import _passes


class Perceptron(ClassifierMixin, BaseEstimator):
    """Linear perceptron (Rosenblatt) trained for a fixed number of passes.

    The weights start at zero and the data is visited in order, so training is
    deterministic. For every misclassified point, ``w += y_i x_i`` and
    ``b += y_i``, with the two classes mapped to ``-1`` and ``+1``.

    Args:
        n_iter (int): Deprecated; if given, used instead of ``max_iter``.
        random_state (int): Not used (training is deterministic). Kept for
            backward compatibility.
        max_iter (int): Number of passes over the training data.
    """

    def __init__(self, n_iter=None, random_state=42, max_iter=5):
        self.n_iter = n_iter
        self.max_iter = max_iter
        self.random_state = random_state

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
        X = np.ascontiguousarray(X, dtype=float)
        self.classes_ = np.unique(np.asarray(y))
        if len(self.classes_) != 2:
            raise ValueError(
                f"Perceptron needs exactly two classes, got {list(self.classes_)}."
            )
        y_pm = np.where(np.asarray(y) == self.classes_[1], 1.0, -1.0)
        self.weights = np.zeros(X.shape[1])
        self.n_iter_ = _passes(self.n_iter, self.max_iter)
        self.bias = _native.perceptron(X, y_pm, self.n_iter_, self.weights)
        self.fitted = True
        return self

    def _is_fitted(self):
        return getattr(self, "fitted", False)

    def project(self, X):
        return np.dot(X, self.weights) + self.bias

    def predict(self, X):
        X = np.atleast_2d(X)
        return self.classes_[(np.asarray(self.project(X)) > 0).astype(int)]

    def predict_proba(self, X):
        p = expit(self.project(X))
        return np.vstack((1 - p, p)).T

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))
