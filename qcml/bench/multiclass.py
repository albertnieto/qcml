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

"""One-vs-rest for the models that only handle two classes."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils import get_tags

__all__ = ["OneVsRest", "needs_one_vs_rest"]

# Classes defined in these modules are written for two classes.
_TWO_CLASS_MODULES = (
    "qcml.models.quantum.",
    "qcml.models.classical.kernel_perceptron",
    "qcml.models.classical.perceptron",
    "qcml.models.classical.kernel_mlp",
)


def needs_one_vs_rest(estimator) -> bool:
    """Whether ``estimator`` is a model that only does two classes.

    Those are some of qcml's own, and any estimator whose scikit-learn tags say
    ``classifier_tags.multi_class = False``.
    """
    tags = get_tags(estimator).classifier_tags
    if tags is not None and not tags.multi_class:
        return True
    return any(
        cls.__module__.startswith(_TWO_CLASS_MODULES) for cls in type(estimator).__mro__
    )


class OneVsRest(ClassifierMixin, BaseEstimator):
    """Train one "this class (1) or not (-1)" copy of ``estimator`` per class.

    The predicted class is the one whose model gives the highest score
    (``decision_function``, or the probability of label 1). scikit-learn has
    ``OneVsRestClassifier``, but it trains on the labels 0 and 1, and the quantum
    models need -1 and 1.
    """

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.estimators_ = [
            clone(self.estimator).fit(X, np.where(y == label, 1, -1))
            for label in self.classes_
        ]
        return self

    def decision_function(self, X):
        """Scores with shape ``(n_samples, n_classes)``."""
        return np.column_stack([_score_of_one(m, X) for m in self.estimators_])

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


def _score_of_one(model, X) -> np.ndarray:
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X)).ravel()
    if hasattr(model, "predict_proba"):
        column = list(model.classes_).index(1)
        return np.asarray(model.predict_proba(X))[:, column]
    raise ValueError(
        f"{type(model).__name__} gives no scores or probabilities, so it cannot be "
        "used with more than two classes."
    )
