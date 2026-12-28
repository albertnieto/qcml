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

"""The scikit-learn behaviour shared by the quantum classifiers."""

from __future__ import annotations

import functools
import re

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils import TransformerTags, check_array, check_X_y
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted

from qcml._validation import check_parameters
from qcml.bench.multiclass import OneVsRest

_FLOATS = [np.float64, np.float32]


class QuantumClassifier(ClassifierMixin, BaseEstimator):
    """Input checks, labels, more than two classes and pickling.

    A model implements ``_fit(X, y)`` with labels ``-1`` and ``1``,
    ``_predict_proba(X)`` with the columns in that order, and, if its
    prediction is not the more probable label, ``_predict(X)``.

    With more than two classes, one copy of the model is trained per class
    ("this class" or "another one"), stored in ``ovr_``; see
    :class:`qcml.bench.multiclass.OneVsRest`.
    """

    #: Attributes that hold compiled circuits. Python cannot save them, so they
    #: are left out of a pickle and built again by ``_rebuild``.
    _compiled: tuple[str, ...] = ("circuit", "forward", "chunked_forward")

    # Set by ``fit``. They live on the class so that ``__init__`` stores only the
    # settings, as scikit-learn requires.
    params_ = scaler = scaler2 = circuit = None
    n_qubits_ = n_features_ = n_qubits = n_visible = height_ = width_ = None

    #: The allowed values of settings that are one of a few words.
    _choices: dict[str, tuple] = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "transform" in vars(cls):
            cls.transform = _checked_transform(cls.transform)

    def __sklearn_tags__(self):
        # The models have ``transform`` (the data as the circuit sees it).
        tags = super().__sklearn_tags__()
        tags.transformer_tags = TransformerTags(preserves_dtype=[])
        return tags

    def fit(self, X, y):
        """Train the model.

        Args:
            X (array-like): Data of shape ``(n_samples, n_features)``, finite.
            y (array-like): One label per sample. Any labels with at least two
                different values; they are stored in ``classes_``.

        Returns:
            self

        Raises:
            ValueError: For NaN or infinite data, a single class, or a number of
                features the model cannot use.
        """
        check_parameters(self)
        vars(self).pop("n_features_in_", None)
        vars(self).pop("ovr_", None)
        X, y = check_X_y(X, y, dtype=_FLOATS)
        check_classification_targets(y)
        classes = np.unique(y)
        if len(classes) < 2:
            raise ValueError(
                f"{type(self).__name__} needs at least two classes, "
                f"got {classes.tolist()} in n_samples={len(y)}."
            )
        self._check_n_features(X.shape[1])
        if len(classes) == 2:
            self._in_fit = True
            try:
                self._fit(X, np.where(y == classes[1], 1, -1))
            except RuntimeError as error:  # JAX wraps errors from a backend
                wrong = re.search(
                    r"ValueError: (the backend .*check_backend)", str(error)
                )
                if wrong is None:
                    raise
                raise ValueError(wrong[1]) from error
            finally:
                del self._in_fit
        else:
            self.ovr_ = OneVsRest(clone(self)).fit(X, y)
        self.classes_ = classes
        self.n_features_in_ = X.shape[1]
        return self

    def fit_transform(self, X, y):
        """Fit the model, then return ``transform(X)``."""
        return self.fit(X, y).transform(X)

    def predict(self, X):
        """Predicted labels, taken from ``classes_``.

        Args:
            X (array-like): Data of shape ``(n_samples, n_features)``.

        Returns:
            np.ndarray: Labels of shape ``(n_samples,)``.
        """
        X = self._check_new(X)
        if "ovr_" in vars(self):
            return self.ovr_.predict(X)
        positive = np.asarray(self._predict(X)) == 1
        return self.classes_[positive.astype(int)]

    def predict_proba(self, X):
        """Probability of every class, one column per entry of ``classes_``.

        With more than two classes, these are the probabilities of "this class"
        of the models in ``ovr_``, divided by their sum.

        Args:
            X (array-like): Data of shape ``(n_samples, n_features)``.

        Returns:
            np.ndarray: Probabilities of shape ``(n_samples, n_classes)``.
        """
        X = self._check_new(X)
        if "ovr_" not in vars(self):
            return self._predict_proba(X)
        scores = np.clip(self.ovr_.decision_function(X), 0.0, None)
        total = scores.sum(axis=1, keepdims=True)
        uniform = np.full_like(scores, 1.0 / scores.shape[1])
        return np.divide(scores, total, out=uniform, where=total > 0)

    def _predict(self, X):
        return np.where(np.argmax(self._predict_proba(X), axis=1) == 1, 1, -1)

    def _check_n_features(self, n_features: int) -> None:
        """Raise ``ValueError`` if the model cannot use this many features."""

    def _check_new(self, X) -> np.ndarray:
        check_is_fitted(self)
        X = check_array(X, dtype=_FLOATS)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but {type(self).__name__} is "
                f"expecting {self.n_features_in_} features as input."
            )
        return X

    def __sklearn_is_fitted__(self) -> bool:
        return "n_features_in_" in vars(self)

    def __getstate__(self):
        state = dict(super().__getstate__())
        for name in self._compiled:
            if name in state:
                state[name] = None
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        if "n_features_in_" in state and "ovr_" not in state:
            self._rebuild()

    def _rebuild(self) -> None:
        """Build the compiled circuits of a fitted model again."""
        self.construct_model()


def _checked_transform(transform):
    """A fitted model checks what it is asked to transform."""

    @functools.wraps(transform)
    def wrapper(self, X, *args, **kwargs):
        if "n_features_in_" in vars(self):
            X = self._check_new(X)
            if "ovr_" in vars(self):  # every copy prepares the data alike
                self = self.ovr_.estimators_[0]
        elif self.params_ is None and not vars(self).get("_in_fit"):
            check_is_fitted(self)  # raises: there is nothing to transform with
        return transform(self, X, *args, **kwargs)

    return wrapper


def image_size(model, n_features: int, smallest: int) -> int:
    """The side of the square images with ``n_features`` pixels.

    Raises:
        ValueError: If ``n_features`` is not a square number of at least
            ``smallest * smallest``.
    """
    side = int(np.sqrt(n_features))
    if side * side != n_features or side < smallest:
        examples = ", ".join(str((smallest + i) ** 2) for i in range(3))
        raise ValueError(
            f"{type(model).__name__} reads every sample as a square image of at "
            f"least {smallest}x{smallest} pixels, so it needs {examples}, ... "
            f"features, got {n_features}."
        )
    return side
