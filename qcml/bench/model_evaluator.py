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

"""Train one model with one set of hyperparameters and score it."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score
from sklearn.model_selection import StratifiedKFold

METRICS = ("accuracy", "f1_score", "precision")


def _scores(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_score": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "precision": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
    }


class ModelEvaluator:
    """Fit a classifier and compute accuracy, weighted F1 and weighted precision.

    Args:
        use_jax (bool): Kept for backwards compatibility; not used.
    """

    def __init__(self, use_jax: bool = False):
        self.use_jax = use_jax

    def evaluate(
        self,
        classifier,
        params: dict[str, Any],
        X_train,
        y_train,
        X_val,
        y_val,
        trans_func: Callable | None = None,
        trans_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Fit ``classifier(**params)`` on the training data, score it on the
        validation data.

        If ``trans_func`` is given, the data first goes through
        ``trans_func(X_train, X_val, y_train, y_val, **trans_params)``, which
        must fit anything it learns on the training data only.

        Returns:
            dict: ``accuracy``, ``f1_score``, ``precision`` (on the validation
            data), ``execution_time`` in seconds (transformation, fit and
            predict) and the fitted ``model``.
        """
        start_time = time.time()

        if trans_func:
            X_train, X_val, y_train, y_val = trans_func(
                X_train, X_val, y_train, y_val, **(trans_params or {})
            )

        model = classifier(**params)
        model.fit(X_train, y_train)
        predictions = model.predict(X_val)

        return {
            **_scores(y_val, predictions),
            "execution_time": time.time() - start_time,
            "model": model,
        }

    def cross_validate(
        self,
        classifier,
        params: dict[str, Any],
        X,
        y,
        cv: int = 5,
        random_state: int | None = 42,
        trans_func: Callable | None = None,
        trans_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Score ``classifier(**params)`` with stratified k-fold cross-validation.

        The data is split into ``cv`` folds with the same class proportions.
        The model is trained ``cv`` times, each time on all folds but one, and
        scored on the fold left out. Any transformation is fitted inside each
        fold, so no information leaks from the scoring fold.

        Returns:
            dict: the mean of each metric over the folds (``accuracy``,
            ``f1_score``, ``precision``), their standard deviations
            (``accuracy_std``, ...), the per-fold accuracies (``fold_accuracies``)
            and the total ``execution_time``.
        """
        start_time = time.time()
        X, y = np.asarray(X), np.asarray(y)
        folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
        per_fold = []
        for train_idx, val_idx in folds.split(X, y):
            result = self.evaluate(
                classifier,
                params,
                X[train_idx],
                y[train_idx],
                X[val_idx],
                y[val_idx],
                trans_func,
                trans_params,
            )
            per_fold.append(result)

        summary: dict[str, Any] = {}
        for metric in METRICS:
            values = [r[metric] for r in per_fold]
            summary[metric] = float(np.mean(values))
            summary[f"{metric}_std"] = float(np.std(values))
        summary["fold_accuracies"] = [r["accuracy"] for r in per_fold]
        summary["execution_time"] = time.time() - start_time
        return summary
