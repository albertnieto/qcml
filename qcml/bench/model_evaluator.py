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

from qcml.metrics import compute_metrics

METRICS = ("accuracy", "f1_score", "precision")  # always reported (weighted averages)


def check_extra_metrics(metrics) -> tuple[str, ...]:
    """Validate the names of the extra metrics asked from ``ModelEvaluator``.

    ``accuracy`` is always reported, so it is dropped. ``precision`` and ``f1_score``
    are always reported as weighted averages, so asking for ``precision`` would be
    ambiguous: it is refused (use ``precision_weighted`` or ``precision_positive``).
    """
    names = [] if metrics is None else list(dict.fromkeys(metrics))
    if "precision" in names:
        raise ValueError(
            "'precision' is always reported as a weighted average. Ask for "
            "'precision_weighted' (the same number) or 'precision_positive' "
            "(positive class only)."
        )
    return tuple(n for n in names if n not in ("accuracy", "f1_score"))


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
        metrics: Extra metrics to compute on the validation data, by the names of
            :mod:`qcml.metrics` (for example ``("balanced_accuracy", "roc_auc")``).
            They are returned in the ``"metrics"`` entry of the result.
    """

    def __init__(self, use_jax: bool = False, metrics=None):
        self.use_jax = use_jax
        self.metrics = check_extra_metrics(metrics)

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
            data), the extra ``metrics`` if any were asked, ``execution_time`` in
            seconds (transformation, fit and predict) and the fitted ``model``.
        """
        start_time = time.time()

        if trans_func:
            X_train, X_val, y_train, y_val = trans_func(
                X_train, X_val, y_train, y_val, **(trans_params or {})
            )

        model = classifier(**params)
        model.fit(X_train, y_train)
        predictions = model.predict(X_val)

        result = {**_scores(y_val, predictions)}
        if self.metrics:
            result["metrics"] = compute_metrics(model, X_val, y_val, self.metrics)
        result["execution_time"] = time.time() - start_time
        result["model"] = model
        return result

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
        if self.metrics:
            summary["metrics"] = {
                name: {
                    "mean": float(np.nanmean([r["metrics"][name] for r in per_fold])),
                    "std": float(np.nanstd([r["metrics"][name] for r in per_fold])),
                }
                for name in self.metrics
            }
        summary["fold_accuracies"] = [r["accuracy"] for r in per_fold]
        summary["execution_time"] = time.time() - start_time
        return summary
