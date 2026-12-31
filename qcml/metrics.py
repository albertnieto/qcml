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

"""Classification metrics for benchmarking, for any scikit-learn style classifier.

``compute_metrics(model, X, y)`` returns a dictionary with the metrics you ask for.
Most take the predicted labels. Some need scores or probabilities (``roc_auc``,
``average_precision``: any score is fine, ``decision_function`` is used if there is no
``predict_proba``; ``log_loss``, ``brier_score``: probabilities from ``predict_proba``
only). A model without them gets ``NaN`` for those, never an error.

For two classes, the **positive class** is the larger label (``1`` when the labels are
``-1`` and ``1``; ``model.classes_[1]`` when the model has it). With more than two
classes, precision, recall and F1 are averaged over the classes (weighted by class size,
as in ``f1_weighted``; the names ``precision_weighted``, ``recall_weighted`` and
``f1_weighted`` give this weighted average also for two classes), ``roc_auc`` is one-vs-rest, and the metrics that only exist for two
classes (``specificity``, ``average_precision``, ``brier_score``) are ``NaN``.

Example:
    >>> import numpy as np
    >>> from sklearn.linear_model import LogisticRegression
    >>> X = np.array([[0.0], [1.0], [2.0], [3.0]])
    >>> y = np.array([-1, -1, 1, 1])
    >>> model = LogisticRegression().fit(X, y)
    >>> compute_metrics(model, X, y, ["accuracy", "specificity"])
    {'accuracy': 1.0, 'specificity': 1.0}

The metrics come from scikit-learn; the maximum mean discrepancy is the unbiased
estimate of Gretton et al. (2012), named from the literature; the paper was not read.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Callable, Sequence

import numpy as np
from scipy.spatial.distance import cdist
from sklearn import metrics as skm

logger = logging.getLogger(__name__)

__all__ = [
    "maximum_mean_discrepancy",
    "METRICS",
    "DEFAULT_METRICS",
    "HIGHER_IS_BETTER",
    "compute_metrics",
    "available_metrics",
]


def _average(n_classes: int) -> str:
    return "binary" if n_classes == 2 else "weighted"


def _labels_context(y_true, y_pred, classes):
    """Return ``(labels, pos_label)`` for sklearn: the positive class is the larger."""
    labels = np.unique(np.concatenate([np.asarray(y_true), np.asarray(y_pred)]))
    if classes is not None and len(classes) >= 2:
        labels = np.asarray(classes)
    return labels, (labels[1] if len(labels) == 2 else None)


# --- metrics from predicted labels -------------------------------------------------


def _accuracy(y, pred, labels, pos):
    return skm.accuracy_score(y, pred)


def _balanced_accuracy(y, pred, labels, pos):
    return skm.balanced_accuracy_score(y, pred)


def _precision(y, pred, labels, pos):
    return skm.precision_score(
        y, pred, labels=labels, pos_label=pos if pos is not None else 1,
        average=_average(len(labels)), zero_division=0,
    )  # fmt: skip


def _recall(y, pred, labels, pos):
    return skm.recall_score(
        y, pred, labels=labels, pos_label=pos if pos is not None else 1,
        average=_average(len(labels)), zero_division=0,
    )  # fmt: skip


def _f1(y, pred, labels, pos):
    return skm.f1_score(
        y, pred, labels=labels, pos_label=pos if pos is not None else 1,
        average=_average(len(labels)), zero_division=0,
    )  # fmt: skip


def _f1_macro(y, pred, labels, pos):
    return skm.f1_score(y, pred, labels=labels, average="macro", zero_division=0)


def _weighted(function):
    def wrapped(y, pred, labels, pos):
        return function(y, pred, labels=labels, average="weighted", zero_division=0)

    return wrapped


def _specificity(y, pred, labels, pos):
    """True negative rate: the share of the negative class that is found."""
    if len(labels) != 2:
        return np.nan
    return skm.recall_score(
        y, pred, labels=labels, pos_label=labels[0], zero_division=0
    )


def _mcc(y, pred, labels, pos):
    return skm.matthews_corrcoef(y, pred)


def _kappa(y, pred, labels, pos):
    return skm.cohen_kappa_score(y, pred)


def _jaccard(y, pred, labels, pos):
    return skm.jaccard_score(
        y, pred, labels=labels, pos_label=pos if pos is not None else 1,
        average=_average(len(labels)), zero_division=0,
    )  # fmt: skip


def _error_rate(y, pred, labels, pos):
    return 1.0 - skm.accuracy_score(y, pred)


# --- metrics from scores or probabilities -------------------------------------------


def _positive_scores(model, X, labels, probabilities_only):
    """Score of the positive class (2 classes), or ``None`` if the model has none.

    Ranking metrics (``roc_auc``) accept any score, so ``decision_function`` is a
    fallback. Metrics that read the number as a probability (``log_loss``,
    ``brier_score``) accept ``predict_proba`` only.
    """
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X))
        if proba.ndim == 2 and proba.shape[1] == len(labels):
            return proba if len(labels) > 2 else proba[:, 1]
    has_scores = hasattr(model, "decision_function") and len(labels) == 2
    if has_scores and not probabilities_only:
        return np.asarray(model.decision_function(X))
    return None


def _roc_auc(y, scores, labels, pos):
    if len(labels) == 2:
        return skm.roc_auc_score(y == pos, scores)
    return skm.roc_auc_score(y, scores, multi_class="ovr", labels=labels)


def _average_precision(y, scores, labels, pos):
    if len(labels) != 2:
        return np.nan
    return skm.average_precision_score(y == pos, scores)


def _log_loss(y, scores, labels, pos):
    proba = np.column_stack([1 - scores, scores]) if len(labels) == 2 else scores
    return skm.log_loss(y, np.clip(proba, 1e-15, 1 - 1e-15), labels=labels)


def _brier(y, scores, labels, pos):
    if len(labels) != 2:
        return np.nan
    return skm.brier_score_loss(y == pos, np.clip(scores, 0.0, 1.0))


#: name -> (function, needs_scores, higher_is_better)
_REGISTRY: dict[str, tuple[Callable, bool, bool]] = {
    "accuracy": (_accuracy, False, True),
    "balanced_accuracy": (_balanced_accuracy, False, True),
    "error_rate": (_error_rate, False, False),
    "precision": (_precision, False, True),
    "precision_positive": (_precision, False, True),
    "recall": (_recall, False, True),
    "specificity": (_specificity, False, True),
    "f1": (_f1, False, True),
    "f1_macro": (_f1_macro, False, True),
    "precision_weighted": (_weighted(skm.precision_score), False, True),
    "recall_weighted": (_weighted(skm.recall_score), False, True),
    "f1_weighted": (_weighted(skm.f1_score), False, True),
    "jaccard": (_jaccard, False, True),
    "matthews_corrcoef": (_mcc, False, True),
    "cohen_kappa": (_kappa, False, True),
    "roc_auc": (_roc_auc, True, True),
    "average_precision": (_average_precision, True, True),
    "log_loss": (_log_loss, True, False),
    "brier_score": (_brier, True, False),
}

_PROBABILITY_METRICS = {"log_loss", "brier_score"}

#: All metric names. ``HIGHER_IS_BETTER[name]`` tells which way is better.
METRICS: tuple[str, ...] = tuple(_REGISTRY)
HIGHER_IS_BETTER: dict[str, bool] = {k: v[2] for k, v in _REGISTRY.items()}
#: The metrics that ``GridSearch`` and ``ModelEvaluator`` report when none are named.
DEFAULT_METRICS: tuple[str, ...] = ("accuracy", "f1", "precision")


def available_metrics() -> list[str]:
    """Names accepted by :func:`compute_metrics`."""
    return list(METRICS)


def compute_metrics(
    model, X, y, metrics: Sequence[str] = DEFAULT_METRICS
) -> dict[str, float]:
    """Score a fitted classifier on ``(X, y)`` with the named metrics.

    Args:
        model: A fitted classifier with ``predict`` (and, for some metrics,
            ``predict_proba`` or ``decision_function``).
        X: Features.
        y: True labels.
        metrics: Names from :data:`METRICS`. Any other name is passed to
            ``sklearn.metrics.get_scorer`` (so every scikit-learn scoring name
            works); scorers that fail give ``NaN``.

    Returns:
        ``{name: value}``. A value is ``NaN`` when the model cannot give the metric
        (for example ``roc_auc`` without scores or probabilities), when the metric does
        not exist for this number of classes, or when it is undefined for these data
        (for example ``roc_auc`` when ``y`` has one class).
    """
    y = np.asarray(y)
    names = list(metrics)
    predictions = np.asarray(model.predict(X))
    labels, pos = _labels_context(y, predictions, getattr(model, "classes_", None))
    cache: dict[bool, np.ndarray | None] = {}
    out: dict[str, float] = {}
    for name in names:
        if name not in _REGISTRY:
            out[name] = _sklearn_scorer(name, model, X, y)
            continue
        function, needs_scores, _ = _REGISTRY[name]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if needs_scores:
                    proba_only = name in _PROBABILITY_METRICS
                    if proba_only not in cache:
                        cache[proba_only] = _positive_scores(
                            model, X, labels, proba_only
                        )
                    scores = cache[proba_only]
                    if scores is None:
                        out[name] = float("nan")
                        continue
                    out[name] = float(function(y, scores, labels, pos))
                else:
                    out[name] = float(function(y, predictions, labels, pos))
        except Exception as exc:
            logger.warning("Metric %s is not available: %s", name, exc)
            out[name] = float("nan")
    return out


def _sklearn_scorer(name: str, model, X, y) -> float:
    try:
        return float(skm.get_scorer(name)(model, X, y))
    except Exception as exc:
        logger.warning("Metric %r is not available: %s", name, exc)
        return float("nan")


def maximum_mean_discrepancy(X, Y, sigma=1.0) -> float:
    r"""How different two sets of samples are (0 for the same distribution).

    The unbiased estimate of the squared MMD (Gretton et al., 2012) with the
    Gaussian kernel :math:`k(a, b) = e^{-\|a-b\|^2 / 2\sigma^2}`:

    .. math::
        \overline{k(x, x')} + \overline{k(y, y')} - 2\,\overline{k(x, y)},

    where the first two means skip each point paired with itself. Because it is
    unbiased it can be slightly negative.

    Args:
        X: Samples of shape ``(n, n_features)``, ``n >= 2``.
        Y: Samples of shape ``(m, n_features)``, ``m >= 2``.
        sigma: Kernel width, or a list of widths whose estimates are averaged.

    Returns:
        float: The estimate.

    Raises:
        ValueError: If a set has fewer than two samples or a width is not
            positive.

    Example:
        >>> X = [[0.0], [1.0], [0.0], [1.0]]
        >>> Y = [[5.0], [6.0], [5.0], [6.0]]
        >>> maximum_mean_discrepancy(X, Y) > 1
        True
    """
    X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    sigmas = np.atleast_1d(np.asarray(sigma, dtype=float))
    if len(X) < 2 or len(Y) < 2:
        raise ValueError("Each set needs at least two samples.")
    if np.any(sigmas <= 0):
        raise ValueError("sigma must be positive.")
    xx, yy, xy = (cdist(a, b, "sqeuclidean") for a, b in ((X, X), (Y, Y), (X, Y)))
    values = []
    for s in sigmas:
        k_xx, k_yy, k_xy = (np.exp(-d / (2 * s**2)) for d in (xx, yy, xy))
        values.append(
            (k_xx.sum() - np.trace(k_xx)) / (len(X) * (len(X) - 1))
            + (k_yy.sum() - np.trace(k_yy)) / (len(Y) * (len(Y) - 1))
            - 2 * k_xy.mean()
        )
    return float(np.mean(values))
