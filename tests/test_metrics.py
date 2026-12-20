"""Tests for qcml.metrics, checked against scikit-learn."""

import numpy as np
import pytest
from sklearn import metrics as skm
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from qcml.metrics import (
    DEFAULT_METRICS,
    HIGHER_IS_BETTER,
    METRICS,
    available_metrics,
    compute_metrics,
)


def _binary(labels=(-1, 1), n=80, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = np.where(X[:, 0] + 0.7 * rng.normal(size=n) > 0, labels[1], labels[0])
    return X, y


@pytest.mark.parametrize("labels", [(-1, 1), (0, 1), (3, 7)])
def test_binary_metrics_match_scikit_learn(labels):
    X, y = _binary(labels)
    model = LogisticRegression().fit(X, y)
    pred = model.predict(X)
    pos = labels[1]
    scores = model.predict_proba(X)[:, 1]
    got = compute_metrics(model, X, y, METRICS)
    expected = {
        "accuracy": skm.accuracy_score(y, pred),
        "balanced_accuracy": skm.balanced_accuracy_score(y, pred),
        "error_rate": 1 - skm.accuracy_score(y, pred),
        "precision": skm.precision_score(y, pred, pos_label=pos),
        "precision_positive": skm.precision_score(y, pred, pos_label=pos),
        "recall": skm.recall_score(y, pred, pos_label=pos),
        "specificity": skm.recall_score(y, pred, pos_label=labels[0]),
        "f1": skm.f1_score(y, pred, pos_label=pos),
        "f1_macro": skm.f1_score(y, pred, average="macro"),
        "f1_weighted": skm.f1_score(y, pred, average="weighted"),
        "precision_weighted": skm.precision_score(y, pred, average="weighted"),
        "recall_weighted": skm.recall_score(y, pred, average="weighted"),
        "jaccard": skm.jaccard_score(y, pred, pos_label=pos),
        "matthews_corrcoef": skm.matthews_corrcoef(y, pred),
        "cohen_kappa": skm.cohen_kappa_score(y, pred),
        "roc_auc": skm.roc_auc_score(y == pos, scores),
        "average_precision": skm.average_precision_score(y == pos, scores),
        "log_loss": skm.log_loss(y, np.column_stack([1 - scores, scores])),
        "brier_score": skm.brier_score_loss(y == pos, scores),
    }
    assert set(expected) == set(METRICS)
    for name, value in expected.items():
        assert got[name] == pytest.approx(value), name


def test_ranking_metrics_use_decision_values_but_probability_metrics_do_not():
    X, y = _binary()
    model = SVC().fit(X, y)  # decision_function, but no predict_proba
    got = compute_metrics(
        model, X, y, ["roc_auc", "average_precision", "log_loss", "brier_score"]
    )
    scores = model.decision_function(X)
    assert got["roc_auc"] == pytest.approx(skm.roc_auc_score(y, scores))
    assert got["average_precision"] == pytest.approx(
        skm.average_precision_score(y, scores)
    )
    # decision values are not probabilities: no number is better than a wrong one
    assert np.isnan(got["log_loss"])
    assert np.isnan(got["brier_score"])


def test_a_model_without_scores_gives_nan_not_an_error():
    class OnlyPredict(ClassifierMixin, BaseEstimator):
        def fit(self, X, y):
            self.classes_ = np.unique(y)
            return self

        def predict(self, X):
            return np.where(np.asarray(X)[:, 0] > 0, 1, -1)

    X, y = _binary()
    got = compute_metrics(
        OnlyPredict().fit(X, y), X, y, ["accuracy", "roc_auc", "brier_score"]
    )
    assert got["accuracy"] > 0.5
    assert np.isnan(got["roc_auc"])
    assert np.isnan(got["brier_score"])


def test_multiclass_uses_weighted_averages_and_one_vs_rest_auc():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(150, 4))
    y = np.digitize(X[:, 0] + 0.3 * rng.normal(size=150), [-0.5, 0.5])
    model = LogisticRegression().fit(X, y)
    pred = model.predict(X)
    got = compute_metrics(
        model,
        X,
        y,
        ["precision", "recall", "f1", "roc_auc", "specificity", "brier_score"],
    )
    assert got["precision"] == pytest.approx(
        skm.precision_score(y, pred, average="weighted")
    )
    assert got["recall"] == pytest.approx(skm.recall_score(y, pred, average="weighted"))
    assert got["f1"] == pytest.approx(skm.f1_score(y, pred, average="weighted"))
    assert got["roc_auc"] == pytest.approx(
        skm.roc_auc_score(y, model.predict_proba(X), multi_class="ovr")
    )
    assert np.isnan(got["specificity"])
    assert np.isnan(got["brier_score"])


def test_unknown_names_fall_back_to_scikit_learn_scorers():
    X, y = _binary()
    model = LogisticRegression().fit(X, y)
    got = compute_metrics(model, X, y, ["neg_log_loss", "no_such_metric"])
    assert got["neg_log_loss"] < 0
    assert np.isnan(got["no_such_metric"])


def test_single_class_labels_are_nan_for_roc_auc():
    X, y = _binary()
    model = LogisticRegression().fit(X, y)
    only_positive = np.ones(len(y), dtype=int)
    got = compute_metrics(model, X, only_positive, ["roc_auc", "accuracy"])
    assert np.isnan(got["roc_auc"])
    assert 0 <= got["accuracy"] <= 1


def test_registry_is_consistent():
    assert set(HIGHER_IS_BETTER) == set(METRICS) == set(available_metrics())
    assert set(DEFAULT_METRICS) <= set(METRICS)
    assert not HIGHER_IS_BETTER["log_loss"]
    assert not HIGHER_IS_BETTER["error_rate"]
