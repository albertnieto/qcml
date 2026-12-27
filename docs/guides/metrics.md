# Metrics

Accuracy is a poor summary when the classes are unbalanced or when mistakes of one
kind cost more. `qcml.metrics.compute_metrics(model, X, y, metrics)` computes many
metrics at once for any fitted scikit-learn style classifier, and the benchmark tools
accept the same names (`run_benchmark(metrics=...)`, `GridSearch(metrics=...)`,
`ModelEvaluator(metrics=...)`).

```python
from sklearn.svm import SVC

from qcml.data import generate_two_curves
from qcml.metrics import compute_metrics

X, y = generate_two_curves(80, 2, 3, 0.1, 0.01, random_state=0)
model = SVC().fit(X[:60], y[:60])
X_test, y_test = X[60:], y[60:]

scores = compute_metrics(
    model, X_test, y_test, ["accuracy", "balanced_accuracy", "f1", "roc_auc"]
)
```

## The metrics

For two classes, the **positive class** is the larger label (`1` for the labels `-1` and
`1`). "Higher is better" except where noted.

| Name | What it measures |
| --- | --- |
| `accuracy` | Share of correct predictions |
| `error_rate` | `1 - accuracy` (lower is better) |
| `balanced_accuracy` | Mean of the recall of every class: not fooled by unbalanced classes |
| `precision` | Of the points predicted positive, the share that are positive |
| `recall` | Of the positive points, the share that are found (also called sensitivity) |
| `specificity` | Of the negative points, the share that are found (two classes only) |
| `f1` | Harmonic mean of precision and recall |
| `f1_macro` | F1 averaged over the classes, each class counting the same |
| `precision_weighted`, `recall_weighted`, `f1_weighted` | The same, averaged over the classes weighted by class size |
| `jaccard` | Overlap of predicted and true positives: `TP / (TP + FP + FN)` |
| `matthews_corrcoef` | Correlation between prediction and truth, from -1 to 1; reliable for unbalanced classes |
| `cohen_kappa` | Agreement beyond chance, from -1 to 1 |
| `roc_auc` | Chance that a random positive point scores higher than a random negative one |
| `average_precision` | Area under the precision-recall curve (two classes) |
| `log_loss` | Penalty for confident wrong probabilities (lower is better) |
| `brier_score` | Mean squared error of the probabilities (lower is better; two classes) |

With **more than two classes**, `precision`, `recall`, `f1` and `jaccard` are the
weighted averages, `roc_auc` is one-vs-rest, and `specificity`, `average_precision` and
`brier_score` are `NaN`.

Any other name is passed to scikit-learn's `get_scorer`, so every scikit-learn scoring
name works too.

## Scores and probabilities

`roc_auc` and `average_precision` need a score for each point: `predict_proba` or, if the
model has none, `decision_function`. `log_loss` and `brier_score` read the number as a
probability, so they use `predict_proba` **only**: a model without it gets `NaN`, never a
number that would be wrong. A metric that cannot be computed is always `NaN` and
logged, not an error, so one missing metric does not stop a long benchmark.

## In the benchmark tools

```python
from qcml.bench import run_benchmark, summarize

results = run_benchmark(
    ["SVC"],
    ["two_curves"],
    seeds=range(5),
    metrics=("balanced_accuracy", "f1", "roc_auc", "matthews_corrcoef"),
)
summarize(results, metric="test_roc_auc")
```

`GridSearch(..., cv=3, metrics=("balanced_accuracy", "roc_auc"))` adds `test_<name>` entries
to `summary_`, and `ModelEvaluator(metrics=...)` returns them in `result["metrics"]`.

!!! note "The three metrics that were always reported"
    `ModelEvaluator` and `GridSearch` always reported `accuracy` and the **weighted**
    `f1_score` and `precision`, even for two classes. They still do, unchanged, so old
    results stay comparable. For that reason the name `precision` is refused in their
    `metrics=` argument (it would be a different number than the weighted one): ask for
    `precision_weighted` (the same number) or `precision_positive` (positive class only).
