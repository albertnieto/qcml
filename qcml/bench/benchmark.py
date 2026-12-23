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

"""Run many models on many datasets and seeds, and report mean ± std.

For every (dataset, seed) pair the data is generated with that seed and split
into a training and a test part (stratified, so both classes appear in both).
Each model then picks its settings by cross-validation on the training part
only, is refit on the whole training part, and is scored once on the test part.
The test part is never used to choose anything.

With ``outer_cv=k`` (nested cross-validation) there is no single split: the data
is cut into ``k`` parts, each part is the test part once, the settings are chosen
again on the other parts, and the ``k`` scores are averaged.

With ``task="regression"`` the targets are numbers instead of classes.

Example:
    >>> from qcml.bench.benchmark import run_benchmark, summarize
    >>> results = run_benchmark(
    ...     models={"SVC": ("SVC", {"C": [1, 10]})},
    ...     datasets={"lin": ("linearly_separable", {"n_features": 2, "margin": 0.1})},
    ...     seeds=[0, 1],
    ...     n_samples=60,
    ... )
    >>> summarize(results)["n_runs"].tolist()
    [2]
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    ParameterGrid,
    StratifiedKFold,
    train_test_split,
)

from qcml.bench.multiclass import OneVsRest, needs_one_vs_rest
from qcml.bench.record import update_record
from qcml.bench.statistics import holm, rank_models
from qcml.metrics import HIGHER_IS_BETTER, compute_metrics

logger = logging.getLogger(__name__)

__all__ = ["DATASETS", "run_benchmark", "summarize", "compare", "to_markdown", "main"]


def _generators() -> dict[str, Any]:
    from qcml import data

    return {
        "linearly_separable": data.generate_linearly_separable,
        "two_curves": data.generate_two_curves,
        "hidden_manifold": data.generate_hidden_manifold_model,
        "hyperplanes": data.generate_hyperplanes_parity,
    }


#: Names accepted for ``datasets``, with the generator arguments used when none
#: are given.
DATASETS: dict[str, dict[str, Any]] = {
    "linearly_separable": {"n_features": 2, "margin": 0.1},
    "two_curves": {"n_features": 2, "degree": 3, "offset": 0.1, "noise": 0.01},
    "hidden_manifold": {"n_features": 4, "manifold_dimension": 2},
    "hyperplanes": {"n_features": 4, "n_hyperplanes": 3, "dim_hyperplanes": 2},
}

#: Small grids used when only a model name is given.
DEFAULT_GRIDS: dict[str, dict[str, list]] = {
    "SVC": {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.1, 1]},
    "IQPKernelClassifier": {"C": [1, 10, 100], "repeats": [1, 2]},
    "LinearSVC": {"C": [0.1, 1, 10]},
    "RealSVFidelityKernelClassifier": {"C": [1, 10, 100]},
    "RealSVProjectedKernelClassifier": {"C": [1, 10, 100], "gamma_factor": [0.1, 1]},
    "RealSVAlignedKernelClassifier": {"C": [1, 10, 100]},
    "RealSVKernelPerceptron": {"max_iter": [20, 50]},
    "RealSVQuantumKitchenSinks": {"n_episodes": [10, 30], "C": [1, 10]},
    "RealSVReuploadingClassifier": {"n_layers": [2, 4], "learning_rate": [0.05, 0.1]},
    "RealSVVariationalClassifier": {"n_layers": [2, 4], "learning_rate": [0.05, 0.1]},
    "MLPClassifier": {"hidden_layer_sizes": [(16,), (32, 16)], "alpha": [1e-4, 1e-2]},
}


#: Grids for the scikit-learn regressors that can be named with
#: ``task="regression"``.
REGRESSION_GRIDS: dict[str, dict[str, list]] = {
    "SVR": {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.1, 1]},
    "KernelRidge": {"alpha": [1e-3, 1e-1, 1], "kernel": ["rbf"], "gamma": [0.1, 1]},
    "Ridge": {"alpha": [1e-3, 1e-1, 1, 10]},
    "RandomForestRegressor": {"n_estimators": [100], "max_depth": [None, 4]},
    "KNeighborsRegressor": {"n_neighbors": [3, 5, 11]},
    "DummyRegressor": {},
}


def _regressor(name: str):
    from sklearn.dummy import DummyRegressor
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.svm import SVR

    classes = (SVR, KernelRidge, Ridge, RandomForestRegressor)
    classes += (KNeighborsRegressor, DummyRegressor)
    return {c.__name__: c for c in classes}[name]()


_COLUMNS = [
    "model",
    "dataset",
    "seed",
    "test_score",
    "cv_score",
    "best_params",
    "n_settings",
    "error",
    "fit_seconds",
]


def _resolve_model(spec, task: str) -> tuple[Any, dict[str, list]]:
    """Turn ``"SVC"``, ``("SVC", grid)`` or ``(estimator, grid)`` into a pair."""
    import qcml.models as qm

    grid = None
    if isinstance(spec, tuple):
        spec, grid = spec
    regression = task == "regression"
    if isinstance(spec, str):
        name = spec
        if regression:
            if name not in REGRESSION_GRIDS:
                raise ValueError(
                    f"Unknown model {name!r}. Regression models by name: "
                    f"{sorted(REGRESSION_GRIDS)}; or pass an estimator."
                )
            estimator = _regressor(name)
        elif hasattr(qm, name):
            estimator = getattr(qm, name)()
        else:
            raise ValueError(f"Unknown model {name!r}: it is not in qcml.models.")
    else:
        name = type(spec).__name__
        estimator = spec
    if regression and not is_regressor(estimator):
        raise ValueError(f'{name} is not a regressor, but task="regression".')
    if not regression and is_regressor(estimator) and not is_classifier(estimator):
        raise ValueError(f'{name} is a regressor: use task="regression".')
    if grid is None:
        grid = (REGRESSION_GRIDS if regression else DEFAULT_GRIDS).get(name, {})
    return estimator, dict(grid)


def _encode_labels(X, y, name: str):
    X, y = np.asarray(X), np.asarray(y)
    classes, codes = np.unique(y, return_inverse=True)
    if len(classes) < 2:
        raise ValueError(f"Dataset {name!r} needs at least two classes, got {classes}.")
    # Quantum models need the labels -1 and 1 for two classes; more classes
    # become 0, 1, 2, ...
    return X, np.where(codes == 0, -1, 1) if len(classes) == 2 else codes


def _numeric_target(X, y, name: str):
    X, y = np.asarray(X), np.asarray(y, dtype=float)
    if y.ndim != 1 or not np.all(np.isfinite(y)):
        raise ValueError(f"Dataset {name!r} needs one finite number per sample.")
    return X, y


def _splits(X, y, task: str, seed: int, test_size: float, outer_cv: int | None):
    """``[(train_index, test_index), ...]`` for one seed."""
    classification = task == "classification"
    if outer_cv is None:
        train, test = train_test_split(
            np.arange(len(y)),
            test_size=test_size,
            random_state=seed,
            stratify=y if classification else None,
        )
        return [(train, test)]
    folds = StratifiedKFold if classification else KFold
    return list(folds(outer_cv, shuffle=True, random_state=seed).split(X, y))


def _fit_and_score(
    estimator,
    grid,
    X_train,
    y_train,
    X_test,
    y_test,
    *,
    task,
    seed,
    cv,
    scoring,
    n_jobs,
    metrics,
    budget,
) -> dict[str, Any]:
    """Choose the settings on the training part, then score the test part once."""
    combinations = list(ParameterGrid(grid))
    if budget is not None and len(combinations) > budget:
        chosen = np.random.default_rng(seed).choice(
            len(combinations), budget, replace=False
        )
        combinations = [combinations[i] for i in sorted(chosen)]
    prefix = ""
    model = clone(estimator)
    if "random_state" in model.get_params():
        model.set_params(random_state=seed)
    if (
        task == "classification"
        and len(np.unique(y_train)) > 2
        and needs_one_vs_rest(model)
    ):
        model = OneVsRest(model)
        prefix = "estimator__"
    candidates = [{prefix + k: [v] for k, v in c.items()} for c in combinations]
    search = GridSearchCV(
        model,
        candidates,
        cv=cv,
        scoring=scoring,
        n_jobs=n_jobs,
        error_score="raise",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        search.fit(X_train, y_train)
    extra = compute_metrics(search.best_estimator_, X_test, y_test, metrics)
    return {
        "test_score": float(search.score(X_test, y_test)),
        "cv_score": float(search.best_score_),
        "n_settings": len(candidates),
        "best_params": {
            k.removeprefix("estimator__"): v for k, v in search.best_params_.items()
        },
        **{f"test_{name}": value for name, value in extra.items()},
    }


def _make_data(label: str, spec, n_samples: int, seed: int, task: str):
    """Build ``(X, y)`` from a dataset spec.

    A spec is a generator name, ``(name, kwargs)``, a function
    ``f(n_samples, random_state) -> (X, y)``, or fixed arrays ``(X, y)``.
    Fixed arrays are used as they are: the seed only changes the split.
    """
    prepare = _numeric_target if task == "regression" else _encode_labels
    is_pair = isinstance(spec, tuple) and len(spec) == 2
    if is_pair and not isinstance(spec[0], str) and not callable(spec[0]):
        return prepare(spec[0], spec[1], label)
    if callable(spec):
        X, y = spec(n_samples=n_samples, random_state=seed)
        return prepare(X, y, label)
    name, params = spec if isinstance(spec, tuple) else (spec, DATASETS.get(spec, {}))
    generators = _generators()
    if name not in generators:
        raise ValueError(f"Unknown dataset {name!r}. Choose from {sorted(generators)}.")
    X, y = generators[name](n_samples=n_samples, random_state=seed, **params)
    return prepare(X, y, name)


def run_benchmark(
    models: Mapping[str, Any] | Sequence[str],
    datasets: Mapping[str, Any] | Sequence[str],
    seeds: Sequence[int] = (0, 1, 2),
    *,
    n_samples: int = 100,
    cv: int = 3,
    test_size: float = 0.25,
    n_jobs: int | None = None,
    scoring: str | None = None,
    results_path: str | os.PathLike | None = None,
    metrics: Sequence[str] = (),
    task: str = "classification",
    outer_cv: int | None = None,
    budget: int | None = None,
) -> pd.DataFrame:
    """Benchmark models on datasets, one row per (model, dataset, seed).

    Args:
        models: Model names from ``qcml.models`` (``["SVC", "IQPKernelClassifier"]``)
            or a dict ``{label: spec}``. A spec is a name, an estimator, or a
            ``(name_or_estimator, param_grid)`` pair. Without a grid, a small default
            grid is used if there is one; otherwise the model runs with its defaults.
        datasets: Dataset names (see :data:`DATASETS`) or a dict ``{label: spec}``.
            A spec is a name, ``(name, generator_kwargs)``, your own function
            ``f(n_samples, random_state) -> (X, y)``, or fixed arrays ``(X, y)``
            (then the seed changes only the train/test split). With more than two
            classes, the qcml quantum models are trained one-vs-rest (one model
            per class, see :class:`qcml.bench.multiclass.OneVsRest`).
        seeds: One run per seed. The seed sets the data, the split and the
            model's ``random_state`` (when the model has one).
        n_samples: Number of points generated per dataset.
        cv: Number of cross-validation folds used to choose settings on the
            training part.
        test_size: Fraction of the data held out for the final score.
        n_jobs: Parallel jobs for the cross-validation (``None``: one).
        scoring: Any scikit-learn scoring name used for the choice and the final
            score. Default: ``"accuracy"``, or ``"r2"`` for regression.
        metrics: Extra metrics computed on the test part, for example
            ``("balanced_accuracy", "f1", "roc_auc")``. See :mod:`qcml.metrics` for the
            names (any scikit-learn scoring name also works). Each adds a column
            ``test_<name>``. They are only reported; the settings are still chosen with
            ``scoring``. A metric a model cannot give (``roc_auc`` needs scores or
            probabilities) is ``NaN`` for that model.
        results_path: Optional CSV file. The table is saved there after every run, and
            runs already in the file (without an error) are not repeated, so a
            stopped benchmark continues where it stopped. The settings and library
            versions are saved next to it (``<name>.meta.json``); continuing with
            changed settings is an error.

        task: ``"classification"`` (default) or ``"regression"``. Regression
            takes your own data (arrays or a function) and the models in
            :data:`REGRESSION_GRIDS` by name, or any scikit-learn regressor.
        outer_cv: ``None`` (default): one train/test split per seed. A number
            ``k``: nested cross-validation with ``k`` outer folds (``test_size`` is
            ignored). ``test_score``, ``cv_score`` and the metrics are averages over
            the folds, and ``best_params`` lists the choice in each fold. It costs
            about ``k`` times more.

        budget: The most combinations of settings each model may try. A larger grid
            is sampled at random (the same way for the same seed), so no model wins
            only because it had more attempts. ``None``: try the whole grid. The
            column ``n_settings`` shows how many each run tried.

    Returns:
        A table with the columns ``model``, ``dataset``, ``seed``, ``test_score``,
        ``cv_score``, ``best_params``, ``n_settings`` and ``fit_seconds``. Failed runs are logged,
        kept in the table with ``NaN`` scores and the error text in ``error``.

    Raises:
        ValueError: For an unknown model or dataset name, or when ``results_path``
            holds runs made with other settings.
    """
    if task not in ("classification", "regression"):
        raise ValueError(
            f"task must be 'classification' or 'regression', got {task!r}."
        )
    if budget is not None and budget < 1:
        raise ValueError(f"budget must be at least 1, got {budget}.")
    if scoring is None:
        scoring = "accuracy" if task == "classification" else "r2"
    if not isinstance(models, Mapping):
        models = {m: m for m in models}
    if not isinstance(datasets, Mapping):
        datasets = {d: d for d in datasets}
    resolved = {label: _resolve_model(spec, task) for label, spec in models.items()}
    for ds_spec in datasets.values():  # fail early on a wrong name
        if isinstance(ds_spec, str) or (
            isinstance(ds_spec, tuple) and isinstance(ds_spec[0], str)
        ):
            name = ds_spec if isinstance(ds_spec, str) else ds_spec[0]
            if task == "regression":
                raise ValueError(
                    f"Dataset {name!r} has classes. For regression pass arrays or "
                    "a function."
                )
            if name not in _generators():
                raise ValueError(
                    f"Unknown dataset {name!r}. Choose from {sorted(_generators())}."
                )

    if results_path is not None:
        update_record(
            results_path,
            {
                "models": {label: list(pair) for label, pair in resolved.items()},
                "datasets": {
                    label: [spec, DATASETS.get(spec)] if isinstance(spec, str) else spec
                    for label, spec in datasets.items()
                },
                "n_samples": n_samples,
                "cv": cv,
                "test_size": test_size,
                "scoring": scoring,
                "metrics": list(metrics),
                "task": task,
                "outer_cv": outer_cv,
                "budget": budget,
            },
        )

    rows = []
    done: set[tuple] = set()
    if results_path is not None and os.path.exists(results_path):
        previous = pd.read_csv(results_path)
        previous["error"] = (
            previous["error"].astype(object).where(previous["error"].notna(), "")
        )
        previous = previous[previous["error"] == ""]
        rows = previous.to_dict("records")
        done = {(r["model"], r["dataset"], int(r["seed"])) for r in rows}
        logger.info("Resuming: %d runs already done", len(done))
    for ds_label, ds_spec in datasets.items():
        for seed in seeds:
            pending = [m for m in resolved if (m, ds_label, int(seed)) not in done]
            if not pending:
                continue
            try:
                X, y = _make_data(ds_label, ds_spec, n_samples, seed, task)
                splits = _splits(X, y, task, seed, test_size, outer_cv)
            except ValueError as exc:  # e.g. a generator that cannot make this seed
                logger.warning("%s (seed %s): no data: %s", ds_label, seed, exc)
                for label in pending:
                    rows.append(
                        {
                            "model": label,
                            "dataset": ds_label,
                            "seed": seed,
                            "test_score": np.nan,
                            "cv_score": np.nan,
                            "best_params": {},
                            "error": f"data generation failed: {exc}",
                            "fit_seconds": 0.0,
                        }
                    )
                if results_path is not None:
                    pd.DataFrame(rows).to_csv(results_path, index=False)
                continue
            for label, (estimator, grid) in resolved.items():
                if (label, ds_label, int(seed)) in done:
                    continue
                row = {"model": label, "dataset": ds_label, "seed": seed}
                start = time.perf_counter()
                try:
                    folds = [
                        _fit_and_score(
                            estimator,
                            grid,
                            X[train],
                            y[train],
                            X[test],
                            y[test],
                            task=task,
                            seed=seed,
                            cv=cv,
                            scoring=scoring,
                            n_jobs=n_jobs,
                            metrics=metrics,
                            budget=budget,
                        )
                        for train, test in splits
                    ]
                    if outer_cv is None:
                        row.update(folds[0], error="")
                    else:
                        best = [fold.pop("best_params") for fold in folds]
                        mean = {
                            k: float(np.mean([f[k] for f in folds])) for k in folds[0]
                        }
                        mean["n_settings"] = folds[0]["n_settings"]
                        row.update(mean, best_params=best, error="")
                except Exception as exc:  # keep going; report in the table
                    logger.warning(
                        "%s on %s (seed %s) failed: %s", label, ds_label, seed, exc
                    )
                    row.update(
                        test_score=np.nan,
                        cv_score=np.nan,
                        best_params={},
                        error=str(exc),
                    )
                row["fit_seconds"] = time.perf_counter() - start
                rows.append(row)
                if results_path is not None:
                    pd.DataFrame(rows).to_csv(results_path, index=False)
                logger.info(
                    "%s / %s / seed %s: %s", label, ds_label, seed, row["test_score"]
                )
    extra = [f"test_{name}" for name in metrics]
    return pd.DataFrame(rows, columns=_COLUMNS + extra)


def summarize(results: pd.DataFrame, metric: str = "test_score") -> pd.DataFrame:
    """Average the test score over seeds: one row per (dataset, model).

    ``metric`` is the column to average (``"test_score"``, or one of the extra
    ``test_<name>`` columns from ``run_benchmark(metrics=...)``). The columns are
    ``mean``, ``std`` (sample standard deviation over seeds, 0 when there is a single run), ``n_runs`` (runs that finished) and
    ``n_failed``.
    """
    ok = results["error"].eq("")
    grouped = results.assign(ok=ok).groupby(["dataset", "model"], sort=False)
    summary = grouped[metric].agg(mean="mean", std="std")
    summary["std"] = summary["std"].fillna(0.0)
    summary["n_runs"] = grouped["ok"].sum().astype(int)
    summary["n_failed"] = grouped["ok"].count().astype(int) - summary["n_runs"]
    summary["mean_fit_seconds"] = grouped["fit_seconds"].mean()
    if "n_settings" in results:
        summary["n_settings"] = grouped["n_settings"].max()
    summary = summary.reset_index()
    summary.attrs["metric"] = metric
    return summary


def compare(results: pd.DataFrame, model_a: str, model_b: str) -> pd.DataFrame:
    """Paired comparison of two models: one row per dataset.

    The runs of both models on the same dataset and seed see the same data and
    the same split, so their scores are paired. The columns are ``mean_diff``
    (mean of ``score_a - score_b``), ``wins_a``, ``wins_b``, ``ties``, ``n_pairs``
    and ``p_value`` of the two-sided Wilcoxon signed-rank test (``NaN`` when all
    differences are zero or there are fewer than 2 pairs). With ``n`` pairs the
    smallest possible p-value is ``2 / 2**n``, so you need at least 6 seeds to
    reach 0.05. ``p_holm`` is ``p_value`` corrected (Holm) for testing several
    datasets at once. To compare three or more models over many datasets, use
    :func:`~qcml.bench.statistics.rank_models`.

    Args:
        results: The table returned by :func:`run_benchmark`.
        model_a: Label of the first model.
        model_b: Label of the second model.

    Returns:
        One row per dataset.

    Raises:
        ValueError: If a label is not in ``results``.
    """
    from scipy.stats import wilcoxon

    for name in (model_a, model_b):
        if name not in set(results["model"]):
            raise ValueError(f"Model {name!r} is not in the results.")
    ok = results[results["error"] == ""]
    wide = ok.pivot_table(
        index=["dataset", "seed"], columns="model", values="test_score"
    ).dropna(subset=[model_a, model_b])
    rows = []
    for dataset, block in wide.groupby(level="dataset", sort=False):
        diff = (block[model_a] - block[model_b]).to_numpy()
        p_value = np.nan
        if len(diff) >= 2 and np.any(diff != 0):
            p_value = float(wilcoxon(diff).pvalue)
        rows.append(
            {
                "dataset": dataset,
                "mean_diff": float(diff.mean()),
                "wins_a": int((diff > 0).sum()),
                "wins_b": int((diff < 0).sum()),
                "ties": int((diff == 0).sum()),
                "n_pairs": len(diff),
                "p_value": p_value,
            }
        )
    table = pd.DataFrame(
        rows,
        columns=[
            "dataset",
            "mean_diff",
            "wins_a",
            "wins_b",
            "ties",
            "n_pairs",
            "p_value",
        ],
    )
    table["p_holm"] = holm(table["p_value"])
    return table


def to_markdown(summary: pd.DataFrame, digits: int = 3) -> str:
    """Format :func:`summarize` output as a markdown table: datasets in rows,
    models in columns, each cell ``mean ± std``. The best mean in each row is bold
    (the smallest for metrics where lower is better, such as ``log_loss``).
    """
    metric = summary.attrs.get("metric", "").removeprefix("test_")
    higher_is_better = HIGHER_IS_BETTER.get(metric, True)
    models = list(dict.fromkeys(summary["model"]))
    lines = [
        "| dataset | " + " | ".join(models) + " |",
        "|---|" + "---|" * len(models),
    ]
    for dataset, block in summary.groupby("dataset", sort=False):
        block = block.set_index("model")
        best = block["mean"].max() if higher_is_better else block["mean"].min()
        cells = []
        for m in models:
            if m not in block.index or block.loc[m, "n_runs"] == 0:
                cells.append("–")
                continue
            text = (
                f"{block.loc[m, 'mean']:.{digits}f} ± {block.loc[m, 'std']:.{digits}f}"
            )
            cells.append(f"**{text}**" if block.loc[m, "mean"] == best else text)
        lines.append(f"| {dataset} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _load_csv_dataset(path: str):
    arr = np.loadtxt(path, delimiter=",", ndmin=2)
    return arr[:, :-1], arr[:, -1]


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: ``python -m qcml.bench``."""
    parser = argparse.ArgumentParser(
        prog="python -m qcml.bench",
        description="Compare models on synthetic datasets and print mean ± std.",
    )
    parser.add_argument("--models", nargs="+", default=["SVC", "IQPKernelClassifier"])
    parser.add_argument("--datasets", nargs="+", default=["linearly_separable"])
    parser.add_argument("--seeds", type=int, default=3, help="number of seeds (0..N-1)")
    parser.add_argument("--n-samples", type=int, default=100)
    parser.add_argument("--cv", type=int, default=3)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument(
        "--task", choices=["classification", "regression"], default="classification"
    )
    parser.add_argument(
        "--budget", type=int, default=None, help="most settings each model may try"
    )
    parser.add_argument(
        "--rank",
        action="store_true",
        help="also rank 3 or more models over all datasets (Friedman, Nemenyi)",
    )
    parser.add_argument(
        "--outer-cv", type=int, default=None, help="nested cross-validation folds"
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=[],
        help="extra metrics on the test part, e.g. balanced_accuracy f1 roc_auc",
    )
    parser.add_argument(
        "--output",
        help="save the per-run table to this CSV file after every run; "
        "if the file exists, finished runs are skipped (resume)",
    )
    parser.add_argument(
        "--csv-data",
        nargs="+",
        default=[],
        metavar="FILE",
        help="your own datasets: comma-separated numbers, no header, last column = label",
    )
    parser.add_argument(
        "--markdown", action="store_true", help="print a markdown table instead"
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("A", "B"),
        help="also print a paired comparison of two models",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    datasets: dict[str, Any] = {} if args.csv_data else {d: d for d in args.datasets}
    for path in args.csv_data:
        datasets[os.path.basename(path)] = _load_csv_dataset(path)
    results = run_benchmark(
        args.models,
        datasets,
        seeds=range(args.seeds),
        n_samples=args.n_samples,
        cv=args.cv,
        n_jobs=args.n_jobs,
        results_path=args.output,
        metrics=args.metrics,
        task=args.task,
        outer_cv=args.outer_cv,
        budget=args.budget,
    )
    table = summarize(results)
    if args.markdown:
        sys.stdout.write(to_markdown(table) + "\n")
        return 1 if table["n_runs"].eq(0).any() else 0
    score = "test accuracy" if args.task == "classification" else "test r2"
    table[score] = [
        f"{m:.3f} ± {s:.3f}" for m, s in zip(table["mean"], table["std"], strict=True)
    ]
    cols = ["dataset", "model", score, "n_runs", "n_failed"]
    sys.stdout.write(table[cols].to_string(index=False) + "\n")
    for name in args.metrics:
        extra = summarize(results, metric=f"test_{name}")
        extra[name] = [
            f"{m:.3f} ± {s:.3f}"
            for m, s in zip(extra["mean"], extra["std"], strict=True)
        ]
        sys.stdout.write(
            "\n" + extra[["dataset", "model", name]].to_string(index=False) + "\n"
        )
    if args.rank:
        try:
            ranking = rank_models(results)
        except ValueError as exc:  # too few models or complete datasets
            sys.stdout.write(f"\nNo ranking: {exc}\n")
        else:
            sys.stdout.write(
                f"\nAverage rank over {ranking.n_datasets} datasets (1 is best)\n"
                f"{ranking.ranks.to_string()}\n"
                f"Friedman p-value: {ranking.friedman_p:.4f}\n"
                f"Critical difference (alpha {ranking.alpha}): "
                f"{ranking.critical_difference:.2f}\n"
            )
    if args.compare:
        sys.stdout.write(compare(results, *args.compare).to_string(index=False) + "\n")
    return 1 if table["n_runs"].eq(0).any() else 0


if __name__ == "__main__":
    raise SystemExit(main())
