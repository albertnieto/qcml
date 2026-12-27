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
import json
import logging
import numbers
import os
import sys
import time
import warnings
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import get_scorer_names
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    ParameterGrid,
    StratifiedKFold,
    TimeSeriesSplit,
    check_cv,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from qcml.backends import get_backend
from qcml.bench.cost import CountingBackend, PeakMemory
from qcml.bench.multiclass import OneVsRest, needs_one_vs_rest
from qcml.bench.record import describe, update_record
from qcml.bench.statistics import holm, rank_models
from qcml.bench.workers import run_in_workers
from qcml.data.registry import REGISTRY, REGRESSION_REGISTRY
from qcml.metrics import HIGHER_IS_BETTER, METRICS, compute_metrics

logger = logging.getLogger(__name__)

__all__ = [
    "DATASETS",
    "REGRESSION_DATASETS",
    "FEATURE_SCALINGS",
    "run_benchmark",
    "learning_curve",
    "summarize",
    "compare",
    "to_markdown",
    "main",
]


def _registry(task: str) -> dict[str, Any]:
    return REGRESSION_REGISTRY if task == "regression" else REGISTRY


#: Names accepted for ``datasets``, with the generator arguments used when none
#: are given. See :func:`qcml.data.list_datasets`. Regression datasets are in
#: :data:`REGRESSION_DATASETS`.
DATASETS: dict[str, dict[str, Any]] = {
    name: dict(info.defaults) for name, info in REGISTRY.items()
}
#: The same for ``task="regression"``.
REGRESSION_DATASETS: dict[str, dict[str, Any]] = {
    name: dict(info.defaults) for name, info in REGRESSION_REGISTRY.items()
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


#: scikit-learn classifiers that can be named like the models in
#: ``qcml.models``, so quantum models face strong classical opponents.
CLASSICAL_BASELINES = (
    "LogisticRegression",
    "KNeighborsClassifier",
    "RandomForestClassifier",
    "GradientBoostingClassifier",
)

DEFAULT_GRIDS.update(
    {
        # scikit-learn 1.10 replaced C by alpha = 1 / C
        "LogisticRegression": (
            {"alpha": [10, 1, 0.1, 0.01]}
            if "alpha" in LogisticRegression().get_params()
            else {"C": [0.1, 1, 10, 100]}
        ),
        "KNeighborsClassifier": {"n_neighbors": [3, 5, 11]},
        "RandomForestClassifier": {"n_estimators": [100], "max_depth": [None, 4]},
        "GradientBoostingClassifier": {
            "learning_rate": [0.05, 0.2],
            "max_depth": [2, 3],
        },
    }
)


def _baseline(name: str):
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier

    classes = (
        LogisticRegression,
        KNeighborsClassifier,
        RandomForestClassifier,
        GradientBoostingClassifier,
    )
    return {c.__name__: c for c in classes}[name]()


#: Grids for the scikit-learn regressors that can be named with
#: ``task="regression"``.
REGRESSION_GRIDS: dict[str, dict[str, list]] = {
    "SVR": {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.1, 1]},
    "KernelRidge": {"alpha": [1e-3, 1e-1, 1], "kernel": ["rbf"], "gamma": [0.1, 1]},
    "Ridge": {"alpha": [1e-3, 1e-1, 1, 10]},
    "RandomForestRegressor": {"n_estimators": [100], "max_depth": [None, 4]},
    "KNeighborsRegressor": {"n_neighbors": [3, 5, 11]},
    "DummyRegressor": {},
    "QuantumKernelRidge": {"alpha": [1e-3, 1e-1], "scaling": [0.5, 1.0]},
    "QuantumSVR": {"C": [1, 10], "scaling": [0.5, 1.0]},
    "QuantumGaussianProcess": {"noise": [1e-3, 1e-1], "scaling": [0.5, 1.0]},
    "QuantumNeuralNetworkRegressor": {"n_layers": [1, 3]},
}


def _regressor(name: str):
    from sklearn.dummy import DummyRegressor
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.svm import SVR

    from qcml.models.classical.kernel_models import KernelRidgeCustom

    classes = (SVR, Ridge, RandomForestRegressor, KNeighborsRegressor, DummyRegressor)
    models = {c.__name__: c for c in classes}
    # sklearn's KernelRidge has no intercept: it pulls predictions towards 0
    models["KernelRidge"] = KernelRidgeCustom
    if name not in models:  # the quantum regressors
        import qcml.models as qm

        return getattr(qm, name)()
    return models[name]()


#: Names for the ``feature_scaling`` setting. The scaler is fitted on training
#: data only: ``standard`` gives mean 0 and variance 1, ``minmax`` the range
#: [0, 1] and ``angle`` the range [0, pi] (useful for rotation angles).
FEATURE_SCALINGS = {
    "none": "passthrough",
    "standard": StandardScaler(),
    "minmax": MinMaxScaler(),
    "angle": MinMaxScaler(feature_range=(0.0, np.pi)),
}


def _scaler(value):
    """The transformer for a ``feature_scaling`` value (a name or a transformer)."""
    if isinstance(value, str):
        if value not in FEATURE_SCALINGS:
            raise ValueError(
                f"Unknown feature_scaling {value!r}. Choose from "
                f"{sorted(FEATURE_SCALINGS)} or pass a transformer."
            )
        value = FEATURE_SCALINGS[value]
    return value if isinstance(value, str) else clone(value)


def _nested_order(index, y, seed: int, classification: bool) -> np.ndarray:
    """A random order whose first ``n`` entries keep the class proportions."""
    index = np.random.default_rng(seed).permutation(index)
    if not classification:
        return index
    position = np.empty(len(index))
    for label in np.unique(y[index]):
        members = np.flatnonzero(y[index] == label)
        position[members] = (np.arange(len(members)) + 0.5) / len(members)
    return index[np.argsort(position, kind="stable")]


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
#: The columns that ``cost=True`` adds.
COST_COLUMNS = [
    "predict_seconds",
    "peak_memory_mb",
    "circuit_runs",
    "n_qubits",
    "n_gates",
    "shots",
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
        elif name in CLASSICAL_BASELINES:
            estimator = _baseline(name)
        elif hasattr(qm, name):
            estimator = getattr(qm, name)()
        else:
            raise ValueError(
                f"Unknown model {name!r}: it is not in qcml.models or one of "
                f"{list(CLASSICAL_BASELINES)}."
            )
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


def _backend_parameters(estimator) -> list[str]:
    """The ``backend`` parameters of the qcml parts of ``estimator``."""
    params = estimator.get_params(deep=True)
    keys = []
    for key in params:
        owner_key, _, name = key.rpartition("__")
        owner = params[owner_key] if owner_key else estimator
        if name == "backend" and type(owner).__module__.startswith("qcml."):
            keys.append(key)
    return keys


def _on_backend(estimator, backend):
    """A copy of ``estimator`` whose qcml quantum models run on ``backend``."""
    changes = dict.fromkeys(_backend_parameters(estimator), backend)
    if not changes:
        logger.info("%s does not use a backend", type(estimator).__name__)
        return estimator
    return clone(estimator).set_params(**changes)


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


def _splits(
    X,
    y,
    task: str,
    seed: int,
    test_size: float,
    outer_cv: int | None,
    n_train,
    ordered: bool = False,
):
    """``[(train_index, test_index), ...]`` for one seed.

    With ``ordered`` the samples are in time order: every test sample comes
    after every training sample.
    """
    classification = task == "classification"
    if ordered:
        if outer_cv is None:
            index = np.arange(len(y))
            splits = [train_test_split(index, test_size=test_size, shuffle=False)]
        else:
            splits = list(TimeSeriesSplit(outer_cv).split(X))
    elif outer_cv is None:
        train, test = train_test_split(
            np.arange(len(y)),
            test_size=test_size,
            random_state=seed,
            stratify=y if classification else None,
        )
        splits = [(train, test)]
    else:
        folds = StratifiedKFold if classification else KFold
        splitter = folds(outer_cv, shuffle=True, random_state=seed)
        splits = list(splitter.split(X, y))
    if n_train is None:
        return splits
    smallest = min(len(train) for train, _ in splits)
    if n_train > smallest:
        raise ValueError(f"n_train={n_train}, but only {smallest} training samples.")
    if ordered:  # the latest samples before the test part
        return [(train[-n_train:], test) for train, test in splits]
    return [
        (_nested_order(train, y, seed, classification)[:n_train], test)
        for train, test in splits
    ]


def _that_fit(combinations: list[dict], folds, X, y, classification: bool) -> list:
    """Without the settings that ask for more neighbours than a fold has samples."""
    splits = check_cv(folds, y, classifier=classification).split(X, y)
    smallest = min(len(train) for train, _ in splits)
    possible = [
        combination
        for combination in combinations
        if all(
            value <= smallest
            for key, value in combination.items()
            if key.endswith("n_neighbors") and isinstance(value, numbers.Integral)
        )
    ]
    if possible and len(possible) < len(combinations):
        logger.info(
            "%d settings need more neighbours than the %d samples of a fold: skipped",
            len(combinations) - len(possible),
            smallest,
        )
    return possible or combinations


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
    nested,
    cost=False,
    search_method="grid",
    ordered=False,
) -> dict[str, Any]:
    """Choose the settings on the training part, then score the test part once."""
    combinations = list(ParameterGrid(grid))
    folds = TimeSeriesSplit(cv) if ordered else cv  # never learn from the future
    if any(key.endswith("n_neighbors") for c in combinations for key in c):
        combinations = _that_fit(
            combinations, folds, X_train, y_train, task == "classification"
        )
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
    scaled = any("feature_scaling" in c for c in combinations)
    if scaled:
        model = Pipeline([("scale", "passthrough"), ("model", model)])
        prefix = "model__" + prefix
    candidates = []
    for combination in combinations:
        candidate = {
            prefix + k: [v] for k, v in combination.items() if k != "feature_scaling"
        }
        if scaled:
            candidate["scale"] = [_scaler(combination.get("feature_scaling", "none"))]
        candidates.append(candidate)
    shared = {
        "cv": folds,
        "scoring": scoring,
        "n_jobs": n_jobs,
        "error_score": "raise",
    }
    if search_method == "halving":
        from qcml.bench.halving import HalvingSearch

        # scikit-learn's smallest first round, which very small data cannot fill
        classes = len(np.unique(y_train)) if task == "classification" else 1
        too_few = len(y_train) < cv * 2 * classes
        search = HalvingSearch(
            model,
            candidates,
            classification=task == "classification",
            ordered=ordered,
            random_state=seed,
            min_resources=len(y_train) if too_few else "exhaust",
            **shared,
        )
    else:
        search = GridSearchCV(model, candidates, **shared)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        search.fit(X_train, y_train)
    start = time.perf_counter()
    score = float(search.score(X_test, y_test))
    timing = {"predict_seconds": time.perf_counter() - start} if cost else {}
    extra = compute_metrics(search.best_estimator_, X_test, y_test, metrics)
    return {
        **timing,
        "test_score": score,
        "cv_score": float(search.best_score_),
        "n_settings": len(candidates),
        "best_params": combinations[_chosen(search.best_params_, candidates)],
        **{f"test_{name}": value for name, value in extra.items()},
    }


def _chosen(best: dict, candidates: list[dict]) -> int:
    """Which candidate the search picked (its own numbering depends on the method)."""
    for number, candidate in enumerate(candidates):
        if candidate.keys() == best.keys() and all(
            candidate[key][0] is value for key, value in best.items()
        ):
            return number
    raise RuntimeError(f"the search returned unknown settings: {best}")


def _run_one(estimator, grid, X, y, splits, options) -> dict[str, Any]:
    """All outer splits of one (model, dataset, seed). Errors are returned."""
    start = time.perf_counter()
    spent: dict[str, float] = {}
    try:
        counter = None
        if options.get("cost"):
            keys = _backend_parameters(estimator)
            inner = estimator.get_params(deep=True)[keys[0]] if keys else None
            if inner is not None:  # None: the model's own simulation
                counter = CountingBackend(inner)
                estimator = _on_backend(estimator, counter)
            used = getattr(inner, "shots_used", None)
        with PeakMemory() if options.get("cost") else nullcontext() as memory:
            folds = [
                _fit_and_score(
                    estimator, grid, X[train], y[train], X[test], y[test], **options
                )
                for train, test in splits
            ]
        if options.get("cost"):
            seconds = sum(fold.pop("predict_seconds") for fold in folds)
            spent = {"predict_seconds": seconds, "peak_memory_mb": memory.megabytes}
            if counter is not None:
                for name in ("circuit_runs", "n_qubits", "n_gates"):
                    spent[name] = getattr(counter, name)
            if counter is not None and used is not None:
                spent["shots"] = counter.inner.shots_used - used
        if len(folds) == 1 and not options["nested"]:
            out = dict(folds[0], error="")
        else:
            best = [fold.pop("best_params") for fold in folds]
            mean = {k: float(np.mean([f[k] for f in folds])) for k in folds[0]}
            mean["n_settings"] = folds[0]["n_settings"]
            out = dict(mean, best_params=best, error="")
    except Exception as exc:  # keep going; report in the table
        out = _failed(str(exc))
    out.update(spent)
    out["fit_seconds"] = time.perf_counter() - start
    return out


def _failed(message: str) -> dict[str, Any]:
    return {
        "test_score": np.nan,
        "cv_score": np.nan,
        "best_params": {},
        "error": message,
    }


def _save(rows: list, path) -> None:
    """Write the table so that a crash never leaves half a file."""
    temporary = f"{path}.tmp"
    table = pd.DataFrame(rows)
    if "best_params" in table:  # JSON; rows read back from a file are text
        table["best_params"] = table["best_params"].map(
            lambda v: v if isinstance(v, str) else json.dumps(describe(v))
        )
    table.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _unknown_dataset(name: str, task: str) -> str:
    message = (
        f"Unknown dataset {name!r}. For {task} choose from {sorted(_registry(task))}."
    )
    if task == "regression" and name in REGISTRY:
        message = f"Dataset {name!r} has classes, not numbers to predict. " + message
    return message


def _is_ordered(spec, task: str) -> bool:
    """Whether a dataset spec names a time series."""
    name = spec[0] if isinstance(spec, tuple) else spec
    info = _registry(task).get(name) if isinstance(name, str) else None
    return info is not None and info.ordered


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
    registry = _registry(task)
    name, params = spec if isinstance(spec, tuple) else (spec, None)
    if name not in registry:
        raise ValueError(_unknown_dataset(name, task))
    if params is None:
        params = registry[name].defaults
    X, y = registry[name].generator(n_samples=n_samples, random_state=seed, **params)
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
    feature_scaling: str | Sequence[str] | None = None,
    n_train: int | None = None,
    n_workers: int | None = None,
    time_limit: float | None = None,
    backend=None,
    cost: bool = False,
    search: str = "grid",
    ordered: bool = False,
    shard: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """Benchmark models on datasets, one row per (model, dataset, seed).

    Args:
        models: Model names from ``qcml.models`` (``["SVC", "IQPKernelClassifier"]``)
            or a dict ``{label: spec}``. A spec is a name, an estimator, or a
            ``(name_or_estimator, param_grid)`` pair. Without a grid, a small default
            grid is used if there is one; otherwise the model runs with its defaults.
        datasets: Dataset names (see :func:`qcml.data.list_datasets`) or a dict ``{label: spec}``.
            A spec is a name, ``(name, generator_kwargs)``, your own function
            ``f(n_samples, random_state) -> (X, y)``, or fixed arrays ``(X, y)``
            (then the seed changes only the train/test split). With more than two
            classes, the qcml quantum models are trained one-vs-rest (one model
            per class, see :class:`qcml.bench.multiclass.OneVsRest`).
        seeds: One run per seed; a number ``n`` means the seeds ``0`` to
            ``n - 1``. The seed sets the data, the split and the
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
            takes the datasets in :data:`REGRESSION_DATASETS` or your own, and the
            models in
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

        feature_scaling: Ways to scale the features, offered to every model as one
            more setting chosen by cross-validation: names from
            :data:`FEATURE_SCALINGS` or scikit-learn transformers. A model's grid
            may also have its own ``"feature_scaling"`` list. ``None``: the data is
            used as it is.
        n_train: Train on only this many samples of the training part. The test
            part stays the same, and a larger ``n_train`` contains the smaller
            ones. See :func:`learning_curve`.
        n_workers: Run this many (model, dataset, seed) runs at the same time, each
            in its own process.
        time_limit: Seconds allowed for one run (the whole search for one model,
            dataset and seed). A slower run is stopped and reported as failed; it
            is tried again when you continue from ``results_path``. Runs then
            happen in separate processes.
        backend: Run the circuits of every qcml quantum model on this backend
            (``"pennylane"``, ``"qiskit"``, or your own). Classical models run as
            usual. The scores are the same as without it, apart from rounding.
            ``None``: each model's own simulation.
        cost: Also measure what each run costs, adding the columns
            ``predict_seconds`` (time to score the test part),
            ``peak_memory_mb`` (growth of the process's memory; Linux only),
            and, for models on a ``backend``, ``circuit_runs``, ``n_qubits``,
            ``n_gates`` (largest circuit) and, on a
            :class:`~qcml.hardware.HardwareBackend`, ``shots``. With
            ``outer_cv``, times and counts are totals over the folds. A model's
            own simulation cannot be watched: use ``backend="pennylane"`` to
            count its circuits. Scores are not changed.
        search: How settings are chosen. ``"grid"``: every combination is
            cross-validated on the whole training part. ``"halving"``:
            successive halving (:class:`~sklearn.model_selection.
            HalvingGridSearchCV`): every combination is tried on a small part of
            the training data, the best third moves on to three times more data,
            and so on. Much cheaper for large grids, but it can drop a
            combination that only does well with more data, and ``cv_score`` is
            that of the last round.
        ordered: The samples of **every** dataset are in time order: the test
            part is the last ``test_size`` of them and cross-validation is
            :class:`~sklearn.model_selection.TimeSeriesSplit`, so no model learns
            from the future. The time series datasets (``narma``,
            ``mackey_glass``, ``lorenz``) are always treated this way. With
            ``n_train`` the latest training samples are kept.
        shard: ``(number, count)``: do only part ``number`` (from 1) of
            ``count`` of the runs, for spreading a benchmark over machines; join
            the results files with :func:`~qcml.bench.shards.merge_results`. Give
            every machine the same other arguments.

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
    for name, value, smallest in (
        ("n_samples", n_samples, 2),
        ("cv", cv, 2),
        ("outer_cv", outer_cv, 2),
        ("n_train", n_train, 1),
        ("budget", budget, 1),
    ):
        if isinstance(value, numbers.Real) and value < smallest:
            raise ValueError(f"{name} must be at least {smallest}, got {value}.")
    if n_jobs == 0:
        raise ValueError("n_jobs must not be 0: use None, a number or -1.")
    if search not in ("grid", "halving"):
        raise ValueError(f"search must be 'grid' or 'halving', got {search!r}.")
    if n_workers is not None and n_workers < 1:
        raise ValueError(f"n_workers must be at least 1, got {n_workers}.")
    if time_limit is not None and not time_limit > 0:
        raise ValueError(f"time_limit must be above 0 seconds, got {time_limit}.")
    if isinstance(seeds, numbers.Integral):
        seeds = range(seeds)
    seeds = list(seeds)
    if not seeds:
        raise ValueError("Give at least one seed: seeds is empty.")
    for name in metrics:
        if name not in METRICS and name not in get_scorer_names():
            raise ValueError(
                f"Unknown metric {name!r}. Use one of qcml.metrics.METRICS "
                f"({', '.join(sorted(METRICS))}) or a scikit-learn scoring name."
            )
    if results_path is not None and not Path(results_path).parent.is_dir():
        raise ValueError(
            f"Cannot write {results_path}: the directory "
            f"{Path(results_path).parent} does not exist."
        )
    if cost and n_jobs not in (None, 1):
        raise ValueError(
            "cost=True needs n_jobs=1: circuits run in other processes cannot "
            "be counted (n_workers is fine)"
        )
    if shard is not None:
        number, count = shard
        if not 1 <= number <= count:
            raise ValueError(f"shard must be (number, count) with 1 <= number, {shard}")
    if scoring is None:
        scoring = "accuracy" if task == "classification" else "r2"
    if not isinstance(models, Mapping):
        models = {m: m for m in models}
    if not isinstance(datasets, Mapping):
        datasets = {d: d for d in datasets}
    resolved = {label: _resolve_model(spec, task) for label, spec in models.items()}
    if isinstance(backend, str):
        get_backend(backend)  # fail early on a wrong name
    if getattr(backend, "counts_only", False) and (
        n_jobs not in (None, 1) or (n_workers or 1) > 1
    ):
        raise ValueError(
            "with a hardware backend, use n_jobs=1 and one worker: other "
            "processes would not share its limit on shots"
        )
    if isinstance(feature_scaling, str):
        feature_scaling = [feature_scaling]
    for _, grid in resolved.values():
        if feature_scaling is not None:
            grid.setdefault("feature_scaling", list(feature_scaling))
        for value in grid.get("feature_scaling", []):
            _scaler(value)  # fail early on a wrong name
    for ds_spec in datasets.values():  # fail early on a wrong name
        if isinstance(ds_spec, str) or (
            isinstance(ds_spec, tuple) and isinstance(ds_spec[0], str)
        ):
            name = ds_spec if isinstance(ds_spec, str) else ds_spec[0]
            if name not in _registry(task):
                raise ValueError(_unknown_dataset(name, task))

    if results_path is not None:
        # only recorded when used, so that older records still match
        machine = {} if search == "grid" else {"search": search}
        if ordered:
            machine["ordered"] = True
        # a machine's name alone does not say what was run on it
        if getattr(backend, "counts_only", False):
            noise = getattr(backend.device, "noise", None)
            machine["machine"] = {
                "shots": backend.shots,
                "seed": getattr(backend.device, "seed", None),
                "noise": None if noise is None else asdict(noise),
            }
        update_record(
            results_path,
            {
                "models": {label: list(pair) for label, pair in resolved.items()},
                "datasets": {
                    label: (
                        [spec, _registry(task)[spec].defaults]
                        if isinstance(spec, str)
                        else spec
                    )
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
                "n_train": n_train,
                "backend": getattr(backend, "name", backend),
                **machine,
            },
            None if shard is None else {"shard": list(shard)},
        )
    if backend is not None:
        resolved = {
            label: (_on_backend(estimator, backend), grid)
            for label, (estimator, grid) in resolved.items()
        }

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

    def mine(dataset: int, seed: int, model: int) -> bool:
        # dealt out so that each model's runs are spread over the shards
        if shard is None:
            return True
        return (dataset * len(seeds) + seed + model) % shard[1] == shard[0] - 1

    def tasks():
        for d, (ds_label, ds_spec) in enumerate(datasets.items()):
            in_time = ordered or _is_ordered(ds_spec, task)
            for s, seed in enumerate(seeds):
                pending = [
                    label
                    for m, label in enumerate(resolved)
                    if mine(d, s, m) and (label, ds_label, int(seed)) not in done
                ]
                if not pending:
                    continue
                try:
                    X, y = _make_data(ds_label, ds_spec, n_samples, seed, task)
                    splits = _splits(
                        X, y, task, seed, test_size, outer_cv, n_train, in_time
                    )
                except ValueError as exc:  # e.g. a generator that fails on this seed
                    logger.warning("%s (seed %s): no data: %s", ds_label, seed, exc)
                    for label in pending:
                        failed = _failed(f"data generation failed: {exc}")
                        key = {"model": label, "dataset": ds_label, "seed": seed}
                        rows.append({**key, **failed, "fit_seconds": 0.0})
                    if results_path is not None:
                        _save(rows, results_path)
                    continue
                options = {
                    "task": task,
                    "seed": seed,
                    "cv": cv,
                    "scoring": scoring,
                    "n_jobs": n_jobs,
                    "metrics": metrics,
                    "budget": budget,
                    "nested": outer_cv is not None,
                    "cost": cost,
                    "search_method": search,
                    "ordered": in_time,
                }
                for label in pending:
                    estimator, grid = resolved[label]
                    yield (
                        (label, ds_label, seed),
                        (estimator, grid, X, y, splits, options),
                    )

    def finish(key, out):
        label, ds_label, seed = key
        if out["error"]:
            logger.warning(
                "%s on %s (seed %s) failed: %s", label, ds_label, seed, out["error"]
            )
        rows.append({"model": label, "dataset": ds_label, "seed": seed, **out})
        if results_path is not None:
            _save(rows, results_path)
        logger.info("%s / %s / seed %s: %s", label, ds_label, seed, out["test_score"])

    if n_workers is None and time_limit is None:
        for key, arguments in tasks():
            finish(key, _run_one(*arguments))
    else:
        for key, out, message in run_in_workers(
            _run_one, tasks(), n_workers or 1, time_limit
        ):
            if out is None:
                out = {**_failed(message), "fit_seconds": float(time_limit or np.nan)}
            finish(key, out)
        # Runs finish in any order: put the table back in the usual one.
        order = [list(datasets), [int(s) for s in seeds], list(resolved)]
        rows.sort(
            key=lambda r: tuple(
                values.index(value) if value in values else len(values)
                for values, value in zip(
                    order, (r["dataset"], int(r["seed"]), r["model"]), strict=True
                )
            )
        )
        if results_path is not None:
            _save(rows, results_path)
    extra = [f"test_{name}" for name in metrics]
    spent = COST_COLUMNS if cost else []
    return pd.DataFrame(rows, columns=_COLUMNS + extra + spent)


def learning_curve(
    models,
    datasets,
    train_sizes: Sequence[int],
    *,
    results_path: str | os.PathLike | None = None,
    **kwargs,
) -> pd.DataFrame:
    """How the score changes with the number of training samples.

    :func:`run_benchmark` is run once per size with ``n_train`` set. For a seed,
    every size is scored on the same test part, and each training set contains
    the smaller ones.

    Args:
        models: As in :func:`run_benchmark`.
        datasets: As in :func:`run_benchmark`.
        train_sizes: Numbers of training samples. The largest must fit in the
            training part, which ``n_samples`` and ``test_size`` set.
        results_path: ``runs.csv`` saves size 20 in ``runs.n20.csv``, and so on.
        **kwargs: Other arguments of :func:`run_benchmark`.

    Returns:
        The tables of :func:`run_benchmark`, one after another, with a column
        ``n_train``. :func:`summarize` and :func:`to_markdown` keep the sizes
        apart.
    """
    tables = []
    for size in train_sizes:
        path = None
        if results_path is not None:
            path = Path(results_path).with_suffix(f".n{size}.csv")
        table = run_benchmark(
            models, datasets, n_train=size, results_path=path, **kwargs
        )
        table.insert(2, "n_train", size)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def _one_size(results: pd.DataFrame) -> None:
    if "condition" in results and results["condition"].nunique() > 1:
        raise ValueError(
            "These results have several backends. Select one first, for "
            'example results[results["condition"] == "ideal"].'
        )
    if "n_train" in results and results["n_train"].nunique() > 1:
        raise ValueError(
            "These results have several training sizes. Select one first, for "
            'example results[results["n_train"] == 40].'
        )


def summarize(results: pd.DataFrame, metric: str = "test_score") -> pd.DataFrame:
    """Average the test score over seeds: one row per (dataset, model).

    ``metric`` is the column to average (``"test_score"``, or one of the extra
    ``test_<name>`` columns from ``run_benchmark(metrics=...)``). The columns are
    ``mean``, ``std`` (sample standard deviation over seeds, 0 when there is a single run), ``n_runs`` (runs that finished) and
    ``n_failed``. Results with costs (``cost=True``) add their averages per
    run, and ``n_qubits`` and ``n_gates`` of the largest circuit.
    """
    ok = results["error"].eq("")
    keys = [
        key
        for key in ("dataset", "n_train", "condition", "model")
        if key in results or key in ("dataset", "model")
    ]
    grouped = results.assign(ok=ok).groupby(keys, sort=False)
    summary = grouped[metric].agg(mean="mean", std="std")
    summary["std"] = summary["std"].fillna(0.0)
    summary["n_runs"] = grouped["ok"].sum().astype(int)
    summary["n_failed"] = grouped["ok"].count().astype(int) - summary["n_runs"]
    summary["mean_fit_seconds"] = grouped["fit_seconds"].mean()
    if "n_settings" in results:
        summary["n_settings"] = grouped["n_settings"].max()
    for name in COST_COLUMNS:
        if name in results:
            largest = name in ("n_qubits", "n_gates")
            summary[name] = grouped[name].max() if largest else grouped[name].mean()
    summary = summary.reset_index()
    summary.attrs["metric"] = metric
    return summary


def _t_test(diff: np.ndarray, resampled: float | None, margin: float | None) -> tuple:
    """p-values of "the mean is 0" and of "the mean is outside the margin"."""
    from scipy.stats import t

    n, mean = len(diff), diff.mean()
    if n < 2:
        return np.nan, np.nan
    scale = 1 / n + (0 if resampled is None else resampled / (1 - resampled))
    error = np.sqrt(scale * diff.var(ddof=1))
    if error < 1e-15:  # no spread: every pair gives the same difference
        inside = margin is not None and abs(mean) < margin
        return (np.nan if mean == 0 else 0.0), float(not inside)
    p_value = float(2 * t.sf(abs(mean) / error, n - 1))
    if margin is None:
        return p_value, np.nan
    return p_value, float(t.sf((margin - abs(mean)) / error, n - 1))


def compare(
    results: pd.DataFrame,
    model_a: str,
    model_b: str,
    *,
    margin: float | None = None,
    resampled: float | None = None,
) -> pd.DataFrame:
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

    A large ``p_value`` does not show that two models are equally good. For that,
    give a ``margin``: the largest difference that does not matter to you. The
    column ``p_equivalent`` is then the p-value of two one-sided paired t-tests
    (Schuirmann, 1987). If it is small, the true difference is within the margin.

    The generated datasets are drawn anew for every seed. A real dataset is only
    split anew, so the runs share samples and an ordinary test finds differences
    that are not there. Give ``resampled``, the fraction of samples in the test
    part, to use the corrected t-test of Nadeau and Bengio (2003) instead of the
    Wilcoxon test. It multiplies the variance by ``1/n + n_test/n_train`` in place
    of ``1/n``, also for ``p_equivalent``.

    Args:
        results: The table returned by :func:`run_benchmark`.
        model_a: Label of the first model.
        model_b: Label of the second model.
        margin: Report ``p_equivalent`` for this largest harmless difference.
        resampled: Set to ``test_size`` when every seed splits the same samples.

    Returns:
        One row per dataset.

    Raises:
        ValueError: If a label is not in ``results``, ``margin`` is not positive
            or ``resampled`` is not between 0 and 1.
    """
    from scipy.stats import wilcoxon

    if margin is not None and not margin > 0:
        raise ValueError(f"margin must be above 0, got {margin}.")
    if resampled is not None and not 0 < resampled < 1:
        raise ValueError(f"resampled must be between 0 and 1, got {resampled}.")
    _one_size(results)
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
        p_value, p_equivalent = _t_test(diff, resampled, margin)
        if resampled is None:
            enough = len(diff) >= 2 and np.any(diff != 0)
            p_value = float(wilcoxon(diff).pvalue) if enough else np.nan
        rows.append(
            {
                "dataset": dataset,
                "mean_diff": float(diff.mean()),
                "wins_a": int((diff > 0).sum()),
                "wins_b": int((diff < 0).sum()),
                "ties": int((diff == 0).sum()),
                "n_pairs": len(diff),
                "p_value": p_value,
                "p_equivalent": p_equivalent,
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
            "p_equivalent",
        ],
    )
    if margin is None:
        table = table.drop(columns="p_equivalent")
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
    keys = ["dataset"] + [k for k in ("n_train", "condition") if k in summary]
    lines = [
        "| " + " | ".join(keys + models) + " |",
        "|" + "---|" * (len(keys) + len(models)),
    ]
    for group, block in summary.groupby(keys, sort=False):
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
        lines.append("| " + " | ".join([str(g) for g in group] + cells) + " |")
    return "\n".join(lines)


def _load_csv_dataset(path: str):
    try:
        arr = np.loadtxt(path, delimiter=",", ndmin=2)
    except ValueError as exc:
        raise ValueError(
            f"Cannot read {path}: it must hold only comma-separated numbers, with "
            f"no header and no text labels ({exc})."
        ) from exc
    if arr.shape[0] == 0 or arr.shape[1] < 2:
        raise ValueError(
            f"Cannot read {path}: it needs rows with at least one feature and a label."
        )
    return arr[:, :-1], arr[:, -1]


def _shard(text: str) -> tuple[int, int]:
    number, _, count = text.partition("/")
    try:
        return int(number), int(count)
    except ValueError:
        raise argparse.ArgumentTypeError(f"write it as 2/4, not {text!r}") from None


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: ``python -m qcml.bench``."""
    parser = argparse.ArgumentParser(
        prog="python -m qcml.bench",
        description="Compare models on synthetic datasets and print mean ± std.",
    )
    parser.add_argument(
        "--experiment",
        metavar="FILE",
        help="run the experiment described in a .toml or .json file",
    )
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--seeds", type=int, default=3, help="number of seeds (0..N-1)")
    parser.add_argument("--n-samples", type=int, default=100)
    parser.add_argument("--cv", type=int, default=3)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument(
        "--task", choices=["classification", "regression"], default="classification"
    )
    parser.add_argument(
        "--feature-scaling",
        nargs="+",
        choices=sorted(FEATURE_SCALINGS),
        default=None,
        help="scalings each model may choose from",
    )
    parser.add_argument(
        "--n-workers", type=int, default=None, help="runs at the same time"
    )
    parser.add_argument(
        "--report", metavar="FOLDER", help="write a report with tables and plots"
    )
    parser.add_argument(
        "--shard",
        type=_shard,
        metavar="N/COUNT",
        help="do only part N of COUNT of the runs, e.g. 2/4",
    )
    parser.add_argument(
        "--merge",
        nargs="+",
        metavar="FILE",
        help="join the results files of the shards (with --output to save)",
    )
    parser.add_argument("--search", choices=["grid", "halving"], default="grid")
    parser.add_argument(
        "--cost", action="store_true", help="also report memory and circuits"
    )
    parser.add_argument("--backend", help="backend for the quantum models, e.g. qiskit")
    parser.add_argument(
        "--time-limit", type=float, default=None, help="seconds allowed for one run"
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
    if args.merge:
        from qcml.bench.shards import merge_results

        try:
            results = merge_results(args.merge, args.output)
        except (ValueError, OSError) as exc:  # arguments or files
            parser.error(str(exc))
        args.cost = "peak_memory_mb" in results
        args.metrics = [
            name.removeprefix("test_")
            for name in results.columns
            if name.startswith("test_") and name != "test_score"
        ]
        return _report(results, args)
    if args.experiment is not None:
        # these say how to run or what to print; all the rest belongs in the file
        allowed = {
            "experiment",
            "output",
            "markdown",
            "rank",
            "compare",
            "verbose",
            "n_jobs",
            "n_workers",
            "cost",
            "shard",
            "report",
        }
        given = [
            "--" + key.replace("_", "-")
            for key, value in vars(args).items()
            if key not in allowed and value != parser.get_default(key)
        ]
        if given:
            parser.error(f"put {', '.join(given)} in the experiment file")
        from qcml.bench.experiment import load_experiment, run_loaded

        try:
            options = load_experiment(args.experiment)
            if args.output is not None:
                options["results_path"] = args.output
            for key in ("n_jobs", "n_workers"):
                if getattr(args, key) is not None:
                    options[key] = getattr(args, key)
            if args.shard is not None:
                options["shard"] = args.shard
            if args.cost:
                options["cost"] = True
            args.cost = options.get("cost", False)
            results = run_loaded(options)
        except (ValueError, OSError, ImportError) as exc:  # arguments or files
            parser.error(str(exc))
        args.task = options.get("task", "classification")
        args.metrics = list(options.get("metrics", []))
        return _report(results, args)
    regression = args.task == "regression"
    if args.models is None:
        args.models = (
            ["SVR", "DummyRegressor"] if regression else ["SVC", "IQPKernelClassifier"]
        )
    if args.datasets is None:
        args.datasets = ["friedman1" if regression else "linearly_separable"]
    datasets: dict[str, Any] = {} if args.csv_data else {d: d for d in args.datasets}
    try:
        for path in args.csv_data:
            datasets[os.path.basename(path)] = _load_csv_dataset(path)
        results = run_benchmark(
            args.models,
            datasets,
            seeds=args.seeds,
            n_samples=args.n_samples,
            cv=args.cv,
            n_jobs=args.n_jobs,
            results_path=args.output,
            metrics=args.metrics,
            task=args.task,
            outer_cv=args.outer_cv,
            budget=args.budget,
            feature_scaling=args.feature_scaling,
            n_workers=args.n_workers,
            time_limit=args.time_limit,
            backend=args.backend,
            cost=args.cost,
            search=args.search,
            shard=args.shard,
        )
    except (ValueError, OSError, ImportError) as exc:  # arguments or files
        parser.error(str(exc))
    return _report(results, args)


def _report(results: pd.DataFrame, args) -> int:
    """Print what the command line asked for; the exit code."""
    if args.report:
        from qcml.bench.report import write_report

        # from the file when there is one: it also says how the runs were made
        saved = args.output and os.path.exists(args.output)
        source = args.output if saved and "condition" not in results else results
        write_report(source, args.report)
    table = summarize(results)
    if args.markdown:
        sys.stdout.write(to_markdown(table) + "\n")
        return 1 if table["n_runs"].eq(0).any() else 0
    score = "test accuracy" if args.task == "classification" else "test r2"
    table[score] = [
        f"{m:.3f} ± {s:.3f}" for m, s in zip(table["mean"], table["std"], strict=True)
    ]
    where = ["dataset"] + (["condition"] if "condition" in table else [])
    cols = [*where, "model", score, "n_runs", "n_failed"]
    sys.stdout.write(table[cols].to_string(index=False) + "\n")
    for name in args.metrics:
        extra = summarize(results, metric=f"test_{name}")
        extra[name] = [
            f"{m:.3f} ± {s:.3f}"
            for m, s in zip(extra["mean"], extra["std"], strict=True)
        ]
        sys.stdout.write(
            "\n" + extra[[*where, "model", name]].to_string(index=False) + "\n"
        )
    if args.cost:
        shown = [n for n in COST_COLUMNS if n in table and table[n].notna().any()]
        costs = table[[*where, "model", "mean_fit_seconds", *shown]]
        sys.stdout.write("\n" + costs.to_string(index=False) + "\n")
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
        groups = [(None, results)]
        if "condition" in results:
            groups = list(results.groupby("condition", sort=False))
        for condition, block in groups:
            title = "" if condition is None else f"\n{condition}\n"
            paired = compare(block, *args.compare)
            sys.stdout.write(title + paired.to_string(index=False) + "\n")
    return 1 if table["n_runs"].eq(0).any() else 0


if __name__ == "__main__":
    raise SystemExit(main())
