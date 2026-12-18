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
import sys
import time
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, train_test_split

logger = logging.getLogger(__name__)

__all__ = ["DATASETS", "run_benchmark", "summarize", "main"]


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
    "MLPClassifier": {"hidden_layer_sizes": [(16,), (32, 16)], "alpha": [1e-4, 1e-2]},
}


def _resolve_model(spec) -> tuple[Any, dict[str, list]]:
    """Turn ``"SVC"``, ``("SVC", grid)`` or ``(estimator, grid)`` into a pair."""
    import qcml.models as qm

    grid = None
    if isinstance(spec, tuple):
        spec, grid = spec
    if isinstance(spec, str):
        if not hasattr(qm, spec):
            raise ValueError(f"Unknown model {spec!r}: it is not in qcml.models.")
        name = spec
        estimator = getattr(qm, spec)()
    else:
        name = type(spec).__name__
        estimator = spec
    if grid is None:
        grid = DEFAULT_GRIDS.get(name, {})
    return estimator, dict(grid)


def _make_data(name: str, params: Mapping[str, Any], n_samples: int, seed: int):
    generators = _generators()
    if name not in generators:
        raise ValueError(f"Unknown dataset {name!r}. Choose from {sorted(generators)}.")
    X, y = generators[name](n_samples=n_samples, random_state=seed, **params)
    y = np.asarray(y)
    classes = np.unique(y)
    if len(classes) != 2:
        raise ValueError(f"Dataset {name!r} must have two classes, got {classes}.")
    # Quantum models need the labels -1 and 1; every model accepts them.
    return np.asarray(X), np.where(y == classes[0], -1, 1)


def run_benchmark(
    models: Mapping[str, Any] | Sequence[str],
    datasets: Mapping[str, Any] | Sequence[str],
    seeds: Sequence[int] = (0, 1, 2),
    *,
    n_samples: int = 100,
    cv: int = 3,
    test_size: float = 0.25,
    n_jobs: int | None = None,
    scoring: str = "accuracy",
) -> pd.DataFrame:
    """Benchmark models on datasets, one row per (model, dataset, seed).

    Args:
        models: Model names from ``qcml.models`` (``["SVC", "IQPKernelClassifier"]``)
            or a dict ``{label: spec}``. A spec is a name, an estimator, or a
            ``(name_or_estimator, param_grid)`` pair. Without a grid, a small default
            grid is used if there is one; otherwise the model runs with its defaults.
        datasets: Dataset names (see :data:`DATASETS`) or a dict
            ``{label: (name, generator_kwargs)}``.
        seeds: One run per seed. The seed sets the data, the split and the
            model's ``random_state`` (when the model has one).
        n_samples: Number of points generated per dataset.
        cv: Number of cross-validation folds used to choose settings on the
            training part.
        test_size: Fraction of the data held out for the final score.
        n_jobs: Parallel jobs for the cross-validation (``None``: one).
        scoring: Any scikit-learn scoring name used for the choice and the final score.

    Returns:
        A table with the columns ``model``, ``dataset``, ``seed``, ``test_score``,
        ``cv_score``, ``best_params`` and ``fit_seconds``. Failed runs are logged,
        kept in the table with ``NaN`` scores and the error text in ``error``.

    Raises:
        ValueError: For an unknown model or dataset name.
    """
    if not isinstance(models, Mapping):
        models = {m: m for m in models}
    if not isinstance(datasets, Mapping):
        datasets = {d: (d, DATASETS.get(d, {})) for d in datasets}
    resolved = {label: _resolve_model(spec) for label, spec in models.items()}

    rows = []
    for ds_label, ds_spec in datasets.items():
        ds_name, ds_params = ds_spec if isinstance(ds_spec, tuple) else (ds_spec, {})
        for seed in seeds:
            X, y = _make_data(ds_name, ds_params, n_samples, seed)
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=seed, stratify=y
            )
            for label, (estimator, grid) in resolved.items():
                row = {"model": label, "dataset": ds_label, "seed": seed}
                start = time.perf_counter()
                try:
                    model = clone(estimator)
                    if "random_state" in model.get_params():
                        model.set_params(random_state=seed)
                    search = GridSearchCV(
                        model,
                        grid or {},
                        cv=cv,
                        scoring=scoring,
                        n_jobs=n_jobs,
                        error_score="raise",
                    )
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", ConvergenceWarning)
                        search.fit(X_train, y_train)
                    row.update(
                        test_score=float(search.score(X_test, y_test)),
                        cv_score=float(search.best_score_),
                        best_params=dict(search.best_params_),
                        error="",
                    )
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
                logger.info(
                    "%s / %s / seed %s: %s", label, ds_label, seed, row["test_score"]
                )
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Average the test score over seeds: one row per (dataset, model).

    The columns are ``mean``, ``std`` (sample standard deviation over seeds, 0
    when there is a single run), ``n_runs`` (runs that finished) and
    ``n_failed``.
    """
    ok = results["error"].eq("")
    grouped = results.assign(ok=ok).groupby(["dataset", "model"], sort=False)
    summary = grouped["test_score"].agg(mean="mean", std="std")
    summary["std"] = summary["std"].fillna(0.0)
    summary["n_runs"] = grouped["ok"].sum().astype(int)
    summary["n_failed"] = grouped["ok"].count().astype(int) - summary["n_runs"]
    summary["mean_fit_seconds"] = grouped["fit_seconds"].mean()
    return summary.reset_index()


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
    parser.add_argument("--output", help="write the per-run table to this CSV file")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    results = run_benchmark(
        args.models,
        args.datasets,
        seeds=range(args.seeds),
        n_samples=args.n_samples,
        cv=args.cv,
        n_jobs=args.n_jobs,
    )
    if args.output:
        results.to_csv(args.output, index=False)
    table = summarize(results)
    table["test accuracy"] = [
        f"{m:.3f} ± {s:.3f}" for m, s in zip(table["mean"], table["std"], strict=True)
    ]
    cols = ["dataset", "model", "test accuracy", "n_runs", "n_failed"]
    sys.stdout.write(table[cols].to_string(index=False) + "\n")
    return 1 if table["n_runs"].eq(0).any() else 0


if __name__ == "__main__":
    raise SystemExit(main())
