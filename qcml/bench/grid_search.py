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

"""Grid search over classifiers, hyperparameters, data transformations and datasets."""

from __future__ import annotations

import functools
import hashlib
import itertools
import logging
import os
import re
import traceback
from collections.abc import Callable
from typing import Any

import numpy as np

from qcml.bench.model_evaluator import ModelEvaluator
from qcml.bench.parameter_grid import ParameterGrid
from qcml.data import get_dataset
from qcml.utils.dataset import validate_input_data
from qcml.utils.storage import save_results_to_csv, to_plain

logger = logging.getLogger(__name__)


def _name(classifier) -> str:
    return getattr(classifier, "__name__", type(classifier).__name__)


def _labels(classifiers) -> list[str]:
    """The name of each classifier, numbered from the second of the same name."""
    labels, seen = [], {}
    for classifier in classifiers:
        name = _name(classifier)
        seen[name] = seen.get(name, 0) + 1
        labels.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    return labels


def _fingerprint(arrays, *settings) -> str:
    """A short text that changes when the data, the grid or a setting changes."""
    digest = hashlib.sha256()
    for array in arrays:
        if array is None:
            digest.update(b"none")
            continue
        array = np.asarray(array)
        digest.update(f"{array.dtype} {array.shape}".encode())
        if array.dtype == object:
            digest.update(repr(array.tolist()).encode())
        else:
            digest.update(np.ascontiguousarray(array).tobytes())
    # Object addresses differ between runs, so they are left out.
    text = re.sub(r" at 0x[0-9a-fA-F]+", "", repr(to_plain(list(settings))))
    digest.update(text.encode())
    return digest.hexdigest()


def _backup_path(path: str) -> str:
    """``path.old``, or ``path.old2`` and so on: a name that is still free."""
    backup, number = f"{path}.old", 1
    while os.path.exists(backup):
        number += 1
        backup = f"{path}.old{number}"
    return backup


def _same_run(result_filepath: str, fingerprint: str) -> bool:
    try:
        with open(result_filepath + ".fingerprint", encoding="utf-8") as f:
            return f.read().strip() == fingerprint
    except FileNotFoundError:
        return False


def _evaluate_one(
    evaluator, classifier, params, trans_func, trans_params, data, cv, random_state
):
    """Score one combination. Returns ``(result, None)`` or ``(None, error)``.

    Module-level so that joblib can send it to worker processes.
    """
    X_train, y_train, X_val, y_val = data
    try:
        if cv:
            result = evaluator.cross_validate(
                classifier,
                params,
                X_train,
                y_train,
                cv=cv,
                random_state=random_state,
                trans_func=trans_func,
                trans_params=trans_params,
            )
        else:
            result = evaluator.evaluate(
                classifier,
                params,
                X_train,
                y_train,
                X_val,
                y_val,
                trans_func,
                trans_params,
            )
        return result, None
    except Exception as error:  # reported by the caller
        return None, (error, traceback.format_exc())


class GridSearch:
    """Try every combination of hyperparameters for one or more classifiers.

    For each classifier (and each dataset), every combination in the grid is
    trained and scored. The scores of all combinations are written to
    ``results_path/<classifier>-<experiment>_best-hypa.csv``, sorted from best
    to worst.

    **How combinations are scored.**

    - ``cv=None`` (default): train on the training data, score on the
      validation data. The best score is then *optimistic*, because the same
      data was used to choose the hyperparameters and to report the score.
      Use it for quick exploration.
    - ``cv=k``: score each combination by stratified k-fold cross-validation on
      the training data only. The best combination of each classifier is then
      trained on all the training data and scored once on the held-out data
      (``X_val``, or the 20 % split off ``X``). This held-out score is unbiased
      and is the number to report; it is in :attr:`summary_`. This is the
      protocol of Bowles et al. (2024).

    Args:
        classifiers: Classes (or other callables) that build an estimator with
            ``fit`` and ``predict`` from keyword arguments.
        param_grid: Values to try for each hyperparameter, e.g.
            ``{"C": [0.1, 1, 10]}``. Every classifier gets the same grid, or give
            one grid per classifier: ``{SVC: {...}, IQPKernelClassifier: {...}}``
            (keys may also be the class names as strings).
        combinations: Explicit list of combinations instead of ``param_grid``:
            ``(params,)`` or ``(params, transformation, transformation_params)``.
        results_path: Directory for the CSV files. Created if needed.
        batch_size: With ``log_level="batch"``, log progress every
            ``batch_size`` combinations.
        n_jobs: Number of combinations evaluated in parallel (with joblib).
            ``1`` (default) runs them one after the other; ``-1`` uses every CPU.
            Progress logs are only written in sequential mode.
        error_traceback: Log the full traceback when a combination fails.
        error_stop: Stop at the first failing combination (default) instead of
            logging the error and continuing.
        use_jax: If False (default), ask JAX to run on the CPU. This only has an
            effect if JAX was not imported yet.
        log_level: ``"batch"`` (progress every ``batch_size`` combinations) or
            ``"single"`` (one line per combination).
        transformations: Functions applied to the data before training, each
            ``f(X_train, X_val, y_train, y_val, **params)`` returning the four
            arrays (see :func:`qcml.utils.kernel.kernel_transform`).
        transformation_params: One grid per transformation.
        experiment_name: Name used in the result files. By default, the
            dataset's name.
        split_ratio: Train/validation split used when the whole dataset ``X, y``
            is given, e.g. ``"80/20"`` (default).
        cv: Number of cross-validation folds, or None (see above).
        random_state: Seed for the train/validation split and the folds.
        metrics: Extra metrics for the held-out score (with ``cv``), by the names of
            :mod:`qcml.metrics`, e.g. ``("balanced_accuracy", "roc_auc")``. Each adds
            a ``test_<name>`` entry to ``summary_``. The three usual ones are always
            reported.

    Attributes:
        results: Scores of every combination of the last classifier and dataset.
        all_results: Scores of every combination in the last :meth:`run`.
        summary_: One row per classifier and dataset with the best
            combination, its selection score and, with ``cv``, its held-out
            ``test_accuracy``, ``test_f1_score`` and ``test_precision``.

    Example:
        >>> import tempfile
        >>> from sklearn.datasets import make_classification
        >>> from sklearn.svm import SVC
        >>> X, y = make_classification(n_samples=60, n_features=4, random_state=0)
        >>> search = GridSearch([SVC], {"C": [0.1, 1.0]}, cv=3,
        ...                     results_path=tempfile.mkdtemp())
        >>> _ = search.run(X=X, y=y)
        >>> row = search.summary_[0]
        >>> row["classifier"], row["best_params"], row["test_accuracy"] > 0.5
        ('SVC', {'C': 1.0}, True)
    """

    def __init__(
        self,
        classifiers: list[Callable],
        param_grid: dict[Any, Any] | None = None,
        combinations: list[tuple] | None = None,
        results_path: str = "results/grid_search/",
        batch_size: int = 32,
        n_jobs: int = 1,
        error_traceback: bool = False,
        error_stop: bool = True,
        use_jax: bool = False,
        log_level: str = "batch",
        transformations: list[Callable] | None = None,
        transformation_params: list[dict[str, list[Any]]] | None = None,
        experiment_name: str = "default_dataset",
        split_ratio: str | None = None,
        cv: int | None = None,
        random_state: int | None = 42,
        metrics: tuple[str, ...] | list[str] | None = None,
    ):
        if combinations is None and param_grid is None:
            raise ValueError("Either 'param_grid' or 'combinations' must be provided.")
        if cv is not None and (not isinstance(cv, int) or cv < 2):
            raise ValueError(f"cv must be an integer >= 2 or None, got {cv!r}.")

        self.classifiers = classifiers
        self.param_grid = param_grid
        self.results_path = results_path
        self.batch_size = batch_size
        self.n_jobs = n_jobs
        self.error_traceback = error_traceback
        self.error_stop = error_stop
        self.use_jax = use_jax
        self.log_level = log_level
        self.transformations = transformations
        self.transformation_params = transformation_params
        self.experiment_name = experiment_name
        self._base_experiment_name = experiment_name
        self.split_ratio = split_ratio
        self.cv = cv
        self.random_state = random_state
        self.results = []
        self.all_results = []
        self.summary_ = []
        self.metrics = metrics
        self.evaluator = ModelEvaluator(use_jax=self.use_jax, metrics=metrics)

        self._grid_per_classifier = self._is_per_classifier_grid(param_grid)
        if combinations is not None:
            self.combinations = combinations
        elif not self._grid_per_classifier:
            self.param_grid_obj = ParameterGrid(
                param_grid, transformations, transformation_params
            )
            self.combinations = self.param_grid_obj.combinations
        else:
            self.combinations = None  # built per classifier

    def _is_per_classifier_grid(self, param_grid) -> bool:
        if not param_grid:
            return False
        # Hyperparameter names are strings; a class as a key means one grid per
        # classifier. String keys count as classifier names only if they all are.
        if any(not isinstance(key, str) for key in param_grid):
            return True
        names = {_name(c) for c in self.classifiers}
        return all(key in names for key in param_grid)

    def _combinations_for(self, classifier) -> list[tuple]:
        if not self._grid_per_classifier:
            return self.combinations
        grid = self.param_grid.get(classifier, self.param_grid.get(_name(classifier)))
        if grid is None:
            raise ValueError(f"param_grid has no entry for {_name(classifier)}.")
        return ParameterGrid(
            grid, self.transformations, self.transformation_params
        ).combinations

    def run(
        self,
        datasets: list[dict[str, Any]] | None = None,
        X=None,
        y=None,
        X_train=None,
        y_train=None,
        X_val=None,
        y_val=None,
        return_best: bool = False,
    ):
        """Run the search.

        Give the data in one of three ways:

        - ``X, y``: split into training and validation data (``split_ratio``).
        - ``X_train, y_train, X_val, y_val``: already split.
        - ``datasets``: a list of dicts, each one of
          ``{"name": ..., "X": ..., "y": ...}`` (data in memory),
          ``{"name": ..., "X_train": ..., "y_train": ..., "X_val": ..., "y_val": ...}``,
          or ``{"name": ..., "parameters": {...}}`` (read from CSV with
          :func:`qcml.data.get_dataset`). A classifier and dataset whose result
          file already exists, made with the same data, grid, ``cv``, split and
          seed, is skipped with a warning, so an interrupted run can resume.
          These are recorded in a ``.fingerprint`` file next to the CSV. If they
          differ, or there is no such file, the run is done again and the old
          CSV is kept as ``<name>.csv.old`` (then ``.old2``, ``.old3``, ...;
          no backup is overwritten).

        Returns:
            With ``return_best=False``: a list with the results of every
            classifier and dataset. With ``return_best=True``: the
            ``(classifier_name, params, score)`` of the best combination
            overall, ranked by the selection score (validation accuracy, or the
            mean cross-validation accuracy with ``cv``).
        """
        if not self.use_jax:
            os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
            os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

        all_results = []
        self.all_results = []
        self.summary_ = []

        named = list(zip(self.classifiers, _labels(self.classifiers), strict=True))
        if datasets:
            for (cls, label), dataset in itertools.product(named, datasets):
                all_results.append(
                    self._process_dataset(
                        cls,
                        dataset,
                        X_train,
                        y_train,
                        X_val,
                        y_val,
                        return_best,
                        label=label,
                    )
                )
        else:
            for cls, label in named:
                data = (X_train, y_train, X_val, y_val)
                all_results.append(
                    self._process_dataset(cls, None, *data, return_best, X, y, label)
                )

        return self._select_best_model() if return_best else all_results

    def summary_frame(self):
        """Return :attr:`summary_` as a pandas DataFrame."""
        import pandas as pd

        return pd.DataFrame(self.summary_)

    def _process_dataset(
        self,
        cls,
        dataset: dict[str, Any] | None,
        X_train,
        y_train,
        X_val,
        y_val,
        return_best: bool,
        X=None,
        y=None,
        label: str | None = None,
    ):
        classifier_name = label or _name(cls)
        if dataset:
            dataset_name = dataset["name"]
            dataset_params = dataset.get("parameters") or {}
            values = (
                list(dataset_params.values())
                if isinstance(dataset_params, dict)
                else list(dataset_params)
            )
            suffix = "_" + "_".join(str(v) for v in values) if values else ""
            full_name = f"{dataset_name}{suffix}"

            # Name the results after the dataset unless the user chose a name.
            self.experiment_name = (
                full_name
                if self._base_experiment_name == "default_dataset"
                else self._base_experiment_name
            )
            result_filepath = os.path.join(
                self.results_path,
                f"{classifier_name}-{self.experiment_name}_best-hypa.csv",
            )
            logger.info("Starting %s on dataset %s.", classifier_name, full_name)
            if "X" in dataset:
                X, y = dataset["X"], dataset["y"]
            elif "X_train" in dataset:
                X_train, y_train = dataset["X_train"], dataset["y_train"]
                X_val, y_val = dataset["X_val"], dataset["y_val"]
            else:
                X, y = get_dataset(
                    dataset_name=dataset_name, parameters=[str(v) for v in values]
                )

        combinations = self._combinations_for(cls)
        if not combinations:
            raise ValueError(
                f"The grid for {classifier_name} has no combination to try: every "
                "hyperparameter needs at least one value."
            )

        if dataset:
            fingerprint = _fingerprint(
                (X, y, X_train, y_train, X_val, y_val),
                [
                    (params, func, func_params)
                    for params, func, func_params in (
                        c if len(c) == 3 else (c[0], None, None) for c in combinations
                    )
                ],
                self.cv,
                self.split_ratio or "80/20",
                self.random_state,
                # two partials have one name; their settings tell them apart
                *(
                    [(_name(cls.func), cls.args, cls.keywords)]
                    if isinstance(cls, functools.partial)
                    else []
                ),
            )
            if os.path.exists(result_filepath):
                if _same_run(result_filepath, fingerprint):
                    logger.warning(
                        "Skipping %s on %s: %s already holds the results for this "
                        "data and grid. Delete it to run again.",
                        classifier_name,
                        full_name,
                        result_filepath,
                    )
                    return (None, None, None) if return_best else []
                backup = _backup_path(result_filepath)
                logger.warning(
                    "%s was made with other data, another grid or an older qcml. "
                    "Running %s on %s again; the old file is now %s.",
                    result_filepath,
                    classifier_name,
                    full_name,
                    backup,
                )
                os.replace(result_filepath, backup)

        X_train, X_val, y_train, y_val = validate_input_data(
            X=X,
            y=y,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            split_ratio=self.split_ratio or "80/20",
            random_state=self.random_state,
        )

        logger.info(
            "Grid search with %s: %d combinations, cv=%s, n_jobs=%s",
            classifier_name,
            len(combinations),
            self.cv,
            self.n_jobs,
        )
        best_score, best_params, best_model, best_combination = (
            self._evaluate_combinations(
                cls, classifier_name, combinations, X_train, y_train, X_val, y_val
            )
        )

        summary = {
            "experiment_name": self.experiment_name,
            "classifier": classifier_name,
            "best_params": best_params,
            "selection": f"{self.cv}-fold cv" if self.cv else "validation",
            "score": best_score if best_combination is not None else None,
        }
        if self.cv and best_combination is not None:
            # Refit the best combination on all training data; score it once on
            # the held-out data, which played no part in the selection.
            params, trans_func, trans_params = best_combination
            test = self.evaluator.evaluate(
                cls, params, X_train, y_train, X_val, y_val, trans_func, trans_params
            )
            best_model = test["model"]
            summary.update(
                {
                    "test_accuracy": test["accuracy"],
                    "test_f1_score": test["f1_score"],
                    "test_precision": test["precision"],
                }
            )
            for name, value in test.get("metrics", {}).items():
                summary[f"test_{name}"] = value
        self.summary_.append(summary)
        self.all_results.extend(self.results)

        save_results_to_csv(
            self.results, classifier_name, self.experiment_name, self.results_path
        )
        if dataset and self.results:
            with open(result_filepath + ".fingerprint", "w", encoding="utf-8") as f:
                f.write(fingerprint + "\n")
        return (best_model, best_params, best_score) if return_best else self.results

    def _evaluate_combinations(
        self, classifier, classifier_name, combinations, X_train, y_train, X_val, y_val
    ):
        parsed = []
        for combination in combinations:
            if len(combination) == 1:
                parsed.append((combination[0], None, None))
            elif len(combination) == 3:
                parsed.append(tuple(combination))
            else:
                logger.error("Invalid combination format: %s", combination)

        data = (X_train, y_train, X_val, y_val)
        args = [
            (self.evaluator, classifier, p, f, fp, data, self.cv, self.random_state)
            for p, f, fp in parsed
        ]
        if self.n_jobs == 1:
            outcomes = (_evaluate_one(*a) for a in args)
        else:
            from joblib import Parallel, delayed

            outcomes = Parallel(n_jobs=self.n_jobs)(
                delayed(_evaluate_one)(*a) for a in args
            )

        best_score = -float("inf")
        best_params = best_model = best_combination = None
        self.results = []
        total = len(parsed)
        for idx, ((params, trans_func, trans_params), (result, error)) in enumerate(
            zip(parsed, outcomes)
        ):
            if error is not None:
                exception, trace = error
                logger.error("Error with parameters %s: %s", params, exception)
                if self.error_traceback:
                    logger.error(trace)
                if self.error_stop:
                    raise exception
            else:
                row = {
                    "experiment_name": self.experiment_name,
                    "classifier": classifier_name,
                    "params": params,
                    **{k: v for k, v in result.items() if k != "model"},
                    "transf_func": trans_func.__name__ if trans_func else None,
                    "transf_params": trans_params if trans_func else None,
                }
                self.results.append(row)
                if result["accuracy"] > best_score:
                    best_score = result["accuracy"]
                    best_params = params
                    best_model = result.get("model")
                    best_combination = (params, trans_func, trans_params)
                if self.log_level == "single":
                    logger.info(
                        "Evaluated params: %s, accuracy: %.4f",
                        params,
                        result["accuracy"],
                    )
            if self.log_level == "batch" and (idx + 1) % self.batch_size == 0:
                logger.info("Processed %d/%d combinations.", idx + 1, total)

        return best_score, best_params, best_model, best_combination

    def _select_best_model(self):
        """Return ``(classifier_name, params, accuracy)`` of the best run overall."""
        if not self.all_results:
            return None, None, None
        best_result = max(self.all_results, key=lambda x: x["accuracy"])
        return best_result["classifier"], best_result["params"], best_result["accuracy"]
