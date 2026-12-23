# Copyright 2026 Albert Nieto
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Try every combination of settings with the protocol of arXiv:2506.20355."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
from sklearn import metrics as skm
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid

from qcml.nn.estimator import ImageClassifier

logger = logging.getLogger(__name__)

# Macro averages, as in the paper.
_METRICS = {
    "precision": skm.precision_score,
    "recall": skm.recall_score,
    "f1": skm.f1_score,
}


def sweep(param_grid, X_train, y_train, X_val, y_val, results_path, estimator=None):
    """Train one :class:`ImageClassifier` per combination and record the results.

    Unlike :class:`qcml.bench.GridSearch`, every model is trained with early
    stopping on the validation data and its learning curve is kept. Note that
    the best validation score of many combinations is optimistic: confirm a
    winner on images that took no part in the choice.

    Args:
        param_grid: Values to try per argument of ``ImageClassifier``; a dict, or
            a list of dicts to sweep several groups.
        X_train, y_train, X_val, y_val: The split.
        results_path: CSV file. One row is added after each run, and a
            combination already in the file is skipped, so an interrupted sweep
            can be started again. Delete the file when the data changes.
        estimator: ``ImageClassifier`` with the settings shared by all runs.

    Returns:
        All rows of the file: ``params`` (JSON), one column per swept argument,
        ``best_val_accuracy`` (best epoch), ``val_accuracy``, ``val_precision``,
        ``val_recall``, ``val_f1`` (macro averages, last epoch), ``n_parameters``,
        ``n_epochs``, ``history`` (JSON) and ``error`` (empty if the run worked).
    """
    estimator = estimator if estimator is not None else ImageClassifier()
    path = Path(results_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {row["params"] for row in rows}
    for params in ParameterGrid(param_grid):
        model = clone(estimator).set_params(**params)
        settings = model.get_params()
        settings.pop("device")
        key = json.dumps(settings, sort_keys=True)
        if key in done:
            continue
        row = {"params": key, **params, "error": ""}
        try:
            model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
            predicted = model.predict(X_val)
            row["val_accuracy"] = skm.accuracy_score(y_val, predicted)
            for name, metric in _METRICS.items():
                row[f"val_{name}"] = metric(
                    y_val, predicted, average="macro", zero_division=1
                )
            row["best_val_accuracy"] = max(h["val_accuracy"] for h in model.history_)
            row["n_parameters"] = model.n_parameters_
            row["n_epochs"] = len(model.history_)
            row["history"] = json.dumps(model.history_)
        except ValueError as error:  # an impossible combination, not a crash
            logger.warning("%s: %s", params, error)
            row["error"] = str(error)
        rows.append(row)
        done.add(key)
        pd.DataFrame(rows).to_csv(path, index=False)
    return pd.DataFrame(rows).fillna({"error": ""})
