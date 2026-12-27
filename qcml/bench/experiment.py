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
"""Describe a whole benchmark in one file.

An *experiment file* (TOML or JSON) lists the models, datasets, seeds and
settings. Running it again gives the same scores: data, splits and models are
all seeded. ``python -m qcml.bench --experiment experiment.toml`` runs one.

.. code-block:: toml

    seeds = [0, 1, 2]
    n_samples = 100
    results = "runs.csv"   # saved next to this file

    models = [
        "SVC",
        { label = "quantum", name = "IQPKernelClassifier", grid = { C = [1, 10] } },
    ]
    datasets = [
        "two_curves",
        { label = "wide", name = "two_curves", params = { n_features = 4 } },
    ]
"""

from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path
from typing import Any

import pandas as pd

from qcml.bench.benchmark import (
    _load_csv_dataset,
    _registry,
    _resolve_model,
    run_benchmark,
)
from qcml.bench.conditions import compare_backends, noisy_backends
from qcml.noise import NoiseModel

__all__ = ["load_experiment", "run_experiment"]

# arguments of run_benchmark that a file may set
_SETTINGS = (
    "seeds",
    "n_samples",
    "cv",
    "test_size",
    "n_jobs",
    "scoring",
    "metrics",
    "task",
    "outer_cv",
    "budget",
    "feature_scaling",
    "n_train",
    "n_workers",
    "time_limit",
    "backend",
    "cost",
    "search",
    "ordered",
)


def _entries(value, kind: str, keys: set) -> list[dict]:
    """``models`` or ``datasets`` as a list of tables."""
    if not isinstance(value, list) or not value:
        raise ValueError(f"{kind}s must be a list with at least one entry")
    out = []
    for entry in value:
        if isinstance(entry, str):
            entry = {"name": entry}
        if not isinstance(entry, dict):
            raise ValueError(f"each {kind} is a name or a table, not {entry!r}")
        unknown = set(entry) - keys
        if unknown:
            raise ValueError(f"unknown keys in a {kind}: {sorted(unknown)}")
        out.append(entry)
    return out


def _labelled(pairs: list[tuple[str, Any]], kind: str) -> dict:
    out: dict = {}
    for label, spec in pairs:
        if label in out:
            raise ValueError(f"two {kind}s are called {label!r}: give a label")
        out[label] = spec
    return out


def _model(entry: dict, task: str) -> tuple[str, Any]:
    if "name" not in entry:
        raise ValueError(f"a model needs a name: {entry!r}")
    name, params = entry["name"], entry.get("params", {})
    estimator, grid = _resolve_model(name, task)
    if "grid" in entry:
        grid = dict(entry["grid"])
        both = sorted(set(grid) & set(params))
        if both:
            raise ValueError(f"{name}: {both} are both in params and in grid")
    else:  # a fixed parameter is not searched
        grid = {key: values for key, values in grid.items() if key not in params}
    if params:
        estimator.set_params(**params)
    return entry.get("label", name), (estimator, grid)


def _dataset(entry: dict, task: str, folder: Path) -> tuple[str, Any]:
    if ("name" in entry) == ("csv" in entry):
        raise ValueError(f"a dataset needs either a name or a csv file: {entry!r}")
    if "csv" in entry:
        if "params" in entry:
            raise ValueError("a csv dataset takes no params")
        path = folder / entry["csv"]
        if not path.is_file():
            raise ValueError(f"no such file: {path}")
        return entry.get("label", path.name), _load_csv_dataset(str(path))
    name = entry["name"]
    spec = name
    if "params" in entry:
        known = _registry(task)
        defaults = known[name].defaults if name in known else {}
        spec = (name, {**defaults, **entry["params"]})
    return entry.get("label", name), spec


def _backends(data: dict) -> dict:
    """The ``noise`` table of a file as backends."""
    noise = data["noise"]
    if not isinstance(noise, dict) or not all(
        isinstance(value, dict) for value in noise.values()
    ):
        raise ValueError("noise is a table of tables: {label = {depolarizing = 0.01}}")
    if "backend" in data:
        raise ValueError("give either backend or noise")
    models = {}
    for label, settings in noise.items():
        try:  # an empty table: no noise, only the limited shots
            models[label] = NoiseModel(**settings) if settings else None
        except TypeError as error:
            raise ValueError(f"noise {label!r}: {error}") from None
    return noisy_backends(models, shots=data.get("shots", 1024))


def load_experiment(path: str | os.PathLike) -> dict[str, Any]:
    """Read an experiment file.

    Args:
        path: A ``.toml`` or ``.json`` file. ``models`` and ``datasets`` are
            lists. An entry is a name, or a table: for a model ``name``,
            ``label``, ``params`` (fixed settings) and ``grid`` (settings to
            choose from; without it the model's default grid); for a dataset
            ``name`` or ``csv`` (last column is the label), ``label`` and
            ``params``. Other keys are the arguments of
            :func:`~qcml.bench.benchmark.run_benchmark`, and ``results``, the
            CSV file to write. ``noise``, a table ``{label: NoiseModel
            settings}``, with ``shots``, compares noisy simulations with the
            exact one. Paths are relative to the experiment file.

    Returns:
        Keyword arguments for :func:`~qcml.bench.benchmark.run_benchmark`,
        or with ``noise`` for
        :func:`~qcml.bench.conditions.compare_backends`.

    Raises:
        ValueError: For another file type, unknown keys or names, or two
            entries with the same label.
    """
    path = Path(path)
    if path.suffix == ".toml":
        data = tomllib.loads(path.read_text())
    elif path.suffix == ".json":
        data = json.loads(path.read_text())
    else:
        raise ValueError(f"an experiment file ends in .toml or .json: {path.name}")
    if not isinstance(data, dict):
        raise ValueError("an experiment file is a table of settings")
    others = {"models", "datasets", "results", "noise", "shots"}
    unknown = set(data) - others - set(_SETTINGS)
    if unknown:
        raise ValueError(f"unknown settings: {sorted(unknown)}")
    missing = {"models", "datasets"} - set(data)
    if missing:
        raise ValueError(f"the file has no {sorted(missing)}")
    task = data.get("task", "classification")
    if task not in ("classification", "regression"):
        raise ValueError(f"task must be 'classification' or 'regression', got {task!r}")
    keys = {"name", "label", "params", "grid"}
    out = {key: data[key] for key in _SETTINGS if key in data}
    out["models"] = _labelled(
        [_model(e, task) for e in _entries(data["models"], "model", keys)], "model"
    )
    keys = {"name", "label", "params", "csv"}
    out["datasets"] = _labelled(
        [
            _dataset(e, task, path.parent)
            for e in _entries(data["datasets"], "dataset", keys)
        ],
        "dataset",
    )
    if "noise" in data:
        out["backends"] = _backends(data)
    elif "shots" in data:
        raise ValueError("shots goes with a noise table")
    if "results" in data:
        out["results_path"] = path.parent / data["results"]
    return out


def run_loaded(options: dict) -> pd.DataFrame:
    """Run what :func:`load_experiment` returned."""
    run = compare_backends if "backends" in options else run_benchmark
    return run(**options)


def run_experiment(path: str | os.PathLike, **overrides) -> pd.DataFrame:
    """Run an experiment file.

    Args:
        path: See :func:`load_experiment`.
        **overrides: Arguments of
            :func:`~qcml.bench.benchmark.run_benchmark` that replace those of
            the file, such as ``results_path`` or ``n_workers``.

    Returns:
        The table of :func:`~qcml.bench.benchmark.run_benchmark`, or with
        ``noise`` of :func:`~qcml.bench.conditions.compare_backends`.
    """
    return run_loaded({**load_experiment(path), **overrides})
