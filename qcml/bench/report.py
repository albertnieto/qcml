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
"""The results file of a benchmark, and a report made from it.

A results file is a CSV table, one row per run, with the settings and library
versions next to it in ``<name>.meta.json``. This is format
:data:`FORMAT_VERSION`:

==================  ====================================================
column              meaning
==================  ====================================================
``model``           label of the model
``dataset``         label of the dataset
``seed``            seed of the data, the split and the model
``test_score``      score on the test part (empty if the run failed)
``cv_score``        cross-validation score of the chosen settings
``best_params``     the chosen settings, as JSON
``n_settings``      how many settings were tried
``error``           why the run failed; empty if it did not
``fit_seconds``     time of the whole run
==================  ====================================================

``test_<metric>`` columns hold extra metrics, ``cost=True`` adds the cost
columns, and :func:`~qcml.bench.conditions.compare_backends` adds ``condition``
and ``affected``. A change that makes old files unreadable raises the number.
"""

from __future__ import annotations

import ast
import json
import logging
import os
import re
from pathlib import Path

import pandas as pd

from qcml.bench.benchmark import (
    _COLUMNS,
    COST_COLUMNS,
    summarize,
    to_markdown,
)
from qcml.bench.record import FORMAT_VERSION
from qcml.bench.statistics import rank_models

logger = logging.getLogger(__name__)

__all__ = ["FORMAT_VERSION", "load_results", "write_report"]

# the categorical colours, in a fixed order that keeps neighbours apart for
# colour-blind readers
_COLOURS = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
]
# one hue, light to dark, for training sizes
_SIZES = ["#8dbbee", "#5a9de8", "#257de0", "#1c62b0", "#134480", "#0b2a50"]
_INK, _QUIET, _GRID = "#191919", "#666666", "#e4e4e4"


def _settings(path: Path) -> dict | None:
    record = path.with_suffix(".meta.json")
    if not record.is_file():
        return None
    data = json.loads(record.read_text())
    if data.get("format", 1) > FORMAT_VERSION:
        raise ValueError(
            f"{path} has format {data['format']}; this qcml reads up to "
            f"{FORMAT_VERSION}: update qcml"
        )
    return data


def _parse(text):
    if not isinstance(text, str):
        return text
    for read in (json.loads, ast.literal_eval):  # files before format 1: Python
        try:
            return read(text)
        except (ValueError, SyntaxError):
            continue
    return text  # such as a transformer's printed form in an old file


def load_results(path: str | os.PathLike) -> pd.DataFrame:
    """Read a results file.

    Args:
        path: The CSV file written by
            :func:`~qcml.bench.benchmark.run_benchmark`.

    Returns:
        The table, with ``best_params`` as dictionaries again and ``error`` as
        text.

    Raises:
        ValueError: If columns are missing or the format is newer than this
            version of qcml.
    """
    path = Path(path)
    _settings(path)  # refuses a newer format
    table = pd.read_csv(path)
    missing = [c for c in _COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"{path} is not a results file: no columns {missing}")
    table["error"] = table["error"].astype(object).where(table["error"].notna(), "")
    table["best_params"] = table["best_params"].map(_parse)
    table["seed"] = table["seed"].astype(int)
    return table


def _table(frame: pd.DataFrame) -> str:
    def cell(value) -> str:
        if isinstance(value, float):
            return "–" if pd.isna(value) else f"{value:.4g}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(cell(c) for c in frame.columns) + " |",
        "|" + "---|" * len(frame.columns),
    ]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(cell(v) for v in row) + " |")
    return "\n".join(lines)


def _series(summary: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """The series of the plots: a label per row, their order and their colours."""
    keys = [k for k in ("condition", "n_train") if k in summary]
    if not keys:
        return [""] * len(summary), [""], _COLOURS[:1]
    labels = [
        ", ".join(f"n={row[k]}" if k == "n_train" else str(row[k]) for k in keys)
        for _, row in summary.iterrows()
    ]
    order = list(dict.fromkeys(labels))
    colours = _SIZES if keys == ["n_train"] else _COLOURS
    return labels, order, colours[: len(order)]


def _plots(summary: pd.DataFrame, metric: str, folder: Path) -> list[tuple]:
    """One picture per dataset: mean ± std of every model."""
    from matplotlib.figure import Figure

    labels, order, colours = _series(summary)
    if len(order) > len(colours):
        logger.warning("%d series are too many to draw: see the tables", len(order))
        return []
    summary = summary.assign(series=labels)
    models = list(dict.fromkeys(summary["model"]))
    out = []
    for number, (dataset, block) in enumerate(summary.groupby("dataset", sort=False)):
        step = 0.6 / len(order)
        height = 1.2 + len(models) * max(0.45, 0.16 * len(order))
        figure = Figure(figsize=(7, height), layout="constrained")
        axes = figure.subplots()
        for i, (name, colour) in enumerate(zip(order, colours, strict=True)):
            rows = block[(block["series"] == name) & (block["n_runs"] > 0)]
            offset = (i - (len(order) - 1) / 2) * step
            axes.errorbar(
                rows["mean"],
                [models.index(m) + offset for m in rows["model"]],
                xerr=rows["std"],
                fmt="o",
                markersize=7,
                linewidth=2,
                color=colour,
                label=name,
            )
        axes.set_yticks(range(len(models)), models, color=_INK)
        axes.set_ylim(len(models) - 0.5, -0.5)  # first model at the top
        axes.set_xlabel(f"{metric} (mean ± std over seeds)", color=_QUIET)
        axes.set_title(str(dataset), loc="left", color=_INK)
        axes.tick_params(colors=_QUIET, length=0)
        axes.grid(axis="x", color=_GRID, linewidth=1)
        axes.set_axisbelow(True)
        for side in ("top", "right", "left"):
            axes.spines[side].set_visible(False)
        axes.spines["bottom"].set_color(_GRID)
        if len(order) > 1:
            figure.legend(loc="outside lower center", ncols=4, frameon=False)
        safe = re.sub(r"[^A-Za-z0-9_-]+", "_", str(dataset))
        name = f"scores_{number + 1}_{safe}.png"
        figure.savefig(folder / name, dpi=150)
        out.append((dataset, name))
    return out


def write_report(
    results: pd.DataFrame | str | os.PathLike,
    folder: str | os.PathLike,
    *,
    plots: bool = True,
) -> Path:
    """Write ``report.md`` with tables and plots.

    Args:
        results: A table from ``run_benchmark``, ``learning_curve`` or
            ``compare_backends``, or the path of a results file (its settings
            and library versions are then reported too).
        folder: Where to write; it is created.
        plots: Also draw the scores (needs ``pip install "qcml[viz]"``).

    Returns:
        The path of ``report.md``.

    Raises:
        ValueError: If there are no results.
        ImportError: With ``plots``, if matplotlib is not installed.
    """
    record = None
    if not isinstance(results, pd.DataFrame):
        record = _settings(Path(results))
        results = load_results(results)
    if results.empty:
        raise ValueError("there are no results to report")
    if plots:
        try:
            import matplotlib  # noqa: F401
        except ImportError as error:
            raise ImportError(
                "plots need matplotlib: pip install 'qcml[viz]', or plots=False"
            ) from error
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    metric = "test score"
    if record is not None:
        metric = record["settings"].get("scoring", metric)
    summary = summarize(results)
    failed = results[results["error"] != ""]
    text = [
        "# Benchmark report",
        "",
        f"Runs: {len(results)} (failed: {len(failed)}). "
        f"Models: {results['model'].nunique()}, datasets: "
        f"{results['dataset'].nunique()}, seeds: {results['seed'].nunique()}.",
        "",
        "## Test scores (mean ± std over seeds, best of each row in bold)",
        "",
        to_markdown(summary),
    ]
    names = [
        c.removeprefix("test_")
        for c in results.columns
        if c.startswith("test_") and c != "test_score"
    ]
    for name in names:
        extra = summarize(results, metric=f"test_{name}")
        text += ["", f"## {name}", "", to_markdown(extra)]

    keys = [k for k in ("dataset", "n_train", "condition", "model") if k in summary]
    cost = [
        c
        for c in ("mean_fit_seconds", *COST_COLUMNS)
        if c in summary and summary[c].notna().any()
    ]
    text += ["", "## Cost per run", "", _table(summary[keys + cost])]

    groups = [k for k in ("n_train", "condition") if k in results]
    blocks = results.groupby(groups, sort=False) if groups else [((), results)]
    for key, block in blocks:
        try:
            ranking = rank_models(block)
        except ValueError:  # too few models or complete datasets
            continue
        where = "".join(f" ({k})" for k in key)
        text += [
            "",
            f"## Ranking over {ranking.n_datasets} datasets{where} (1 is best)",
            "",
            _table(ranking.ranks.rename("average rank").reset_index()),
            "",
            f"Friedman p-value {ranking.friedman_p:.4f}; critical difference "
            f"{ranking.critical_difference:.2f} at alpha {ranking.alpha}.",
        ]

    if len(failed):
        columns = ["model", "dataset", "seed", "error"]
        text += ["", "## Failed runs", "", _table(failed[columns])]
    if plots:
        text += ["", "## Plots", ""]
        text += [
            f"![{dataset}]({name})" for dataset, name in _plots(summary, metric, folder)
        ]
    if record is not None:
        settings = {
            k: v
            for k, v in record["settings"].items()
            if k not in ("models", "datasets")
        }
        text += ["", "## How it was run", ""]
        text += [f"- {key}: `{json.dumps(value)}`" for key, value in settings.items()]
        last = record["sessions"][-1]
        versions = ", ".join(f"{k} {v}" for k, v in last["packages"].items())
        text += [f"- Python {last['python']} on {last['platform']}", f"- {versions}"]
    path = folder / "report.md"
    path.write_text("\n".join(text) + "\n")
    return path
