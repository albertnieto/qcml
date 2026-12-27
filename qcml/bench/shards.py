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
"""Spread one benchmark over several machines, and join the results.

Each machine runs ``run_benchmark(..., shard=(number, count),
results_path=...)`` with the same settings. No machine talks to another: the
runs are dealt out by their position in the list, so together the shards do
every run exactly once. :func:`merge_results` joins the files.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

__all__ = ["merge_results"]

_KEY = ["model", "dataset", "seed"]


def _read(path: Path) -> tuple[pd.DataFrame, dict]:
    record = path.with_suffix(".meta.json")
    if not path.is_file() or not record.is_file():
        raise ValueError(f"need both {path} and {record}")
    table = pd.read_csv(path)
    table["error"] = table["error"].astype(object).where(table["error"].notna(), "")
    return table, json.loads(record.read_text())


def _join(records: list[dict], paths: list[Path]) -> dict:
    """One record for all files, after checking that their settings agree."""
    settings = json.loads(json.dumps(records[0]["settings"]))
    for record, path in zip(records[1:], paths[1:], strict=True):
        other = record["settings"]
        for key in sorted(set(settings) | set(other)):
            if settings.get(key) != other.get(key):
                raise ValueError(
                    f"{path} was made with another {key!r}: {other.get(key)!r} "
                    f"and not {settings.get(key)!r}"
                )
    sessions = [s for record in records for s in record["sessions"]]
    versions = {json.dumps(s["packages"], sort_keys=True) for s in sessions}
    if len(versions) > 1:
        logger.warning("the machines had different package versions")
    return {**records[0], "settings": settings, "sessions": sessions}


def merge_results(
    paths: Sequence[str | os.PathLike],
    output: str | os.PathLike | None = None,
    *,
    allow_incomplete: bool = False,
) -> pd.DataFrame:
    """Join the results files of the shards of one benchmark.

    Args:
        paths: The CSV files; each needs its ``.meta.json`` next to it.
        output: Optional CSV file to write, with a joined ``.meta.json``. It can
            be continued like any results file.
        allow_incomplete: Accept missing shards and runs.

    Returns:
        The joined table, one row per (model, dataset, seed).

    Raises:
        ValueError: If a file is missing, the settings differ, two files give
            different scores for the same run, or (without
            ``allow_incomplete``) a shard or a run is missing.

    Example:
        >>> import tempfile
        >>> from pathlib import Path
        >>> from qcml.bench import merge_results, run_benchmark
        >>> folder = Path(tempfile.mkdtemp())
        >>> files = [folder / "a.csv", folder / "b.csv"]
        >>> for number, file in enumerate(files, start=1):
        ...     _ = run_benchmark(
        ...         ["SVC"],
        ...         ["two_curves"],
        ...         seeds=[0, 1],
        ...         n_samples=40,
        ...         shard=(number, 2),
        ...         results_path=file,
        ...     )
        >>> merge_results(files)["seed"].tolist()
        [0, 1]
    """
    paths = [Path(p) for p in paths]
    if not paths:
        raise ValueError("no files to merge")
    tables, records = zip(*(_read(p) for p in paths), strict=True)
    record = _join(list(records), paths)

    rows: dict[tuple, dict] = {}
    for table in tables:
        for row in table.to_dict("records"):
            key = (row["model"], row["dataset"], int(row["seed"]))
            old = rows.get(key)
            if old is None or old["error"]:
                rows[key] = row
            elif not row["error"] and row["test_score"] != old["test_score"]:
                raise ValueError(
                    f"two different scores for {key}: {old['test_score']} and "
                    f"{row['test_score']}"
                )

    if not allow_incomplete:
        shards = [s["shard"] for s in record["sessions"] if s.get("shard")]
        counts = {count for _, count in shards}
        if len(counts) > 1:
            raise ValueError(f"the files were split in different ways: {counts}")
        if counts:
            count = counts.pop()
            missing = sorted(set(range(1, count + 1)) - {n for n, _ in shards})
            if missing:
                raise ValueError(f"shards {missing} of {count} are missing")
        settings = record["settings"]
        seeds = {key[2] for key in rows}
        absent = [
            (model, dataset, seed)
            for dataset in settings["datasets"]
            for seed in sorted(seeds)
            for model in settings["models"]
            if (model, dataset, seed) not in rows
        ]
        if absent:
            raise ValueError(
                f"{len(absent)} runs are missing, for example {absent[0]}: "
                "did every machine finish, with the same seeds?"
            )

    order = [list(record["settings"][k]) for k in ("datasets", "models")]

    def position(key: tuple) -> tuple:
        model, dataset, seed = key
        return (order[0].index(dataset), seed, order[1].index(model))

    columns = list(dict.fromkeys(c for table in tables for c in table.columns))
    merged = pd.DataFrame(
        [rows[k] for k in sorted(rows, key=position)], columns=columns
    )
    if output is not None:
        output = Path(output)
        merged.to_csv(output, index=False)
        output.with_suffix(".meta.json").write_text(json.dumps(record, indent=2) + "\n")
    return merged
