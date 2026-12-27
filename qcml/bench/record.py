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

"""The record of how a benchmark was run, saved next to its results.

For ``runs.csv`` it is ``runs.meta.json``. It holds the settings that change the
numbers, and the library versions of every session that added runs.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, entry_points, version
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["FORMAT_VERSION", "describe", "environment", "update_record"]

#: The format of results files, see :mod:`qcml.bench.report`.
FORMAT_VERSION = 1

_PACKAGES = (
    "qcml",
    "numpy",
    "scipy",
    "scikit-learn",
    "pandas",
    "jax",
    "pennylane",
    "torch",
)


def environment() -> dict:
    """Python, platform and package versions of this process."""
    versions = {}
    # packages that add a backend can change results too
    added = [p.dist.name for p in entry_points(group="qcml.backends") if p.dist]
    for name in (*_PACKAGES, *sorted(added)):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            continue
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
    }


def describe(value):
    """A JSON value that is the same every time for the same ``value``.

    Arrays become their shape and a hash of their contents, functions their
    name, and estimators their class and parameters.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): describe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, range)):
        return [describe(v) for v in value]
    if hasattr(value, "__array__"):
        array = np.ascontiguousarray(np.asarray(value))
        digest = hashlib.sha256(array.tobytes()).hexdigest()[:16]
        return {"array": list(array.shape), "sha256": digest}
    if hasattr(value, "get_params"):
        params = value.get_params(deep=False)
        # an unset backend is left out, so records from before it existed still match
        if params.get("backend", "") is None:
            del params["backend"]
        return {"class": type(value).__name__, "params": describe(params)}
    name = getattr(value, "__qualname__", None) or type(value).__qualname__
    return f"{getattr(value, '__module__', '')}.{name}"


def update_record(results_path, settings: dict, session_info: dict | None = None):
    """Check ``settings`` against the saved record, then add this session to it.

    Seeds, models and datasets may be added when a benchmark is continued. A
    changed setting would mix numbers that cannot be compared, so it is an error.

    Raises:
        ValueError: If a setting differs from the one the saved runs used.
    """
    path = Path(results_path).with_suffix(".meta.json")
    now = environment()
    session = {"date": datetime.now(UTC).isoformat(), **now, **(session_info or {})}
    settings = json.loads(json.dumps(describe(settings)))
    if not path.exists():
        if Path(results_path).exists():
            logger.warning(
                "%s has no run record: cannot check that the settings match.",
                results_path,
            )
        record = {
            "format": FORMAT_VERSION,
            "settings": settings,
            "sessions": [session],
        }
    else:
        record = json.loads(path.read_text())
        saved = record["settings"]
        # settings that are only written when used: missing means "not used"
        for key in ("search", "machine", "ordered"):
            if saved.get(key) != settings.get(key):
                raise ValueError(
                    f"{key} was {saved.get(key)!r} and is now {settings.get(key)!r}. "
                    "Use another results file."
                )
        for key, value in settings.items():
            if key in ("models", "datasets"):
                for label, spec in value.items():
                    if saved[key].setdefault(label, spec) != spec:
                        raise ValueError(
                            f"{key[:-1].capitalize()} {label!r} changed since "
                            f"{results_path} was written. Use another results file."
                        )
            elif saved.get(key) != value:
                raise ValueError(
                    f"{key} was {saved.get(key)!r} and is now {value!r}. "
                    "Use another results file."
                )
        before = record["sessions"][-1]["packages"]
        if before != now["packages"]:
            logger.warning(
                "Package versions changed since the last session: %s -> %s",
                before,
                now["packages"],
            )
        record["sessions"].append(session)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(path)
