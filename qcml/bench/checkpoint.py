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

"""Save and resume long grid searches.

Checkpoints are JSON files named
``qcml-<experiment>-<classifier>-<dataset>-batch<N>.json`` inside
``results_path``. Every function in this module builds names with the same
helper, so a checkpoint written by :func:`save_checkpoint` is always found by
:func:`load_checkpoint` and removed by :func:`delete_checkpoints`.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

logger = logging.getLogger(__name__)

_BATCH_RE = re.compile(r"-batch(\d+)\.json$")


def _classifier_label(classifier_name) -> str:
    """Accept a name, a class, or a list of classes and return a file-safe label."""
    if isinstance(classifier_name, (list, tuple)):
        return "+".join(getattr(c, "__name__", str(c)) for c in classifier_name)
    return getattr(classifier_name, "__name__", str(classifier_name))


def _prefix(classifier_name, experiment_name, dataset_name) -> str:
    return f"qcml-{experiment_name}-{_classifier_label(classifier_name)}-{dataset_name}"


def _matching_files(classifier_name, experiment_name, dataset_name, results_path):
    """Return ``(batch_index, filename)`` for every checkpoint of this run."""
    if not os.path.isdir(results_path):
        return []
    prefix = _prefix(classifier_name, experiment_name, dataset_name) + "-batch"
    found = []
    for filename in os.listdir(results_path):
        match = _BATCH_RE.search(filename)
        if filename.startswith(prefix) and match:
            found.append((int(match.group(1)), filename))
    return sorted(found)


def save_checkpoint(
    results: Any,
    classifier_name,
    experiment_name: str,
    batch_idx: int,
    dataset_name: str,
    results_path: str = "checkpoints/",
) -> str | None:
    """Write ``results`` for batch ``batch_idx`` to a JSON checkpoint.

    Returns:
        The path of the file written, or ``None`` if writing failed.
    """
    os.makedirs(results_path, exist_ok=True)
    filename = f"{_prefix(classifier_name, experiment_name, dataset_name)}-batch{batch_idx}.json"
    path = os.path.join(results_path, filename)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"results": results, "batch_idx": batch_idx}, f)
    except (OSError, TypeError) as exc:
        logger.error("Failed to save checkpoint %s: %s", path, exc)
        return None
    logger.info("Checkpoint saved to %s", path)
    return path


def get_highest_batch_checkpoint(
    classifier_name, experiment_name, dataset_name, results_path="checkpoints/"
):
    """Load the checkpoint with the highest batch index.

    Returns:
        ``(checkpoint_data, batch_idx)``, or ``(None, None)`` if there is none.
    """
    files = _matching_files(
        classifier_name, experiment_name, dataset_name, results_path
    )
    if not files:
        logger.debug(
            "No checkpoint found for %s on %s (experiment %s).",
            _classifier_label(classifier_name),
            dataset_name,
            experiment_name,
        )
        return None, None
    batch_idx, filename = files[-1]
    path = os.path.join(results_path, filename)
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logger.error("Failed to load checkpoint %s: %s", path, exc)
        return None, None
    logger.debug("Checkpoint found: %s (batch %s).", filename, batch_idx)
    return data, batch_idx


def load_checkpoint(
    classifier_name, experiment_name, dataset_name, results_path="checkpoints/"
):
    """Load the most recent checkpoint for this run, or ``None`` if there is none."""
    data, _ = get_highest_batch_checkpoint(
        classifier_name, experiment_name, dataset_name, results_path
    )
    if data is not None:
        logger.info("Checkpoint loaded for %s.", _classifier_label(classifier_name))
    return data


def delete_checkpoints(
    classifier_name, experiment_name, dataset_name, results_path="checkpoints/"
) -> int:
    """Delete every checkpoint of this run.

    Returns:
        The number of files deleted.
    """
    deleted = 0
    for _, filename in _matching_files(
        classifier_name, experiment_name, dataset_name, results_path
    ):
        path = os.path.join(results_path, filename)
        try:
            os.remove(path)
            deleted += 1
        except OSError as exc:
            logger.error("Failed to delete checkpoint %s: %s", path, exc)
    logger.info(
        "Deleted %d checkpoint(s) for %s on %s.",
        deleted,
        _classifier_label(classifier_name),
        dataset_name,
    )
    return deleted
