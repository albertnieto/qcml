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

"""Checkpoints written by save_checkpoint must be found and deleted."""

from __future__ import annotations

from sklearn.svm import SVC

from qcml.bench import (
    delete_checkpoints,
    get_highest_batch_checkpoint,
    load_checkpoint,
    save_checkpoint,
)

RUN = {"experiment_name": "exp", "dataset_name": "iris"}


def test_save_then_load_returns_latest_batch(tmp_path):
    for batch in (1, 3, 2):
        save_checkpoint(
            [{"batch": batch}], "SVC", batch_idx=batch, results_path=tmp_path, **RUN
        )
    data, batch = get_highest_batch_checkpoint("SVC", results_path=tmp_path, **RUN)
    assert batch == 3
    assert data["results"] == [{"batch": 3}]
    assert load_checkpoint("SVC", results_path=tmp_path, **RUN) == data


def test_batch_ten_sorts_after_batch_nine(tmp_path):
    for batch in (9, 10):
        save_checkpoint([], "SVC", batch_idx=batch, results_path=tmp_path, **RUN)
    _, batch = get_highest_batch_checkpoint("SVC", results_path=tmp_path, **RUN)
    assert batch == 10


def test_classifier_classes_and_lists_are_accepted(tmp_path):
    save_checkpoint([1], [SVC, SVC], batch_idx=0, results_path=tmp_path, **RUN)
    assert load_checkpoint([SVC, SVC], results_path=tmp_path, **RUN)["results"] == [1]


def test_delete_removes_only_this_run(tmp_path):
    save_checkpoint([], "SVC", batch_idx=0, results_path=tmp_path, **RUN)
    save_checkpoint([], "SVC", batch_idx=1, results_path=tmp_path, **RUN)
    save_checkpoint(
        [], "SVC", batch_idx=0, results_path=tmp_path, experiment_name="other",
        dataset_name="iris",
    )  # fmt: skip
    assert delete_checkpoints("SVC", results_path=tmp_path, **RUN) == 2
    assert load_checkpoint("SVC", results_path=tmp_path, **RUN) is None
    assert len(list(tmp_path.iterdir())) == 1


def test_missing_directory_is_not_an_error(tmp_path):
    missing = tmp_path / "nope"
    assert load_checkpoint("SVC", results_path=missing, **RUN) is None
    assert delete_checkpoints("SVC", results_path=missing, **RUN) == 0
