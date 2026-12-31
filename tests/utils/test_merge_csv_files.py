# Copyright 2026 Albert Nieto

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Checks of :func:`qcml.utils.storage.merge_csv_files`."""

from __future__ import annotations

import os

import pandas as pd
import pytest

from qcml.utils.storage import merge_csv_files


@pytest.mark.parametrize("output", ["default.csv", "./default.csv"])
def test_merging_again_keeps_the_output(tmp_path, output):
    for value, name in [(1, "x.csv"), (2, "y.csv")]:
        pd.DataFrame({"a": [value]}).to_csv(tmp_path / name, index=False)
        merge_csv_files(str(tmp_path), output_file=output, delete_merged_files=True)
    assert os.listdir(tmp_path) == ["default.csv"]
    assert sorted(pd.read_csv(tmp_path / "default.csv")["a"]) == [1, 2]
