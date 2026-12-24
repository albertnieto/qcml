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

import numpy as np
import pytest

from qcml.data.images import load_eurosat_rgb

Image = pytest.importorskip("PIL.Image")


def test_load_eurosat_rgb(tmp_path):
    for value, name in ((10, "Forest"), (200, "River")):
        (tmp_path / name).mkdir()
        for i in range(3):
            Image.new("RGB", (64, 64), (value, value, value)).save(
                tmp_path / name / f"{i}.jpg"
            )
    X, y, names = load_eurosat_rgb(tmp_path, n_per_class=2, image_size=16)
    assert X.shape == (4, 3 * 16 * 16)
    assert names == ["Forest", "River"]
    np.testing.assert_array_equal(y, [0, 0, 1, 1])
    assert X[0, 0] < X[-1, 0]


def test_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_eurosat_rgb(tmp_path / "nowhere")
