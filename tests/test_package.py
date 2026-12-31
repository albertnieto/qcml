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

"""Package-level checks."""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import qcml


def test_version_is_exposed():
    assert re.match(r"^\d+\.\d+\.\d+", qcml.__version__)


def test_importing_qcml_has_no_side_effects_on_logging():
    code = (
        "import logging, qcml.data, qcml.bench\n"
        "print(len(logging.getLogger().handlers), logging.getLogger().level)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.split() == ["0", str(30)]  # no handlers, default WARNING


def test_mnist_needs_only_what_the_datasets_extra_installs():
    pytest.importorskip("torchvision")
    code = "import sys; sys.modules['keras'] = None\nimport qcml.data.mnist"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_analysis_extra_sets_a_numba_floor():
    path = Path(__file__).parents[1] / "pyproject.toml"
    project = tomllib.loads(path.read_text(encoding="utf-8"))["project"]
    # without it uv picks a numba of 2021 that does not build (#53)
    assert "numba>=0.61" in project["optional-dependencies"]["analysis"]


def test_nn_extra_installs_what_qcml_nn_imports():
    path = Path(__file__).parents[1] / "pyproject.toml"
    project = tomllib.loads(path.read_text(encoding="utf-8"))["project"]
    nn = project["optional-dependencies"]["nn"]
    assert "qcml[pennylane]" in nn  # qcml.nn imports PennyLane (#51)


def test_the_sdist_ships_what_its_tests_read():
    path = Path(__file__).parents[1] / "pyproject.toml"
    include = tomllib.loads(path.read_text(encoding="utf-8"))["tool"]["maturin"]
    shipped = {e["path"].split("/")[0] for e in include["include"]}
    assert {"tests", "docs", "benchmarks", "tools"} <= shipped  # (#75)


@pytest.mark.parametrize("page", ["README.md", "docs/getting-started.md"])
def test_the_torch_extra_is_not_said_to_have_a_simulator(page):
    text = (Path(__file__).parents[1] / page).read_text(encoding="utf-8")
    (row,) = [line for line in text.splitlines() if line.startswith("| `torch` |")]
    assert "simulator" not in row  # there is none since 1.0.0 (#74)
