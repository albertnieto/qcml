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
"""The repository stays clean: no stray folders, data files or writing on import."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "check_layout.py"
SCRIPTS = sorted(
    p.stem
    for p in (ROOT / "qcml" / "data").glob("generate_*.py")
    if p.stem != "generate_mnist"  # needs torchvision and a download
)


@pytest.fixture
def layout():
    if not TOOL.exists():
        pytest.skip("tools/ is not part of the source package")
    spec = importlib.util.spec_from_file_location("check_layout", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_repository_has_no_stray_files(layout):
    if not (ROOT / ".git").exists():
        pytest.skip("not a git repository")
    assert layout.main() == 0


@pytest.mark.parametrize(
    "path", ["two_curves_diff/a_train.csv", "notes.txt", "qcml/data/a.csv", "x/y.py"]
)
def test_stray_files_are_refused(layout, path):
    assert layout.problems([path], {})


def test_large_files_are_refused(layout):
    assert layout.problems(["docs/a.svg"], {"docs/a.svg": 2_000_000})
    assert not layout.problems(["docs/a.svg"], {"docs/a.svg": 2_000})


def test_importing_the_dataset_scripts_writes_nothing(tmp_path):
    code = "; ".join(f"import qcml.data.{name}" for name in SCRIPTS)
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True)
    assert not list(tmp_path.iterdir())
