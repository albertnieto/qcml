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
"""The published reference results can still be reproduced."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from qcml.bench import load_experiment, load_results

ROOT = Path(__file__).resolve().parents[2]


def _checker():
    spec = importlib.util.spec_from_file_location(
        "check_reference", ROOT / "tools" / "check_reference.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_saved_results_cover_the_experiment():
    options = load_experiment(ROOT / "benchmarks" / "reference.toml")
    saved = load_results(ROOT / "benchmarks" / "reference_results.csv")
    wanted = {
        (m, d, s)
        for m in options["models"]
        for d in options["datasets"]
        for s in options["seeds"]
    }
    assert set(zip(saved.model, saved.dataset, saved.seed, strict=True)) == wanted
    assert saved["error"].eq("").all()


@pytest.mark.slow
def test_a_part_of_the_reference_is_reproduced(capsys):
    arguments = ["--datasets", "moons", "--seeds", "0", "1", "--tolerance", "0.081"]
    assert _checker().main(arguments) == 0, capsys.readouterr().out
