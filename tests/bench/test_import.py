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
"""Importing the benchmark tools stays quick."""

from __future__ import annotations

import subprocess
import sys


def test_importing_bench_does_not_load_the_quantum_libraries():
    code = (
        "import sys, qcml.bench; "
        "print([m for m in ('pennylane', 'jax', 'torch', 'matplotlib') "
        "if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"


def test_the_kernel_grids_load_when_asked_for():
    import qcml.bench

    assert qcml.bench.kernel_grid
    assert callable(qcml.bench.select_kernels)
    assert callable(qcml.bench.get_kernel_transform)
    assert all(getattr(qcml.bench, name) is not None for name in qcml.bench.__all__)
