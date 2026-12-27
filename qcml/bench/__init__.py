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

from typing import TYPE_CHECKING

from .benchmark import (
    compare,
    learning_curve,
    run_benchmark,
    summarize,
    to_markdown,
)
from .checkpoint import (
    delete_checkpoints,
    get_highest_batch_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from .conditions import compare_backends, noisy_backends
from .experiment import load_experiment, run_experiment
from .grid_search import GridSearch
from .model_evaluator import ModelEvaluator
from .parameter_grid import ParameterGrid
from .report import load_results, write_report
from .shards import merge_results
from .statistics import rank_models

if TYPE_CHECKING:  # for documentation and editors, which do not run __getattr__
    from .grids.kernel_grid import (
        classical_kernel_grid,
        classical_kernel_param_map,
        kernel_grid,
        kernel_param_map,
        quantum_kernel_grid,
        quantum_kernel_param_map,
        reduced_kernel_grid,
        select_kernels,
    )
    from .grids.transformation_grid import get_kernel_transform

# The kernel grids import every kernel, and with the quantum ones PennyLane, which
# takes seconds: they are loaded when first asked for.
_GRIDS = dict.fromkeys(
    (
        "classical_kernel_grid",
        "classical_kernel_param_map",
        "kernel_grid",
        "kernel_param_map",
        "quantum_kernel_grid",
        "quantum_kernel_param_map",
        "reduced_kernel_grid",
        "select_kernels",
    ),
    "kernel_grid",
)
_GRIDS["get_kernel_transform"] = "transformation_grid"


def __getattr__(name: str):
    if name not in _GRIDS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    module = import_module(f"{__name__}.grids.{_GRIDS[name]}")
    for other, owner in _GRIDS.items():
        if owner == _GRIDS[name]:
            globals()[other] = getattr(module, other)
    return globals()[name]


__all__ = [
    "run_benchmark",
    "load_experiment",
    "run_experiment",
    "compare_backends",
    "noisy_backends",
    "merge_results",
    "load_results",
    "write_report",
    "learning_curve",
    "summarize",
    "compare",
    "rank_models",
    "to_markdown",
    "GridSearch",
    "ModelEvaluator",
    "ParameterGrid",
    "save_checkpoint",
    "load_checkpoint",
    "delete_checkpoints",
    "get_highest_batch_checkpoint",
    "classical_kernel_grid",
    "classical_kernel_param_map",
    "quantum_kernel_grid",
    "quantum_kernel_param_map",
    "select_kernels",
    "kernel_grid",
    "kernel_param_map",
    "get_kernel_transform",
    "reduced_kernel_grid",
]
