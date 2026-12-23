# Copyright 2024 Xanadu Quantum Technologies Inc.
# Modified by Albert Nieto, 2024.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Module containing data generating functions for classification tasks."""

from qcml.data.bars_and_stripes import generate_bars_and_stripes
from qcml.data.classical import (
    generate_blobs,
    generate_checkerboard,
    generate_circles,
    generate_gaussian_quantiles,
    generate_moons,
    generate_spirals,
    generate_xor,
)
from qcml.data.hidden_manifold import generate_hidden_manifold_model
from qcml.data.hyperplanes import generate_hyperplanes_parity
from qcml.data.linearly_separable import generate_linearly_separable
from qcml.data.load_data import get_dataset
from qcml.data.registry import list_datasets
from qcml.data.spins import generate_8blobs, generate_ising, generate_spin_blobs
from qcml.data.two_curves import generate_two_curves

__all__ = [
    "generate_8blobs",
    "generate_bars_and_stripes",
    "generate_blobs",
    "generate_checkerboard",
    "generate_circles",
    "generate_gaussian_quantiles",
    "generate_hidden_manifold_model",
    "generate_hyperplanes_parity",
    "generate_ising",
    "generate_linearly_separable",
    "generate_moons",
    "generate_spin_blobs",
    "generate_spirals",
    "generate_two_curves",
    "generate_xor",
    "get_dataset",
    "list_datasets",
]
