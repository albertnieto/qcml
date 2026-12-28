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

"""One list of all datasets: what they are, their size and where they come from."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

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
from qcml.data.quantum import (
    generate_adhoc,
    generate_discrete_log,
    generate_engineered,
    generate_entanglement,
    generate_ising_energy,
    generate_ising_phases,
    generate_labeling_cosets,
)
from qcml.data.quantum_states import (
    generate_cluster_phases,
    generate_forrelation,
    generate_graph_connectivity,
    generate_heisenberg_correlation,
    generate_ntangled,
    generate_xxz_phases,
)
from qcml.data.real import load_breast_cancer, load_digits, load_iris, load_wine
from qcml.data.regression import (
    generate_friedman1,
    generate_friedman2,
    generate_friedman3,
    generate_linear_regression,
    generate_sine,
    load_diabetes,
)
from qcml.data.spins import generate_8blobs, generate_spin_blobs
from qcml.data.timeseries import (
    generate_lorenz,
    generate_mackey_glass,
    generate_narma,
)
from qcml.data.two_curves import generate_two_curves

__all__ = ["REGISTRY", "REGRESSION_REGISTRY", "DatasetInfo", "list_datasets"]


@dataclass(frozen=True)
class DatasetInfo:
    """A dataset that can be named in a benchmark.

    Attributes:
        generator: ``generator(n_samples=..., random_state=..., **defaults)``
            returns ``(X, y)`` with flat ``X``.
        defaults: Arguments used when none are given.
        n_features: Columns of ``X`` with the defaults.
        n_classes: Number of classes with the defaults; 0 for regression.
        source: Where the dataset was defined.
        description: What the classes (or the target) are.
        size: For a real dataset, how many samples exist.
        ordered: The samples are in time order and must not be split at random.
    """

    generator: Callable
    n_features: int
    n_classes: int
    source: str
    description: str
    defaults: dict[str, Any] = field(default_factory=dict)
    size: int | None = None
    ordered: bool = False


def _flat_bars_and_stripes(n_samples, random_state=None, **kwargs):
    X, y = generate_bars_and_stripes(
        n_samples=n_samples, random_state=random_state, **kwargs
    )
    return X.reshape(len(X), -1), y.astype(int)


_BOWLES = "Bowles et al. 2024"
_SKLEARN = "scikit-learn"
_CLASSIC = "classic toy problem"

REGISTRY: dict[str, DatasetInfo] = {
    "linearly_separable": DatasetInfo(
        generate_linearly_separable, 2, 2, _BOWLES,
        "two halves of a cube split by a flat boundary, with a gap",
        {"n_features": 2, "margin": 0.1},
    ),
    "two_curves": DatasetInfo(
        generate_two_curves, 2, 2, _BOWLES, "two shifted wavy curves",
        {"n_features": 2, "degree": 3, "offset": 0.1, "noise": 0.01},
    ),
    "hidden_manifold": DatasetInfo(
        generate_hidden_manifold_model, 4, 2, "Goldt et al. 2020",
        "labels from a random network on a low-dimensional surface",
        {"n_features": 4, "manifold_dimension": 2},
    ),
    "hyperplanes": DatasetInfo(
        generate_hyperplanes_parity, 4, 2, _BOWLES,
        "even or odd number of random boundaries passed",
        {"n_features": 4, "n_hyperplanes": 3, "dim_hyperplanes": 2},
    ),
    "bars_and_stripes": DatasetInfo(
        _flat_bars_and_stripes, 16, 2, _BOWLES,
        "noisy 4 x 4 images with horizontal bars or vertical stripes",
        {"height": 4, "width": 4, "noise_std": 0.5},
    ),
    "spin_blobs": DatasetInfo(
        generate_spin_blobs, 8, 4, "qml-benchmarks",
        "bit strings near one of a few random strings",
        {"n_spins": 8, "n_blobs": 4, "p": 0.1},
    ),
    "8blobs": DatasetInfo(
        generate_8blobs, 16, 8, "qml-benchmarks",
        "noisy copies of eight 4 x 4 pictures", {"p": 0.05},
    ),
    "moons": DatasetInfo(
        generate_moons, 2, 2, _SKLEARN, "two interleaving half circles",
        {"noise": 0.1},
    ),
    "circles": DatasetInfo(
        generate_circles, 2, 2, _SKLEARN, "a circle inside a circle",
        {"noise": 0.05, "factor": 0.5},
    ),
    "xor": DatasetInfo(
        generate_xor, 2, 2, _CLASSIC, "sign of the product of the features",
        {"n_features": 2, "noise": 0.05},
    ),
    "spirals": DatasetInfo(
        generate_spirals, 2, 2, _CLASSIC, "two interleaved spirals",
        {"turns": 1.5, "noise": 0.02},
    ),
    "checkerboard": DatasetInfo(
        generate_checkerboard, 2, 2, _CLASSIC, "squares of a board",
        {"n_squares": 3},
    ),
    "blobs": DatasetInfo(
        generate_blobs, 2, 3, _SKLEARN, "one Gaussian cloud per class",
        {"n_features": 2, "n_classes": 3, "cluster_std": 1.0},
    ),
    "gaussian_quantiles": DatasetInfo(
        generate_gaussian_quantiles, 2, 2, _SKLEARN,
        "inside or outside a sphere in a Gaussian cloud",
        {"n_features": 2, "n_classes": 2},
    ),
    "iris": DatasetInfo(load_iris, 4, 3, "Fisher 1936", "species of flower", size=150),
    "wine": DatasetInfo(load_wine, 13, 3, "UCI", "grower of a wine", size=178),
    "breast_cancer": DatasetInfo(
        load_breast_cancer, 30, 2, "UCI", "malignant or benign tumour", size=569
    ),
    "digits": DatasetInfo(load_digits, 64, 10, "UCI", "handwritten digit", size=1797),
    "adhoc": DatasetInfo(
        generate_adhoc, 2, 2, "Havlíček et al. 2019",
        "sign of a measurement after a quantum feature map",
        {"n_features": 2, "gap": 0.3},
    ),
    "discrete_log": DatasetInfo(
        generate_discrete_log, 13, 2, "Liu et al. 2021",
        "which half the discrete logarithm of a number falls in",
        {"p": 8191, "generator": 17},
    ),
    "engineered": DatasetInfo(
        generate_engineered, 4, 2, "Huang et al. 2021",
        "labels made to favour the projected quantum kernel",
        {"n_features": 4},
    ),
    "ising_phases": DatasetInfo(
        generate_ising_phases, 12, 2, "Pfeuty 1979",
        "ordered or disordered ground state of a spin chain",
        {"n_spins": 6},
    ),
    "entanglement": DatasetInfo(
        generate_entanglement, 15, 2, "Peres 1996, Horodecki et al. 1996",
        "entangled or not: a two-qubit state from its Pauli expectations",
    ),
    "labeling_cosets": DatasetInfo(
        generate_labeling_cosets, 4, 2, "Glick et al. 2021",
        "which of two cosets a set of qubit rotations belongs to",
        {"n_features": 4},
    ),
    "cluster_phases": DatasetInfo(
        generate_cluster_phases, 14, 2, "Cong et al. 2019",
        "hidden-order or plain ground state of a spin chain", {"n_spins": 8},
    ),
    "xxz_phases": DatasetInfo(
        generate_xxz_phases, 14, 2, "Huang et al. 2022",
        "which neighbours pair up in a chain of spins", {"n_spins": 8},
    ),
    "ntangled": DatasetInfo(
        generate_ntangled, 9, 2, "Schatzki et al. 2021",
        "weakly or strongly entangled state of three qubits", {"n_qubits": 3},
    ),
    "graph_connectivity": DatasetInfo(
        generate_graph_connectivity, 10, 2, "Schatzki et al. 2024",
        "is a random graph in one piece, from its edges", {"n_nodes": 5},
    ),
    "forrelation": DatasetInfo(
        generate_forrelation, 12, 2, "Jäger and Krems 2023",
        "does a list of simple functions fit together",
        {"n_bits": 4, "n_functions": 3},
    ),
}  # fmt: skip

REGRESSION_REGISTRY: dict[str, DatasetInfo] = {
    "sine": DatasetInfo(generate_sine, 1, 0, _CLASSIC, "a wave"),
    "linear": DatasetInfo(
        generate_linear_regression, 4, 0, _SKLEARN, "a linear function",
        {"n_features": 4},
    ),
    "friedman1": DatasetInfo(generate_friedman1, 5, 0, "Friedman 1991", "see docs"),
    "friedman2": DatasetInfo(generate_friedman2, 4, 0, "Friedman 1991", "see docs"),
    "friedman3": DatasetInfo(generate_friedman3, 4, 0, "Friedman 1991", "see docs"),
    "diabetes": DatasetInfo(
        load_diabetes, 10, 0, "Efron et al. 2004", "disease progression", size=442
    ),
    "ising_energy": DatasetInfo(
        generate_ising_energy, 6, 0, "Pfeuty 1979",
        "ground state energy of a spin chain from its fields", {"n_spins": 6},
    ),
    "heisenberg_correlation": DatasetInfo(
        generate_heisenberg_correlation, 7, 0, "Huang et al. 2022",
        "link between two spins of a small magnet from its couplings",
        {"rows": 2, "columns": 3},
    ),
    "narma": DatasetInfo(
        generate_narma, 10, 0, "Atiya and Parlos 2000",
        "time series: next output from the last inputs", {"order": 10},
        ordered=True,
    ),
    "mackey_glass": DatasetInfo(
        generate_mackey_glass, 4, 0, "Mackey and Glass 1977",
        "time series: a chaotic signal 6 steps ahead", ordered=True,
    ),
    "lorenz": DatasetInfo(
        generate_lorenz, 3, 0, "Lorenz 1963",
        "time series: the next point of a chaotic system", ordered=True,
    ),
}  # fmt: skip


def list_datasets(task: str = "classification") -> pd.DataFrame:
    """All datasets that ``run_benchmark`` accepts by name.

    Args:
        task: ``"classification"`` or ``"regression"``.

    Returns:
        One row per dataset with ``name``, ``n_features``, ``n_classes`` (0 for
        regression), ``size`` (of a real dataset; generators make any number),
        ``source`` and ``description``. The sizes are those of the default
        arguments.

    Raises:
        ValueError: For another task.

    Example:
        >>> from qcml.data import list_datasets
        >>> table = list_datasets()
        >>> int(table.set_index("name").loc["8blobs", "n_classes"])
        8
    """
    registries = {"classification": REGISTRY, "regression": REGRESSION_REGISTRY}
    if task not in registries:
        raise ValueError(f"task must be one of {sorted(registries)}, got {task!r}.")
    columns = ("n_features", "n_classes", "size", "source", "description")
    rows = [
        {"name": name, **{c: getattr(info, c) for c in columns}}
        for name, info in registries[task].items()
    ]
    table = pd.DataFrame(rows, columns=["name", *columns])
    return table.astype({"size": "Int64"})
