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

"""M6: how the scores of quantum kernels change with limited shots and with noise.

Training and testing both run on a simulated device that returns only counts. The
settings are fixed and equal in all conditions, so only the device changes.

    python paper/experiments/noise.py OUTPUT_DIR
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import common
import pandas as pd

from qcml.bench import compare_backends, noisy_backends
from qcml.models import (
    IQPKernelClassifier,
    ProjectedQuantumKernel,
    SeparableKernelClassifier,
)
from qcml.noise import NoiseModel

# (name, noise, shots). The noise is a depolarizing error after every gate; the
# error of a two-qubit gate is ten times that of a one-qubit gate, and a reading is
# wrong as often as a two-qubit gate fails.
CONDITIONS = [("exact", None, None)] + [
    (f"p={p:g}, {shots} shots", p, shots)
    for p, shots in (
        (0.0, 100),
        (0.0, 1000),
        (0.001, 1000),
        (0.005, 1000),
        (0.02, 1000),
    )
]
# One fixed setting each. The empty dictionary matters: without it, run_benchmark
# tunes the model on its default grid. The settings are the best of a small grid in
# the exact simulation, on seeds 100 to 109, which are not used here.
MODELS = {
    "IQP kernel": (IQPKernelClassifier(repeats=2, C=10, rescale=False), {}),
    "Separable kernel": (
        SeparableKernelClassifier(encoding_layers=1, C=10, rescale=True),
        {},
    ),
    "Projected kernel": (ProjectedQuantumKernel(C=10, rescale=False), {}),
}
DATASETS = [
    "linearly_separable",
    "moons",
    "circles",
    "xor",
    "spirals",
    "checkerboard",
    "two_curves",
    "hidden_manifold",
    "hyperplanes",
]


def noise_model(p: float) -> NoiseModel | None:
    if p == 0:
        return None
    return NoiseModel(depolarizing=p / 10, two_qubit_depolarizing=p, readout=p)


def one(seed: int, dataset: str, n_samples: int) -> pd.DataFrame:
    """All conditions for one dataset and seed, on the same data and split."""
    warnings.filterwarnings("ignore")
    tables = []
    for name, p, shots in CONDITIONS:
        backends = (
            {name: None}
            if shots is None
            else noisy_backends({name: noise_model(p)}, shots, seed=seed, ideal=False)
        )
        table = compare_backends(
            MODELS,
            [dataset],
            backends,
            seeds=[seed],
            n_samples=n_samples,
            test_size=0.25,
            cv=2,
        )
        if table["error"].str.startswith("data generation failed").all():
            return pd.DataFrame()  # no data for this seed, so no model gets it
        if (table["n_settings"] != 1).any():
            raise RuntimeError(f"tuned or failed: {table['error'].tolist()}")
        tables.append(table.assign(noise=p or 0.0, shots=shots or 0))
    return pd.concat(tables)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--n-samples", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)
    jobs = [(s, d) for d in DATASETS for s in range(args.seeds)]
    # Fresh processes: a copy of this one can block forever, because JAX has threads.
    context = multiprocessing.get_context("spawn")
    tables = []
    with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
        for table in pool.map(one, *zip(*jobs, strict=True), repeat(args.n_samples)):
            tables.append(table)
            print(f"{len(tables)} of {len(jobs)} done", flush=True)
    results = pd.concat(tables, ignore_index=True)
    if (results["error"] != "").any():
        raise RuntimeError(results.loc[results["error"] != "", "error"].iloc[0])
    columns = ["model", "dataset", "condition", "noise", "shots", "seed", "test_score"]
    common.save(
        results[columns].to_dict("records"),
        args.output,
        "noise",
        seeds=args.seeds,
        n_samples=args.n_samples,
        skipped=sum(table.empty for table in tables),
    )
    print(results.groupby(["model", "condition"], sort=False)["test_score"].mean())


if __name__ == "__main__":
    main()
