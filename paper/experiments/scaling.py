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

"""M6: do the quantum kernels change with the number of qubits?

The protocol of M4 at 4, 8 and 12 qubits, on the same datasets at every size: four
generated families made with that number of features, and every KEEL dataset of M4 with
at least 12 features, reduced to it by PCA. The datasets, seeds and settings were fixed
before any run. 16 qubits were planned and dropped for their cost: in a trial with 60
samples, one run of the projected kernel took 9 minutes.

    python paper/experiments/scaling.py OUTPUT_DIR --runs RUNS_DIR
"""

from __future__ import annotations

import argparse
import functools
import logging
import warnings
from pathlib import Path

import pandas as pd
import study
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from qcml.bench import run_benchmark
from qcml.data import (
    generate_hidden_manifold_model,
    generate_hyperplanes_parity,
    generate_linearly_separable,
    generate_two_curves,
)

SIZES = (4, 8, 12)
BUDGET = 12
MODELS = {name: study.SMOOTH[name] for name in [*study.QUANTUM, study.BASELINE]}
MODELS["Logistic regression"] = study.SMOOTH["Logistic regression"]
# The generators, with the parameters of the registry apart from the number of features.
GENERATED = {
    "linearly_separable": (generate_linearly_separable, {"margin": 0.1}),
    "two_curves": (generate_two_curves, {"degree": 3, "offset": 0.1, "noise": 0.01}),
    "hidden_manifold": (generate_hidden_manifold_model, {"manifold_dimension": 2}),
    "hyperplanes": (
        generate_hyperplanes_parity,
        {"n_hyperplanes": 3, "dim_hyperplanes": 2},
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--runs", type=Path, required=True, help="folder for raw runs")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--n-samples", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    warnings.filterwarnings("ignore")
    args.output.mkdir(parents=True, exist_ok=True)
    args.runs.mkdir(parents=True, exist_ok=True)
    keel = {
        name: load
        for name, load in study.KEEL.items()
        if study.keel_features(name) >= max(SIZES)
    }
    for d in args.sizes:
        generated = {
            name: functools.partial(generate, n_features=d, **parameters)
            for name, (generate, parameters) in GENERATED.items()
        }
        reduce = (StandardScaler(), PCA(d))
        widths = [make_pipeline(*reduce, width) for width in study.WIDTHS]
        reductions = [make_pipeline(*reduce), make_pipeline(*reduce, StandardScaler())]
        parts = [
            run_benchmark(
                MODELS,
                datasets,
                seeds=range(args.seeds),
                n_samples=args.n_samples,
                test_size=study.TEST_SIZE,
                cv=3,
                budget=BUDGET,
                feature_scaling=scalings,
                metrics=("balanced_accuracy",),
                n_workers=args.workers,
                results_path=args.runs / f"scaling_{d}_{name}.csv",
            )
            for name, datasets, scalings in (
                ("generated", generated, study.SCALINGS),
                ("keel", keel, reductions + widths),
            )
        ]
        study.analyse(
            pd.concat(parts, ignore_index=True),
            args.output,
            f"scaling_{d}",
            study.BASELINE,
            budget=BUDGET,
            n_samples=args.n_samples,
        )


if __name__ == "__main__":
    main()
