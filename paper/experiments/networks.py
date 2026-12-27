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

"""M5: trained quantum circuits against classical models, with the protocol of M4.

A trained circuit needs thousands of simulations for every setting, so this study is
smaller than M4: the datasets with at most 6 features, 5 seeds, 6 settings per model
and at most 200 points. The two circuits differ only in their entangling gates.

    python paper/experiments/networks.py OUTPUT_DIR --runs RUNS_DIR
"""

from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path

import study

from qcml.bench import run_benchmark
from qcml.data.registry import REGISTRY

BUDGET = 6
MAX_FEATURES = 6
CIRCUIT = {"n_layers": [2, 5, 10], "learning_rate": [0.01, 0.05]}
MODELS = {
    "Data re-uploading": ("DataReuploadingClassifier", CIRCUIT),
    "Data re-uploading, no entanglement": (
        "DataReuploadingClassifierSeparable",
        CIRCUIT,
    ),
    "Separable kernel": study.QUANTUM["Separable kernel"],
    study.BASELINE: study.SMOOTH[study.BASELINE],
    "Neural network": (
        "MLPClassifier",
        {
            "hidden_layer_sizes": [(16,), (64,), (32, 32)],
            "learning_rate_init": [0.001, 0.01],
            "alpha": [1e-4, 1e-2],
        },
    ),
    "Logistic regression": study.SMOOTH["Logistic regression"],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--runs", type=Path, required=True, help="folder for raw runs")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--n-samples", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    warnings.filterwarnings("ignore")
    args.output.mkdir(parents=True, exist_ok=True)
    args.runs.mkdir(parents=True, exist_ok=True)
    made = study.NEUTRAL + study.MADE_FOR_QUANTUM
    datasets = {n: n for n in made if REGISTRY[n].n_features <= MAX_FEATURES} | {
        name: load
        for name, load in study.KEEL.items()
        if study.keel_features(name) <= MAX_FEATURES
    }
    results = run_benchmark(
        MODELS,
        datasets,
        seeds=range(args.seeds),
        n_samples=args.n_samples,
        test_size=study.TEST_SIZE,
        cv=3,
        budget=BUDGET,
        feature_scaling=study.SCALINGS,
        n_workers=args.workers,
        results_path=args.runs / "networks.csv",
    )
    study.analyse(
        results,
        args.output,
        "networks",
        study.BASELINE,
        budget=BUDGET,
        n_samples=args.n_samples,
    )


if __name__ == "__main__":
    main()
