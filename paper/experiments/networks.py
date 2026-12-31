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

A trained circuit needs thousands of simulations for every setting, so this study uses
fewer settings and samples than M4: the datasets of M4, 20 seeds, 6 settings per model
and at most 200 points. The two re-uploading circuits differ only in their entangling
gates; the test between them is in ``ENTANGLEMENT_TEST.md``. Two trained circuits of
qcml are left out: the tree tensor network needs a number of features that is a power of
two, and the dressed circuit took about 3 minutes a run (10 at worst) in a trial.

    python paper/experiments/networks.py OUTPUT_DIR --runs RUNS_DIR
"""

from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path

import common
import pandas as pd
import study
from scipy.stats import wilcoxon

from qcml.bench import run_benchmark

BUDGET = 6
# Seeds below 10 were seen before the entanglement test was committed.
FIRST_SEED = 10
CIRCUIT = {"n_layers": [2, 5, 10], "learning_rate": [0.01, 0.05]}
ENTANGLED = "Data re-uploading"
SEPARABLE = "Data re-uploading, no entanglement"
MODELS = {
    ENTANGLED: ("DataReuploadingClassifier", CIRCUIT),
    SEPARABLE: ("DataReuploadingClassifierSeparable", CIRCUIT),
    "IQP circuit": ("IQPVariationalClassifier", CIRCUIT),
    "Circuit-centric": ("CircuitCentricClassifier", CIRCUIT),
    "Separable circuit": (
        "SeparableVariationalClassifier",
        {"encoding_layers": [1, 3, 5], "learning_rate": [0.01, 0.05]},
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


def entanglement_test(results: pd.DataFrame) -> dict:
    """The test of ``ENTANGLEMENT_TEST.md``."""
    sets = study.describe_datasets()
    chosen = sets[(sets["n_features"] >= 4) & (sets["group"] != "made for quantum")]
    means = results.groupby(["dataset", "model"])["test_score"].mean().unstack()
    names = [name for name in chosen["dataset"] if name in means.index]
    gain = (means[ENTANGLED] - means[SEPARABLE])[names]
    return {
        "datasets": len(gain),
        "higher": int((gain > 0).sum()),
        "mean_difference": float(gain.mean()),
        "p": float(wilcoxon(gain).pvalue),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--runs", type=Path, required=True, help="folder for raw runs")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--n-samples", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--datasets", nargs="+", help="only these, to try the script")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    warnings.filterwarnings("ignore")
    args.output.mkdir(parents=True, exist_ok=True)
    args.runs.mkdir(parents=True, exist_ok=True)
    made = study.NEUTRAL + study.MADE_FOR_QUANTUM
    small = {n: study.KEEL[n] for n in study.KEEL if n not in study.REDUCED}
    parts = []
    for name, datasets, scalings in (
        ("networks", {n: n for n in made} | small, study.SCALINGS),
        (
            "networks_reduced",
            {n: study.KEEL[n] for n in study.REDUCED},
            study.REDUCTIONS,
        ),
    ):
        if args.datasets:
            datasets = {n: d for n, d in datasets.items() if n in args.datasets}
        if not datasets:
            continue
        parts.append(
            run_benchmark(
                MODELS,
                datasets,
                seeds=range(FIRST_SEED, FIRST_SEED + args.seeds),
                n_samples=args.n_samples,
                test_size=study.TEST_SIZE,
                cv=3,
                budget=BUDGET,
                feature_scaling=scalings,
                metrics=("balanced_accuracy",),
                n_workers=args.workers,
                results_path=args.runs / f"{name}.csv",
            )
        )
    results = pd.concat(parts, ignore_index=True)
    study.analyse(
        results,
        args.output,
        "networks",
        study.BASELINE,
        budget=BUDGET,
        n_samples=args.n_samples,
    )
    test = entanglement_test(results)
    common.save([test], args.output, "networks_entanglement")
    print(test)


if __name__ == "__main__":
    main()
