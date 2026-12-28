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

"""M4: quantum kernels against tuned classical models, with one protocol for all.

Every model gets the same number of settings to try and the same choices of feature
scaling. Settings are chosen by cross-validation on the training part only, and scaling
and PCA are fitted inside each training fold. The run can be stopped and continued.

    python paper/experiments/study.py OUTPUT_DIR --runs RUNS_DIR [--seeds 20] [--workers 4]
"""

from __future__ import annotations

import argparse
import functools
import logging
import warnings
from pathlib import Path

import common
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from qcml.bench import compare, run_benchmark
from qcml.bench.statistics import holm, rank_models
from qcml.data.registry import REGISTRY
from qcml.kernels import (
    iqp_embedding_kernel,
    projected_quantum_kernel,
    separable_kernel,
    zz_feature_map_kernel,
)

BUDGET = 24
C = [0.1, 1, 10, 100]
BASELINE = "SVM (RBF)"


def svm(kernel, **options):
    """The same support vector machine for every kernel, quantum or classical.

    qcml's own quantum classifiers rescale their inputs to [-pi/2, pi/2]; here the
    kernels are used directly, so that no model has a hidden preprocessing step.
    """
    return "SVCCustom", {"kernel": [kernel], "C": C, **options}


QUANTUM = {
    "ZZ kernel": svm(
        zz_feature_map_kernel, kernel_params=[{"repeats": n} for n in (1, 2)]
    ),
    "IQP kernel": svm(
        iqp_embedding_kernel, kernel_params=[{"repeats": n} for n in (1, 2)]
    ),
    "Projected kernel": svm(
        projected_quantum_kernel,
        kernel_params=[{"gamma": g} for g in (0.01, 0.1, 1.0, 10.0)],
    ),
    "Separable kernel": svm(
        separable_kernel, kernel_params=[{"encoding_layers": n} for n in (1, 2)]
    ),
}
SMOOTH = {
    **QUANTUM,
    BASELINE: svm("rbf", gamma=["scale", 0.01, 0.1, 1.0, 10.0]),
    "SVM (Matérn)": svm(
        "matern",
        kernel_params=[{"length_scale": s} for s in (0.1, 0.3, 1.0, 3.0, 10.0)],
    ),
    "Logistic regression": (
        "LogisticRegression",
        {"alpha": np.logspace(-3, 2, 8).tolist()},
    ),
}
# Rescaling a feature does not change a tree, so these models spend all their
# settings on their own hyperparameters.
TREES = {
    "Random forest": (
        "RandomForestClassifier",
        {
            "n_estimators": [100, 200],
            "max_depth": [None, 3, 6],
            "min_samples_leaf": [1, 3, 5],
            "max_features": ["sqrt", None],
        },
    ),
    "Gradient boosting": (
        "GradientBoostingClassifier",
        {
            "learning_rate": [0.03, 0.1, 0.3],
            "max_depth": [1, 2, 3],
            "n_estimators": [50, 100, 200],
        },
    ),
}
MODELS = SMOOTH | TREES
# The width of the input range is the "bandwidth" of a quantum kernel.
WIDTHS = [MinMaxScaler((0.0, w * np.pi)) for w in (0.1, 0.3, 1.0)]
SCALINGS = ["none", "standard", *WIDTHS]
NEUTRAL = [
    "linearly_separable",
    "two_curves",
    "hidden_manifold",
    "hyperplanes",
    "moons",
    "circles",
    "xor",
    "spirals",
    "checkerboard",
]
MADE_FOR_QUANTUM = ["adhoc", "engineered"]
# One qubit per feature, so every model sees at most this many principal components.
MAX_FEATURES = 8
PCA_STEPS = (StandardScaler(), PCA(MAX_FEATURES))
REDUCTIONS = [
    make_pipeline(*PCA_STEPS, *last)
    for last in ([], [StandardScaler()], *([width] for width in WIDTHS))
]
KEEL = {name: functools.partial(common.keel, name=name) for name in common.KEEL}
TEST_SIZE = 0.25
MARGIN = 0.03  # a difference in accuracy that we call unimportant


def keel_features(name: str) -> int:
    return common.keel_table(name)[0].shape[1]


REDUCED = [name for name in KEEL if keel_features(name) > MAX_FEATURES]


def describe_datasets() -> pd.DataFrame:
    """The features each model sees, and why the dataset is in the study."""
    groups = {
        "generated": NEUTRAL,
        "KEEL": list(KEEL),
        "made for quantum": MADE_FOR_QUANTUM,
    }
    rows = []
    for group, names in groups.items():
        for name in names:
            n = keel_features(name) if name in KEEL else REGISTRY[name].n_features
            rows.append(
                {
                    "dataset": name,
                    "original_features": n,
                    "n_features": min(n, MAX_FEATURES),
                    "group": group,
                }
            )
    return pd.DataFrame(rows)


def paired_tests(results: pd.DataFrame, models, baseline: str) -> pd.DataFrame:
    """Every model against the baseline on every dataset, with one correction.

    A KEEL dataset is split again for every seed, so its runs share samples and need
    the corrected test; the others are generated anew.
    """
    fixed = results["dataset"].isin(KEEL)
    tables = []
    for model in models:
        if model == baseline:
            continue
        for part, resampled in ((results[~fixed], None), (results[fixed], TEST_SIZE)):
            if len(part):
                table = compare(
                    part, model, baseline, margin=MARGIN, resampled=resampled
                )
                tables.append(table.assign(model=model))
    tests = pd.concat(tables, ignore_index=True)
    # One correction over all tests of the study, not one per model.
    tests["p_holm"] = holm(tests["p_value"])
    tests["p_equivalent_holm"] = holm(tests["p_equivalent"])
    return tests


def analyse(
    results: pd.DataFrame, output: Path, name: str, baseline: str, **info
) -> None:
    """Means, paired tests against the baseline, and ranks."""
    models = list(dict.fromkeys(results["model"]))
    describe_datasets().to_csv(output / "study_datasets.csv", index=False)
    columns = ["model", "dataset", "seed", "test_score", "n_settings", "fit_seconds"]
    results[columns].round(6).to_csv(output / f"{name}_scores.csv", index=False)
    paired_tests(results, models, baseline).to_csv(
        output / f"{name}_tests.csv", index=False
    )
    neutral = results[~results["dataset"].isin(MADE_FOR_QUANTUM)]
    ranking = rank_models(neutral)
    common.save(
        [{"model": m, "mean_rank": r} for m, r in ranking.ranks.items()],
        output,
        f"{name}_ranks",
        friedman_p=ranking.friedman_p,
        critical_difference=ranking.critical_difference,
        n_datasets=ranking.n_datasets,
        failed_runs=int((results["test_score"].isna()).sum()),
        runs=len(results),
        seeds=int(results["seed"].nunique()),
        baseline=baseline,
        margin=MARGIN,
        test_size=TEST_SIZE,
        **info,
    )
    print(ranking.ranks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--runs", type=Path, required=True, help="folder for raw runs")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--n-samples", type=int, default=500)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    warnings.filterwarnings("ignore")
    args.output.mkdir(parents=True, exist_ok=True)
    args.runs.mkdir(parents=True, exist_ok=True)

    small = {name: KEEL[name] for name in KEEL if name not in REDUCED}
    plain = {name: name for name in NEUTRAL + MADE_FOR_QUANTUM} | small
    reduced = {name: KEEL[name] for name in REDUCED}
    parts = [
        run_benchmark(
            models,
            datasets,
            seeds=range(args.seeds),
            n_samples=args.n_samples,
            test_size=TEST_SIZE,
            cv=3,
            budget=BUDGET,
            feature_scaling=scalings,
            metrics=("balanced_accuracy",),
            n_workers=args.workers,
            results_path=args.runs / f"{name}.csv",
        )
        for name, models, datasets, scalings in (
            ("smooth", SMOOTH, plain, SCALINGS),
            ("smooth_reduced", SMOOTH, reduced, REDUCTIONS),
            ("trees", TREES, plain, ["none"]),
            ("trees_reduced", TREES, reduced, REDUCTIONS[:1]),
        )
    ]
    results = pd.concat(parts, ignore_index=True)
    analyse(
        results,
        args.output,
        "study",
        BASELINE,
        budget=BUDGET,
        n_samples=args.n_samples,
    )


if __name__ == "__main__":
    main()
