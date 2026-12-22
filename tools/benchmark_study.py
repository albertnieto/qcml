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

"""Reproduce the benchmark study shown in docs/results.md.

Usage:
    python tools/benchmark_study.py OUTPUT_DIR [--seeds 20] [--n-samples 200]

It writes ``runs.csv`` (one row per run, saved after every run, so you can stop and
continue), ``summary.md`` (mean ± std table) and ``comparisons.txt`` (paired tests
of every quantum model against RBF-SVC). The numbers in the documentation come from
exactly this script.
"""

from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path

from qcml.bench import compare, run_benchmark, summarize, to_markdown

C_GRID = [0.1, 1, 10, 100]

# Every model searches a grid of 4 to 12 settings with the same cross-validation.
MODELS = {
    "SVC (RBF)": ("SVC", {"C": C_GRID, "gamma": ["scale", 0.1, 1.0]}),
    "SVC (linear)": ("LinearSVC", {"C": C_GRID}),
    "IQP kernel": ("IQPKernelClassifier", {"C": C_GRID, "repeats": [1, 2]}),
    "Projected quantum kernel": (
        "ProjectedQuantumKernel",
        {"C": C_GRID, "gamma_factor": [0.1, 1.0, 10.0]},
    ),
    "Separable kernel": (
        "SeparableKernelClassifier",
        {"C": C_GRID, "encoding_layers": [1, 2]},
    ),
    "SVC (Matern)": (
        "SVCCustom",
        {
            "kernel": ["matern"],
            "C": C_GRID,
            "kernel_params": [{"length_scale": s} for s in (0.3, 1.0, 3.0)],
        },
    ),
    "SVC (rational quadratic)": (
        "SVCCustom",
        {
            "kernel": ["rational_quadratic"],
            "C": C_GRID,
            "kernel_params": [{"length_scale": s} for s in (0.3, 1.0, 3.0)],
        },
    ),
}
# Extra models on the realsv simulator (``--realsv``; realsv is not public yet).
REALSV_MODELS = {
    "SVC (RBF)": MODELS["SVC (RBF)"],
    "Variational (realsv)": (
        "RealSVVariationalClassifier",
        {"n_layers": [2, 4], "learning_rate": [0.05, 0.1]},
    ),
    "Re-uploading (realsv)": (
        "RealSVReuploadingClassifier",
        {"n_layers": [2, 4], "learning_rate": [0.05, 0.1]},
    ),
    "Kitchen sinks (realsv)": (
        "RealSVQuantumKitchenSinks",
        {"n_episodes": [10, 30], "C": [1, 10]},
    ),
    "Aligned kernel (realsv)": (
        "RealSVAlignedKernelClassifier",
        {"C": [1, 10], "max_iter_scaling": [10]},
    ),
}
DATASETS = ["linearly_separable", "two_curves", "hidden_manifold", "hyperplanes"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--n-samples", type=int, default=200)
    parser.add_argument("--cv", type=int, default=3)
    parser.add_argument(
        "--realsv", action="store_true", help="run the realsv models instead"
    )
    args = parser.parse_args()
    models = REALSV_MODELS if args.realsv else MODELS

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    warnings.filterwarnings("ignore")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = run_benchmark(
        models,
        DATASETS,
        seeds=range(args.seeds),
        n_samples=args.n_samples,
        cv=args.cv,
        results_path=args.output_dir / "runs.csv",
    )
    table = summarize(results)
    (args.output_dir / "summary.md").write_text(to_markdown(table) + "\n")
    lines = []
    for model in models:
        if model != "SVC (RBF)":
            lines.append(f"{model} (a) vs SVC (RBF) (b)")
            lines.append(compare(results, model, "SVC (RBF)").to_string(index=False))
            lines.append("")
    (args.output_dir / "comparisons.txt").write_text("\n".join(lines))
    print(table.to_string(index=False))
    print(f"Failed runs: {int((results['error'] != '').sum())}")


if __name__ == "__main__":
    main()
