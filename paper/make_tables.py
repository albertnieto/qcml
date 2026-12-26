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

"""Turn the result files in paper/data into LaTeX tables and numbers.

No number in the text is typed by hand if it comes from a measurement: this script
writes one file per table and ``numbers.tex``, a list of LaTeX commands.

    python paper/make_tables.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
DATA, OUT = HERE / "data", HERE / "generated"


def scientific(value: float) -> str:
    if value == 0:
        return "$0$"
    mantissa, exponent = f"{value:.0e}".split("e")
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


def escape(text: str) -> str:
    return text.replace("_", r"\_")


def table(name: str, columns: str, head: list[str], rows: list[list[str]]) -> None:
    lines = [rf"\begin{{tabular}}{{{columns}}}", r"\toprule"]
    lines += [" & ".join(head) + r" \\", r"\midrule"]
    lines += [r"\midrule" if row is None else " & ".join(row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (OUT / f"{name}.tex").write_text("\n".join(lines))


def meta(name: str) -> dict:
    return json.loads((DATA / f"{name}.meta.json").read_text())


def seconds(value: float) -> str:
    if np.isnan(value):
        return "--"
    if value < 1:
        return f"{1000 * value:.3g} ms"
    return f"{value:.1f} s"


def agreement(numbers: dict) -> None:
    data = pd.read_csv(DATA / "agreement.csv")
    if (data["max_abs_diff"] > data["tolerance"]).any():
        raise SystemExit("agreement.csv has a check above its tolerance")
    classical = data[data["area"] == "classical kernel"]
    rest = data[data["area"] != "classical kernel"]
    rows = []
    for reference, block in classical.groupby("reference", sort=False):
        kernels = block["name"].str.split(" ").str[0].nunique()
        rows.append(
            [
                f"{kernels} classical kernels, 3 backends",
                f"{reference}",
                f"{block['n_values'].sum():,}",
                scientific(block["max_abs_diff"].max()),
            ]
        )
    for _, block in rest.groupby("area", sort=False):
        rows.append(None)
        rows += [
            [r["name"], r["reference"], f"{r['n_values']:,}"]
            + [scientific(r["max_abs_diff"])]
            for _, r in block.iterrows()
        ]
    table(
        "agreement",
        "llrr",
        ["What", "Reference", "Values", "Largest difference"],
        rows,
    )
    numbers["AgreementChecks"] = len(data)
    kernels = data[data["area"].str.contains("kernel")]
    numbers["KernelWorst"] = scientific(kernels["max_abs_diff"].max())


def backends(numbers: dict) -> None:
    data = pd.read_csv(DATA / "backends.csv")
    table(
        "backends",
        "lrr",
        ["Circuit", "Amplitudes", "Largest difference"],
        [
            [r["name"], f"{r['n_values']:,}", scientific(r["max_abs_diff"])]
            for _, r in data.iterrows()
        ],
    )
    numbers["BackendWorst"] = scientific(data["max_abs_diff"].max())


def timing(numbers: dict) -> None:
    data = pd.read_csv(DATA / "timing.csv")
    sizes = data[["qubits", "points"]].drop_duplicates().sort_values(["qubits"])
    cells = data.set_index(["library", "qubits", "points"])
    libraries = list(dict.fromkeys(data["library"]))
    median = cells["median_seconds"]
    table(
        "timing",
        "l" + "r" * len(sizes),
        ["Library", *(f"{q} / {p}" for q, p in sizes.to_numpy())],
        [
            [library, *(seconds(median[library, q, p]) for q, p in sizes.to_numpy())]
            for library in libraries
        ],
    )
    first = data[data["library"] == "qcml"]["first_seconds"]
    numbers["FirstCallMax"] = seconds(first.max())
    numbers["TimingWorst"] = scientific(data["max_abs_diff"].max())
    numbers["TimingRepeats"] = int(data["repeats"].max())
    by_size = data.pivot(index=["qubits", "points"], columns="library")
    ratio = by_size["median_seconds"].drop(columns="qcml")
    hand = ratio["PennyLane (by hand)"] / by_size["median_seconds"]["qcml"]
    numbers["HandRatioMin"] = f"{hand.min():.1f}"
    numbers["HandRatioMax"] = f"{hand.max():.1f}"
    others = ratio.drop(columns="PennyLane (by hand)")
    others = others.div(by_size["median_seconds"]["qcml"], axis=0)
    for size, qubits in (("Small", 4), ("Large", 12)):
        for end, value in (
            ("Min", np.nanmin(others.loc[qubits])),
            ("Max", np.nanmax(others.loc[qubits])),
        ):
            numbers[f"{size}Ratio{end}"] = f"{value:.{0 if value > 10 else 1}f}"


def study(numbers: dict) -> None:
    scores = pd.read_csv(DATA / "study_scores.csv")
    tests = pd.read_csv(DATA / "study_tests.csv").set_index(["dataset", "model"])
    info, ranks = meta("study_ranks"), pd.read_csv(DATA / "study_ranks.csv")
    sets = pd.read_csv(DATA / "study_datasets.csv")
    models = list(dict.fromkeys(scores["model"]))
    baseline = "SVM (RBF)"
    means = scores.pivot_table(index="dataset", columns="model", values="test_score")
    rows = []
    for group, block in sets.groupby("group", sort=False):
        if group == "made for quantum":
            rows.append(None)
        for _, dataset in block.iterrows():
            name = dataset["dataset"]
            row = [escape(name), str(dataset["n_features"])]
            best = means.loc[name].round(3).max()
            for model in models:
                value = means.loc[name, model]
                cell = f"{value:.3f}"[1:] if value < 0.9995 else "1.00"
                if round(value, 3) == best:
                    cell = rf"\textbf{{{cell}}}"
                if model != baseline and tests.loc[(name, model), "p_holm"] < 0.05:
                    better = tests.loc[(name, model), "mean_diff"] > 0
                    cell += r"$^{+}$" if better else r"$^{-}$"
                row.append(cell)
            rows.append(row)
    rank = ranks.set_index("model")["mean_rank"]
    rows += [None, ["mean rank", ""] + [f"{rank[model]:.1f}" for model in models]]
    short = {
        "ZZ kernel": "ZZ",
        "IQP kernel": "IQP",
        "Projected kernel": "Proj.",
        "Separable kernel": "Sep.",
        baseline: "RBF",
        "SVM (Matérn)": "Matérn",
        "Logistic regression": "LogReg",
        "Random forest": "Forest",
        "Gradient boosting": "Boost.",
    }
    table(
        "study",
        "lr" + "l" * len(models),
        ["Dataset", "$d$", *(short[model] for model in models)],
        rows,
    )
    quantum = ["ZZ kernel", "IQP kernel", "Projected kernel", "Separable kernel"]
    neutral = set(sets.loc[sets["group"] != "made for quantum", "dataset"])
    significant = tests[tests["p_holm"] < 0.05].reset_index()
    significant = significant[significant["model"].isin(quantum)]
    inside = significant["dataset"].isin(neutral)
    numbers |= {
        "StudySeeds": info["seeds"],
        "StudyBudget": info["budget"],
        "StudyRuns": f"{info['runs']:,}",
        "StudyFailed": info["failed_runs"],
        "StudyDatasets": len(sets),
        "RankDatasets": info["n_datasets"],
        "RankFriedman": scientific(info["friedman_p"]),
        "RankCD": f"{info['critical_difference']:.1f}",
        "QuantumBetter": int((significant["mean_diff"] > 0)[inside].sum()),
        "QuantumWorse": int((significant["mean_diff"] < 0)[inside].sum()),
        "QuantumTests": len(quantum) * len(neutral),
        "RankRBF": f"{rank[baseline]:.1f}",
        "RankSeparable": f"{rank['Separable kernel']:.1f}",
        "EngineeredP": f"{tests.loc[('engineered', 'Projected kernel'), 'p_holm']:.2f}",
        "AdhocZZ": f"{means.loc['adhoc', 'ZZ kernel']:.3f}",
        "AdhocRBF": f"{means.loc['adhoc', baseline]:.3f}",
        "EngineeredProj": f"{means.loc['engineered', 'Projected kernel']:.3f}",
        "EngineeredRBF": f"{means.loc['engineered', baseline]:.3f}",
    }


def main() -> None:
    OUT.mkdir(exist_ok=True)
    numbers: dict = {}
    for write in (agreement, backends, timing, study):
        write(numbers)
    libraries = meta("timing")["libraries"]
    for command, name in (
        ("VersionQcml", "qcml"),
        ("VersionPennyLane", "pennylane"),
        ("VersionQiskit", "qiskit"),
        ("VersionQiskitML", "qiskit-machine-learning"),
        ("VersionSqulearn", "squlearn"),
        ("VersionJax", "jax"),
        ("VersionSklearn", "scikit-learn"),
    ):
        numbers[command] = libraries[name]
    (OUT / "numbers.tex").write_text(
        "".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in numbers.items())
    )


if __name__ == "__main__":
    main()
