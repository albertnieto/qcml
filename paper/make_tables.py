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
from scipy.stats import t as student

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
    others = list(dict.fromkeys(data["backend"]))
    names = {
        "qcml": "qcml",
        "qiskit": "Qiskit",
        "cirq": "Cirq",
        "qutip": "QuTiP",
        "qulacs": "Qulacs",
    }
    worst = data.pivot(index="name", columns="backend", values="max_abs_diff")
    size = data.groupby("name")["n_values"].first()
    table(
        "backends",
        "lr" + "r" * len(others),
        ["Circuit", "Amplitudes", *(names[b] for b in others)],
        [
            [name, f"{size[name]:,}", *(scientific(worst.loc[name, b]) for b in others)]
            for name in dict.fromkeys(data["name"])
        ],
    )
    numbers["BackendWorst"] = scientific(data["max_abs_diff"].max())


def timing_table(name: str, data: pd.DataFrame) -> None:
    """One feature map and number of cores: later calls and the first call."""
    qubits = sorted(data["qubits"].unique())
    libraries = list(dict.fromkeys(data["library"]))
    cells = data.set_index(["library", "qubits"])
    rows = []
    for title, column in (
        ("Later calls (median)", "median_seconds"),
        ("First call", "first_seconds"),
    ):
        rows += [None] if rows else []
        rows.append([rf"\emph{{{title}}}", *[""] * len(qubits)])
        rows += [
            [library, *(seconds(cells.loc[(library, q), column]) for q in qubits)]
            for library in libraries
        ]
    table(name, "l" + "r" * len(qubits), ["Qubits", *(str(q) for q in qubits)], rows)


def timing(numbers: dict) -> None:
    every = pd.read_csv(DATA / "timing.csv")
    most = int(every["cores"].max())
    # The table of the text is the ZZ map on one core; the others go beside it.
    for name, feature_map, cores in (
        ("timing", "zz", 1),
        ("timing_cores", "zz", most),
        ("timing_iqp", "iqp", 1),
        ("timing_iqp_cores", "iqp", most),
    ):
        part = every[(every["map"] == feature_map) & (every["cores"] == cores)]
        timing_table(name, part)
    numbers["TimingCores"] = most
    data = every[(every["map"] == "zz") & (every["cores"] == 1)]
    qubits = sorted(data["qubits"].unique())
    info = meta("timing")
    numbers["TimingProcessor"] = info["processor"].split(" @")[0].replace("(R)", "")
    numbers["TimingPoints"] = int(data["points"].max())
    numbers["TimingLimit"] = f"{info['limit']:.0f}"
    numbers["TimingWorst"] = scientific(data["max_abs_diff"].max())
    numbers["TimingRepeats"] = int(data["repeats"].max())
    spread = data["max_seconds"] / data["min_seconds"]
    numbers["TimingSpread"] = f"{spread.median():.1f}"
    median = data.pivot(index="qubits", columns="library", values="median_seconds")
    first = data.pivot(index="qubits", columns="library", values="first_seconds")
    ratio = median.drop(columns="qcml").div(median["qcml"], axis=0)
    for size, q in (("Small", qubits[0]), ("Large", qubits[-1])):
        numbers[f"{size}Qubits"] = q
        for end, value in (("Min", ratio.loc[q].min()), ("Max", ratio.loc[q].max())):
            numbers[f"{size}Ratio{end}"] = f"{value:.{0 if value > 10 else 1}f}"
        numbers[f"FirstCall{size}"] = seconds(first.loc[q, "qcml"])
    # Where another library is faster, the text says so.
    numbers["TimingMiddleQubits"] = qubits[-2]
    for name, qubit in (("Middle", qubits[-2]), ("Large", qubits[-1])):
        numbers[f"{name}Next"] = ratio.loc[qubit].idxmin()
        numbers[f"{name}Seconds"] = seconds(median.loc[qubit, "qcml"])
        numbers[f"{name}NextSeconds"] = seconds(
            ratio.loc[qubit].min() * median.loc[qubit, "qcml"]
        )
    fastest = median.idxmin(axis=1)
    numbers["TimingFastestSizes"] = int((fastest == "qcml").sum())
    everywhere = every[every["cores"] == most].pivot(
        index=["map", "qubits"], columns="library", values="median_seconds"
    )
    cases = every.pivot(
        index=["map", "cores", "qubits"], columns="library", values="median_seconds"
    )
    if (cases.idxmin(axis=1) != "qcml").any():
        raise SystemExit("the text says that qcml is the fastest in every case")
    ratio = everywhere.drop(columns="qcml").div(everywhere["qcml"], axis=0)
    numbers["CoresRatioMin"] = f"{ratio.loc[('zz', qubits[-1])].min():.1f}"
    numbers["CoresSeconds"] = seconds(everywhere.loc[("zz", qubits[-1]), "qcml"])


SHORT = {
    "ZZ kernel": "ZZ",
    "IQP kernel": "IQP",
    "Projected kernel": "Proj.",
    "Separable kernel": "Sep.",
    "SVM (RBF)": "RBF",
    "SVM (Matérn)": "Matérn",
    "Logistic regression": "LogReg",
    "Random forest": "Forest",
    "Gradient boosting": "Boost.",
    "Data re-uploading": "Re-up.",
    "Data re-uploading, no entanglement": "Re-up. (sep.)",
    "Neural network": "MLP",
    "IQP circuit": "IQP circ.",
    "Circuit-centric": "Centric",
    "Separable circuit": "Sep. circ.",
}
QUANTUM = ["ZZ kernel", "IQP kernel", "Projected kernel", "Separable kernel"]
MADE = "made for quantum"


def verdicts(name: str) -> pd.DataFrame:
    """The tests of a study with one word per comparison."""
    tests = pd.read_csv(DATA / f"{name}_tests.csv")
    better = (tests["p_holm"] < 0.05) & (tests["mean_diff"] > 0)
    worse = (tests["p_holm"] < 0.05) & (tests["mean_diff"] < 0)
    equal = tests["p_equivalent_holm"] < 0.05
    # A difference can be real and still smaller than the margin; report it as real.
    tests["verdict"] = np.select(
        [better, worse, equal], ["better", "worse", "equal"], "open"
    )
    tests["small"] = equal
    return tests.merge(pd.read_csv(DATA / "study_datasets.csv"), on="dataset")


def score_table(name: str) -> pd.DataFrame:
    """Mean scores, with the marks of the tests against the baseline."""
    scores = pd.read_csv(DATA / f"{name}_scores.csv")
    tests = verdicts(name).set_index(["dataset", "model"])["verdict"]
    info, ranks = meta(f"{name}_ranks"), pd.read_csv(DATA / f"{name}_ranks.csv")
    sets = pd.read_csv(DATA / "study_datasets.csv")
    sets = sets[sets["dataset"].isin(scores["dataset"])]
    models = list(dict.fromkeys(scores["model"]))
    means = scores.pivot_table(index="dataset", columns="model", values="test_score")
    marks = {"better": "$^{+}$", "worse": "$^{-}$", "equal": "$^{=}$", "open": ""}
    rows = []
    for _, block in sets.groupby("group", sort=False):
        rows += [None] if rows else []
        for _, dataset in block.iterrows():
            key, d = dataset["dataset"], dataset["n_features"]
            star = r"$^{*}$" if d < dataset["original_features"] else ""
            row = [escape(key), f"{d}{star}"]
            best = means.loc[key].round(3).max()
            for model in models:
                value = means.loc[key, model]
                cell = f"{value:.3f}"[1:] if value < 0.9995 else "1.00"
                if round(value, 3) == best:
                    cell = rf"\textbf{{{cell}}}"
                if model != info["baseline"]:
                    cell += marks[tests[key, model]]
                row.append(cell)
            rows.append(row)
    rank = ranks.set_index("model")["mean_rank"]
    rows += [None, ["mean rank", "", *(f"{rank[model]:.1f}" for model in models)]]
    head = ["Dataset", "$d$", *(SHORT[model] for model in models)]
    table(name, "lr" + "l" * len(models), head, rows)
    return means


def counts(numbers: dict, prefix: str, tests: pd.DataFrame) -> None:
    numbers[f"{prefix}Tests"] = len(tests)
    for word in ("better", "worse", "equal", "open"):
        numbers[f"{prefix}{word.title()}"] = int((tests["verdict"] == word).sum())


def study(numbers: dict) -> None:
    means = score_table("study")
    tests, info = verdicts("study"), meta("study_ranks")
    rank = pd.read_csv(DATA / "study_ranks.csv").set_index("model")["mean_rank"]
    neutral = tests[tests["group"] != MADE]
    counts(numbers, "Quantum", neutral[neutral["model"].isin(QUANTUM)])
    counts(numbers, "SeparableStudy", neutral[neutral["model"] == "Separable kernel"])
    entangled = [m for m in QUANTUM if m != "Separable kernel"]
    counts(numbers, "Entangled", neutral[neutral["model"].isin(entangled)])
    mean_gaps(numbers, neutral[neutral["model"].isin(QUANTUM)])
    real = neutral[neutral["group"] == "KEEL"]
    counts(numbers, "Keel", real[real["model"].isin(QUANTUM)])
    keyed = tests.set_index(["dataset", "model"])
    numbers |= {
        "StudySeeds": info["seeds"],
        "StudyBudget": info["budget"],
        "StudySamples": info["n_samples"],
        "StudyMargin": f"{100 * info['margin']:.0f}",
        "StudyRuns": f"{info['runs']:,}",
        "StudyFailed": info["failed_runs"],
        "StudyDatasets": len(means),
        "StudyKeel": real["dataset"].nunique(),
        "StudyAllTests": len(tests),
        "RankDatasets": info["n_datasets"],
        "RankFriedman": scientific(info["friedman_p"]),
        "RankCD": f"{info['critical_difference']:.1f}",
        "AdhocZZ": f"{means.loc['adhoc', 'ZZ kernel']:.3f}",
        "AdhocRBF": f"{means.loc['adhoc', 'SVM (RBF)']:.3f}",
        "EngineeredProj": f"{means.loc['engineered', 'Projected kernel']:.3f}",
        "EngineeredRBF": f"{means.loc['engineered', 'SVM (RBF)']:.3f}",
        "EngineeredP": f"{keyed.loc[('engineered', 'Projected kernel'), 'p_holm']:.2g}",
    }
    for name, model in (
        ("RBF", "SVM (RBF)"),
        ("Matern", "SVM (Matérn)"),
        ("ZZ", "ZZ kernel"),
        ("IQP", "IQP kernel"),
        ("Projected", "Projected kernel"),
        ("Separable", "Separable kernel"),
        ("Forest", "Random forest"),
        ("Boosting", "Gradient boosting"),
        ("Logistic", "Logistic regression"),
    ):
        numbers[f"Rank{name}"] = f"{rank[model]:.1f}"


def mean_gaps(numbers: dict, neutral: pd.DataFrame) -> None:
    """Mean difference to the RBF kernel over datasets, with a 95% t interval."""
    if ((neutral["p_value"] < 0.05) & (neutral["mean_diff"] > 0)).any():
        raise SystemExit("the text says that no kernel is better, even uncorrected")
    numbers["LargestGain"] = f"{100 * neutral['mean_diff'].max():.1f}"
    for prefix, model in zip(("ZZ", "IQP", "Projected", "Separable"), QUANTUM):
        gap = 100 * neutral.loc[neutral["model"] == model, "mean_diff"]
        half = student.ppf(0.975, len(gap) - 1) * gap.std(ddof=1) / len(gap) ** 0.5
        numbers[f"Gap{prefix}"] = f"{gap.mean():+.1f}".replace("-", "$-$")
        numbers[f"Gap{prefix}Half"] = f"{half:.1f}"


CIRCUITS = {
    "Reup": "Data re-uploading",
    "ReupSep": "Data re-uploading, no entanglement",
    "IQPCircuit": "IQP circuit",
    "Centric": "Circuit-centric",
    "SepCircuit": "Separable circuit",
}


def networks(numbers: dict) -> None:
    means = score_table("networks")
    tests, info = verdicts("networks"), meta("networks_ranks")
    rank = pd.read_csv(DATA / "networks_ranks.csv").set_index("model")["mean_rank"]
    neutral = tests[tests["group"] != MADE]
    names = CIRCUITS | {"Mlp": "Neural network"}
    trained = neutral[neutral["model"].isin(CIRCUITS.values())]
    counts(numbers, "NetTrained", trained)
    if numbers["NetTrainedBetter"]:
        raise SystemExit("the text says that no trained circuit is better")
    for prefix, model in names.items():
        counts(numbers, f"Net{prefix}", neutral[neutral["model"] == model])
        numbers[f"NetRank{prefix}"] = f"{rank[model]:.1f}"
        gap = (means[model] - means["SVM (RBF)"])[neutral["dataset"].unique()]
        numbers[f"NetGap{prefix}"] = f"{100 * gap.mean():+.1f}".replace("-", "$-$")
    # The model puts three features on a qubit, so with fewer than four features there is
    # one qubit and both circuits are the same.
    entangled = (
        tests.set_index("dataset")["n_features"].loc[lambda d: d > 3].index.unique()
    )
    gain = 100 * (means[names["Reup"]] - means[names["ReupSep"]])
    judged = neutral.set_index("dataset")["n_features"].loc[lambda d: d > 3].index
    gains = gain[judged.unique()].sort_values()
    numbers["NetOneQubit"] = len(means) - len(entangled)
    numbers["NetTwoQubits"] = len(entangled)
    test = pd.read_csv(DATA / "networks_entanglement.csv").iloc[0]
    if len(gains) != test["datasets"]:
        raise SystemExit("the entanglement test used other datasets")
    numbers["NetGainTop"] = f"{gains.iloc[-1]:.1f}"
    numbers["NetGainTopName"] = escape(gains.index[-1])
    numbers["NetGainRest"] = f"{gains.iloc[:-1].mean():.1f}"
    numbers["NetGainMedian"] = f"{gains.median():.1f}"
    numbers |= {
        "NetEntDatasets": int(test["datasets"]),
        "NetEntHigher": int(test["higher"]),
        "NetEntMean": f"{100 * test['mean_difference']:+.1f}".replace("-", "$-$"),
        "NetEntP": f"{test['p']:.2g}",
    }
    scores = pd.read_csv(DATA / "networks_scores.csv")
    cost = scores.groupby("model")["fit_seconds"].median()
    numbers |= {
        "NetSeeds": info["seeds"],
        "NetBudget": info["budget"],
        "NetSamples": info["n_samples"],
        "NetDatasets": len(means),
        "NetNeutral": info["n_datasets"],
        "NetRuns": f"{info['runs']:,}",
        "NetFailed": info["failed_runs"],
        "NetRankRBF": f"{rank['SVM (RBF)']:.1f}",
        "NetRankSeparable": f"{rank['Separable kernel']:.1f}",
        "NetRankLogistic": f"{rank['Logistic regression']:.1f}",
        "NetFriedman": scientific(info["friedman_p"]),
        "NetCD": f"{info['critical_difference']:.1f}",
        "NetSecondsReup": f"{cost['Data re-uploading']:.0f}",
        "NetSecondsMlp": f"{cost['Neural network']:.0f}",
        "NetSecondsRBF": f"{cost['SVM (RBF)']:.1f}",
    }


def noise_changes() -> pd.DataFrame:
    """Accuracy in points minus the exact simulation, on the same data and split."""
    data = pd.read_csv(DATA / "noise.csv")
    keys = ["model", "dataset", "seed"]
    exact = data[data["condition"] == "exact"].set_index(keys)["test_score"]
    rest = data[data["condition"] != "exact"].copy()
    rest["change"] = (
        100
        * (
            rest["test_score"].to_numpy()
            - exact.loc[rest[keys].itertuples(index=False)]
        ).to_numpy()
    )
    groups = rest.groupby(["model", "noise", "shots"], sort=False)["change"]
    out = groups.agg(["mean", "std", "size"]).reset_index()
    out["half"] = 1.96 * out["std"] / np.sqrt(out["size"])
    return out


def noise(numbers: dict) -> None:
    changes, info = noise_changes(), meta("noise")
    exact = pd.read_csv(DATA / "noise.csv").query("condition == 'exact'")
    numbers["NoiseSeeds"], numbers["NoiseSamples"] = info["seeds"], info["n_samples"]
    numbers["NoiseDatasets"] = exact["dataset"].nunique()
    keyed = changes.set_index(["model", "noise", "shots"])
    for prefix, model in (
        ("IQP", "IQP kernel"),
        ("Sep", "Separable kernel"),
        ("Proj", "Projected kernel"),
    ):
        base = 100 * exact[exact["model"] == model]["test_score"].mean()
        numbers[f"NoiseExact{prefix}"] = f"{base:.1f}"
        for tag, key in (
            ("FewShots", (0.0, 100)),
            ("Shots", (0.0, 1000)),
            ("Low", (0.001, 1000)),
            ("Mid", (0.005, 1000)),
            ("High", (0.02, 1000)),
        ):
            row = keyed.loc[(model, *key)]
            mean = round(row["mean"], 1) + 0.0  # no "-0.0"
            text = rf"{mean:+.1f} $\pm$ {row['half']:.1f}".replace("-", "$-$", 1)
            numbers[f"Noise{tag}{prefix}"] = text
    # The text states these three; stop if new results contradict it.
    numbers["NoiseRuns"] = int(changes["size"].iloc[0])
    for model in ("IQP kernel", "Separable kernel", "Projected kernel"):
        rows = keyed.loc[model]
        shots, few = rows.loc[(0.0, 1000)], rows.loc[(0.0, 100)]
        if few["mean"] > rows.loc[(0.02, 1000), "mean"]:
            raise SystemExit(f"{model}: 100 shots no longer cost more than p = 0.02")
        if abs(rows.loc[(0.005, 1000), "mean"] - shots["mean"]) > 1:
            raise SystemExit(f"{model}: p = 0.005 now costs more than a point")
        if (shots["mean"] + shots["half"] < 0) == (model == "Projected kernel"):
            raise SystemExit(f"{model}: the loss with 1000 shots changed")


def scaling(numbers: dict) -> None:
    """Mean accuracy over the datasets, per model and number of qubits."""
    sizes = sorted(int(p.stem.split("_")[1]) for p in DATA.glob("scaling_*_scores.csv"))
    means = pd.DataFrame(
        {
            d: pd.read_csv(DATA / f"scaling_{d}_scores.csv")
            .groupby(["model", "dataset"], sort=False)["test_score"]
            .mean()
            .groupby("model", sort=False)
            .mean()
            for d in sizes
        }
    )
    ranks = {
        d: pd.read_csv(DATA / f"scaling_{d}_ranks.csv").set_index("model")["mean_rank"]
        for d in sizes
    }
    rows = [
        [model, *(f"{means.loc[model, d]:.3f} ({ranks[d][model]:.1f})" for d in sizes)]
        for model in means.index
    ]
    table("scaling", "l" + "r" * len(sizes), ["Qubits", *map(str, sizes)], rows)
    info = meta(f"scaling_{sizes[0]}_ranks")
    numbers["ScaleDatasets"] = info["n_datasets"]
    numbers["ScaleLargest"] = sizes[-1]
    numbers["ScaleSeeds"], numbers["ScaleSamples"] = info["seeds"], info["n_samples"]
    numbers["ScaleCD"] = f"{info['critical_difference']:.1f}"
    numbers["ScaleBudget"] = info["budget"]
    worse = {}
    for d in sizes:
        tests = pd.read_csv(DATA / f"scaling_{d}_tests.csv")
        if (tests[tests["model"].isin(QUANTUM)]["p_holm"] < 0.05).any():
            raise SystemExit("a quantum kernel now differs significantly at one size")
        if ranks[d].idxmin() != "SVM (RBF)":
            raise SystemExit(f"the RBF kernel no longer has the best rank at {d}")
        gaps = ranks[d][QUANTUM] - ranks[d]["SVM (RBF)"]
        worse[d] = set(gaps.index[gaps > info["critical_difference"]])
        mean = 100 * tests.groupby("model")["mean_diff"].mean()
        size = {sizes[0]: "Small", sizes[-1]: "Large"}.get(d)
        if size:
            for model in QUANTUM:
                text = f"{mean[model]:+.1f}".replace("-", "$-$")
                numbers[f"Scale{size}{model.split()[0]}"] = text
    projected = {"Projected kernel"}
    expected = [projected, projected | {"ZZ kernel"}, projected | {"ZZ kernel"}]
    if [worse[d] for d in sizes] != expected:
        raise SystemExit(
            f"the text on the ranks of the scaling study is wrong: {worse}"
        )


def main() -> None:
    OUT.mkdir(exist_ok=True)
    numbers: dict = {}
    for write in (agreement, backends, timing, study, networks, noise, scaling):
        write(numbers)
    libraries = meta("timing")["libraries"]
    for command, name in (
        ("VersionQcml", "qcml"),
        ("VersionPennyLane", "pennylane"),
        ("VersionQiskit", "qiskit"),
        ("VersionQiskitML", "qiskit-machine-learning"),
        ("VersionSqulearn", "squlearn"),
        ("VersionJax", "jax"),
        ("VersionCirq", "cirq-core"),
        ("VersionQutip", "qutip"),
        ("VersionQulacs", "qulacs"),
        ("VersionSklearn", "scikit-learn"),
    ):
        numbers[command] = libraries[name]
    numbers["TimingCommit"] = meta("timing")["commit"]
    others = {meta(p.name[: -len(".meta.json")])["commit"] for p in DATA.glob("*.json")}
    others -= {numbers["TimingCommit"]}
    if len(others) != 1:
        raise SystemExit(f"the text names one commit for all studies: {others}")
    numbers["Commit"] = others.pop()
    (OUT / "numbers.tex").write_text(
        "".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in numbers.items())
    )


if __name__ == "__main__":
    main()
