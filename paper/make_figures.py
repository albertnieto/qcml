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

"""Draw the figures of the paper from the result files in paper/data.

python paper/make_figures.py
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from make_tables import DATA, MADE, OUT, QUANTUM, noise_changes, verdicts

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
# The first six were checked for colour-blind readers; every colour also has its own
# marker, which tells the last two apart.
COLORS = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#7a52c7",
    "#6b6b6b",
]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<"]
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "axes.formatter.use_mathtext": True,
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)


def save(figure, name: str) -> None:
    figure.savefig(
        OUT / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None}
    )
    plt.close(figure)


def timing() -> None:
    data = pd.read_csv(DATA / "timing.csv").query("map == 'zz' and cores == 1")
    figure, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
    for axis, column, title in (
        (axes[0], "median_seconds", "Later calls (median, range)"),
        (axes[1], "first_seconds", "First call"),
    ):
        for (library, block), color, marker in zip(
            data.groupby("library", sort=False), COLORS, MARKERS, strict=False
        ):
            axis.plot(
                block["qubits"],
                block[column],
                color=color,
                marker=marker,
                markersize=5.5,
                markeredgecolor="white",
                markeredgewidth=0.7,
                linewidth=1.6,
                label=library,
            )
            if column == "median_seconds":
                axis.vlines(
                    block["qubits"], block["min_seconds"], block["max_seconds"], color
                )
        axis.set(yscale="log", xlabel="Qubits", xticks=data["qubits"].unique())
        axis.set_title(title, fontsize=9, loc="left")
    axes[0].set_ylabel("Seconds")
    figure.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncols=3,
        bbox_to_anchor=(0.5, 0.02),
    )
    figure.tight_layout()
    save(figure, "fig_timing")


VERDICTS = {
    "better": ("significantly better", COLORS[0], "^"),
    "worse": ("significantly worse", COLORS[1], "v"),
    "equal": ("equal within 3 points", COLORS[2], "o"),
    "open": ("not decided", "#9a9a9a", "x"),
}


def study() -> None:
    tests = verdicts("study")
    order = tests.drop_duplicates("dataset")[["dataset", "group"]]
    groups = ["generated", "KEEL", MADE]
    order = pd.concat([order[order["group"] == g] for g in groups])
    position, y = {}, 0.0
    for group in groups:
        for name in order.loc[order["group"] == group, "dataset"]:
            position[name] = y
            y += 1
        y += 0.8
    figure, axes = plt.subplots(1, 4, figsize=(6.6, 5.6), sharey=True, sharex=True)
    for axis, model in zip(axes, QUANTUM, strict=True):
        block = tests[tests["model"] == model]
        axis.axvspan(-3, 3, color="#f1f1f1", linewidth=0)
        axis.axvline(0, color=MUTED, linewidth=0.8)
        for verdict, (label, color, marker) in VERDICTS.items():
            part = block[block["verdict"] == verdict]
            axis.scatter(
                100 * part["mean_diff"],
                part["dataset"].map(position),
                s=26,
                c=color,
                marker=marker,
                linewidths=1.2 if marker == "x" else 0.5,
                **({} if marker == "x" else {"edgecolors": "white"}),
                label=label,
                zorder=3,
            )
        axis.set_title(model, fontsize=9)
        axis.grid(axis="y", linewidth=0.4)
    axes[0].set_yticks(
        list(position.values()), [n.replace("_", " ") for n in position], fontsize=7.5
    )
    axes[0].invert_yaxis()
    figure.supxlabel(
        "Accuracy minus that of the RBF kernel (percentage points)", fontsize=9, y=0.03
    )
    figure.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncols=4,
        bbox_to_anchor=(0.55, 0.02),
        handletextpad=0.3,
        columnspacing=1.2,
    )
    figure.tight_layout(w_pad=0.6)
    save(figure, "fig_study")


def noise() -> None:
    changes = noise_changes()
    keys = [(0.0, 100), (0.0, 1000), (0.001, 1000), (0.005, 1000), (0.02, 1000)]
    names = ["no noise\n100 shots", "no noise\n1000 shots"]
    names += [f"$p={p:g}$\n1000 shots" for p, _ in keys[2:]]
    figure, axis = plt.subplots(figsize=(6.0, 2.7))
    axis.axhline(0, color=MUTED, linewidth=0.8)
    for shift, (model, block), color, marker in zip(
        (-0.16, 0, 0.16),
        changes.groupby("model", sort=False),
        COLORS,
        MARKERS,
        strict=False,
    ):
        block = block.set_index(["noise", "shots"]).loc[keys]
        axis.errorbar(
            np.arange(len(keys)) + shift,
            block["mean"],
            yerr=block["half"],
            fmt=marker,
            color=color,
            markersize=6,
            markeredgecolor="white",
            elinewidth=1.4,
            label=model,
        )
    axis.set_xticks(range(len(keys)), names)
    axis.set_ylabel("Change in accuracy (points)")
    axis.grid(axis="x", visible=False)
    axis.legend(loc="lower left", ncols=3, bbox_to_anchor=(0, 1.0), borderaxespad=0)
    save(figure, "fig_noise")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for draw in (timing, study, noise):
        draw()


if __name__ == "__main__":
    main()
