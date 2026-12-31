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

import ast
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _plotting():
    """Import matplotlib and seaborn only when a plot is drawn (optional extras)."""
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Plotting needs matplotlib and seaborn. "
            "Install them with: pip install 'qcml[viz]'"
        ) from exc
    return plt, sns


def _parse_literal(text):
    """Parse a dict written by ``GridSearch`` (``{'a': 1}``); ``{}`` if missing."""
    if not isinstance(text, str):
        return {}
    try:
        value = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        logger.warning("Could not parse %r; treating it as empty.", text)
        return {}
    return value if isinstance(value, dict) else {}


class GridSearchAnalysis:
    """Plots of the result files written by :class:`qcml.bench.GridSearch`.

    Args:
        path: A results CSV (one file per classifier and dataset; combine
            several with :func:`qcml.utils.storage.merge_csv_files` first).

    After loading, ``df`` has the extra columns ``kernel_func`` (name of the
    kernel used in a kernel transformation, from ``transf_params``) and
    ``kernel_params``.
    """

    def __init__(self, path):
        self.path = path
        self.df = None
        self._load_csv()

    def _load_csv(self):
        df = pd.read_csv(self.path)
        for column in ("params", "transf_params", "kernel_params"):
            if column in df:
                df[column] = df[column].apply(_parse_literal)
        # GridSearch stores the kernel inside the transformation parameters.
        if "kernel_func" not in df and "transf_params" in df:
            df["kernel_func"] = df["transf_params"].apply(
                lambda p: p.get("kernel_func", "none")
            )
        if "kernel_params" not in df and "transf_params" in df:
            df["kernel_params"] = df["transf_params"].apply(
                lambda p: p.get("kernel_params", {})
            )
        self.df = df
        logger.info("Loaded %d rows from %s", len(df), self.path)

    def plot_kernel_accuracy_range(
        self,
        experiment_name,
        classifier,
        groups,
        group_names=None,
        figsize=(5, 3),
        title=None,
        legend_title=None,
        palette="husl",
    ):
        plt, sns = _plotting()
        if self.df is None:
            raise ValueError("No data loaded.")

        df_filtered = self.df.loc[
            (self.df["experiment_name"] == experiment_name)
            & (self.df["classifier"] == classifier)
        ].copy()

        # Ensure that the 'kernel_func' column contains only string values
        df_filtered["kernel_func"] = df_filtered["kernel_func"].astype(str)

        # Now safely apply the .str methods
        df_filtered["kernel_func"] = (
            df_filtered["kernel_func"]
            .str.replace("_kernel", "", regex=False)
            .str.replace("_", " ")
        )

        plt.figure(figsize=figsize)

        palette_colors = sns.color_palette(palette, len(groups))

        xticks = []
        for i, group in enumerate(groups):
            group_df = df_filtered[df_filtered["kernel_func"].isin(group)]

            accuracy_range = (
                group_df.groupby("kernel_func")["accuracy"]
                .agg(["min", "max"])
                .reset_index()
            )
            accuracy_range["mean"] = (accuracy_range["min"] + accuracy_range["max"]) / 2
            accuracy_range["error"] = accuracy_range["max"] - accuracy_range["mean"]

            group_label = (
                group_names[i]
                if group_names and i < len(group_names)
                else f"Group {i + 1}"
            )
            # positions on the axis, after the groups and gaps before this one
            positions = np.arange(len(accuracy_range)) + len(xticks)

            sns.scatterplot(
                x=positions,
                y=accuracy_range["mean"],
                color=palette_colors[i],
                marker="o",
                s=100,
                label=group_label,
            )

            plt.errorbar(
                x=positions,
                y=accuracy_range["mean"],
                yerr=accuracy_range["error"],
                fmt="none",
                c=palette_colors[i],
                capsize=4,
                elinewidth=2,
                capthick=2,
            )

            xticks.extend(list(accuracy_range["kernel_func"]))
            xticks.append("")  # Ensure separation between groups

        # Remove the last empty string to ensure the last tick (separable) is visible
        xticks = xticks[:-1]

        plt.xticks(np.arange(len(xticks)), xticks, rotation=45, ha="right")

        if title:
            plt.title(title)

        plt.xlabel("Kernel function")
        plt.ylabel("Accuracy")

        plt.grid(True, which="both", linestyle="--", linewidth=0.5)

        if legend_title:
            plt.legend(title=legend_title, loc="lower right")
        else:
            plt.legend(loc="lower right")

        plt.tight_layout()
        plt.subplots_adjust(bottom=0.2)
        plt.show()

    def plot_dataset_evolution(
        self,
        datasets,
        classifiers,
        figsize=(7, 5),
        palette="RdBu",
        title=None,
        x_labels=None,
    ):
        plt, sns = _plotting()
        if self.df is None:
            raise ValueError("No data loaded.")

        df_filtered = self.df[
            self.df["experiment_name"].isin(datasets)
            & self.df["classifier"].isin(classifiers)
        ].copy()

        plt.figure(figsize=figsize)

        palette_colors = sns.color_palette(palette, len(classifiers))

        for i, classifier in enumerate(classifiers):
            classifier_df = df_filtered[df_filtered["classifier"] == classifier]

            evolution_df = (
                classifier_df.groupby("experiment_name")["accuracy"]
                .agg(["min", "max"])
                # the caller's order, not the sorted names
                .reindex(list(datasets))
                .rename_axis("experiment_name")
                .dropna()
                .reset_index()
            )
            positions = [
                list(datasets).index(n) for n in evolution_df["experiment_name"]
            ]
            evolution_df["mean"] = (evolution_df["min"] + evolution_df["max"]) / 2

            sns.lineplot(
                data=evolution_df,
                x=positions,
                y="mean",
                color=palette_colors[i],
                label=classifier,
                linewidth=2,
            )
            plt.fill_between(
                positions,
                evolution_df["min"],
                evolution_df["max"],
                color=palette_colors[i],
                alpha=0.3,
            )

        plt.xlabel("Dataset")
        plt.ylabel("Accuracy")

        labels = x_labels or list(datasets)
        plt.xticks(np.arange(len(labels)), labels, rotation=45, ha="right")

        if title:
            plt.title(title)

        plt.grid(True, which="both", linestyle="--", linewidth=0.5)
        plt.legend(title="Classifier", loc="lower right")
        plt.tight_layout()
        plt.show()
