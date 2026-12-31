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

"""Is one model better across many datasets?

This follows Demsar, "Statistical comparisons of classifiers over multiple data
sets", JMLR 7 (2006):

1. On each dataset, rank the models (1 is the best; ties share the average rank).
2. The Friedman test asks whether the average ranks differ more than chance.
3. If they do, the Nemenyi test says which pairs differ: two models whose average
   ranks are further apart than the *critical difference*.

For many p-values at once, :func:`holm` corrects for the chance that one of them
is small by luck.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from qcml.metrics import HIGHER_IS_BETTER

logger = logging.getLogger(__name__)

__all__ = ["Ranking", "rank_models", "holm"]


# Columns of a results table that measure what a run cost.
_COSTS = (
    "fit_seconds",
    "predict_seconds",
    "peak_memory_mb",
    "circuit_runs",
    "n_qubits",
    "n_gates",
    "shots",
)


def _higher_is_better(column: str) -> bool:
    """Which way is better for a column of a results table."""
    if column in _COSTS:
        return False
    return HIGHER_IS_BETTER.get(column.removeprefix("test_"), True)


def holm(p_values) -> np.ndarray:
    """Holm's step-down correction of a list of p-values.

    With ``m`` p-values sorted from small to large, the ``i``-th (from 0) is
    multiplied by ``m - i``, never goes below the one before it and is at most 1.
    ``NaN`` values stay ``NaN`` and are not counted.

    Example:
        >>> holm([0.01, 0.04, 0.03]).round(2).tolist()
        [0.03, 0.06, 0.06]
    """
    p = np.asarray(p_values, dtype=float)
    out = np.full(p.shape, np.nan)
    valid = np.flatnonzero(~np.isnan(p))
    order = valid[np.argsort(p[valid], kind="stable")]
    scaled = p[order] * np.arange(len(order), 0, -1)
    out[order] = np.minimum(np.maximum.accumulate(scaled), 1.0)
    return out


@dataclass
class Ranking:
    """The result of :func:`rank_models`.

    Attributes:
        ranks: Average rank of each model over the datasets, best first.
        friedman_p: p-value of the Friedman test. Above ``alpha``, there is no
            evidence that any model differs, and the pairs should not be read.
        critical_difference: Nemenyi: two average ranks further apart than this
            differ at level ``alpha``.
        nemenyi_p: p-value of every pair of models.
        n_datasets: Number of datasets used.
        alpha: Significance level.
    """

    ranks: pd.Series
    friedman_p: float
    critical_difference: float
    nemenyi_p: pd.DataFrame
    n_datasets: int
    alpha: float


def rank_models(
    results: pd.DataFrame, metric: str = "test_score", alpha: float = 0.05
) -> Ranking:
    """Friedman and Nemenyi tests on the results of ``run_benchmark``.

    Each dataset counts once: a model's score on it is the average over the seeds
    that every model finished. A dataset where some model has no such seed is left
    out. The tests are approximations that are rough with few datasets; aim for
    at least 10.

    Args:
        results: The table returned by :func:`~qcml.bench.run_benchmark`.
        metric: Column to compare. For metrics where lower is better (such as
            ``test_log_loss``) and for the costs (``fit_seconds`` and the columns
            that ``cost=True`` adds) the smallest value gets rank 1.
        alpha: Significance level for the critical difference.

    Returns:
        A :class:`Ranking`.

    Raises:
        ValueError: With fewer than 3 models (use
            :func:`~qcml.bench.compare` for two) or fewer than 2 datasets.
    """
    from scipy.stats import friedmanchisquare, studentized_range

    if "condition" in results and results["condition"].nunique() > 1:
        raise ValueError(
            "These results have several backends. Select one first, for "
            'example results[results["condition"] == "ideal"].'
        )
    if "n_train" in results and results["n_train"].nunique() > 1:
        raise ValueError("These results have several training sizes; select one.")
    models = list(dict.fromkeys(results["model"]))
    if len(models) < 3:
        raise ValueError(f"rank_models needs at least 3 models, got {len(models)}.")
    ok = results[results["error"] == ""]
    wide = ok.pivot_table(
        index=["dataset", "seed"], columns="model", values=metric, dropna=False
    ).reindex(columns=models)
    scores = wide.dropna().groupby(level="dataset", sort=False).mean()
    n, k = len(scores), len(models)
    left_out = results["dataset"].nunique() - n
    if left_out:
        logger.warning("%d datasets left out: not every model finished.", left_out)
    if n < 2:
        raise ValueError(f"rank_models needs at least 2 complete datasets, got {n}.")
    if n < 10:
        logger.warning("Only %d datasets: the tests are rough.", n)
    higher = _higher_is_better(metric)
    ranks = scores.rank(axis=1, ascending=not higher)
    mean_ranks = ranks.mean()
    if (ranks.to_numpy() == (k + 1) / 2).all():  # every model tied everywhere
        friedman_p = 1.0
    else:
        friedman_p = float(friedmanchisquare(*scores.to_numpy().T).pvalue)
    error = np.sqrt(k * (k + 1) / (6.0 * n))
    q = studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    gaps = np.abs(np.subtract.outer(mean_ranks.to_numpy(), mean_ranks.to_numpy()))
    p = studentized_range.sf(gaps / error * np.sqrt(2), k, np.inf)
    return Ranking(
        ranks=mean_ranks.sort_values(),
        friedman_p=friedman_p,
        critical_difference=float(q * error),
        nemenyi_p=pd.DataFrame(np.minimum(p, 1.0), index=models, columns=models),
        n_datasets=n,
        alpha=alpha,
    )
