# Copyright 2026 Albert Nieto

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The cost columns of the results are better when they are smaller."""

from __future__ import annotations

import pandas as pd
import pytest

from qcml.bench import rank_models, summarize, to_markdown
from qcml.bench.benchmark import COST_COLUMNS


@pytest.mark.parametrize("column", ["fit_seconds", *COST_COLUMNS])
def test_the_cheapest_model_ranks_first_and_is_bold(column):
    rows = [
        {"model": m, "dataset": d, "seed": 0, "test_score": 0.9, "error": ""}
        | {"fit_seconds": 1.0, column: value}
        for d in "abcde"
        for m, value in [("slow", 100), ("fast", 1), ("medium", 10)]
    ]
    results = pd.DataFrame(rows)
    ranks = rank_models(results, metric=column).ranks
    assert list(ranks.index) == ["fast", "medium", "slow"]
    table = to_markdown(summarize(results, metric=column), digits=0)
    assert table.count("**1 ± 0**") == 5
    assert "**100" not in table
