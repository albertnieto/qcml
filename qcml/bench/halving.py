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
"""Successive halving whose small rounds can still be trained and scored.

scikit-learn picks the samples of a small round at random. A round could then
hold one class only, or fewer samples than a model needs (nearest neighbours).
Here every round keeps every class, and has at least :data:`MIN_TRAIN`
training and :data:`MIN_TEST` test samples per fold, where the fold has them.
"""

from __future__ import annotations

import numpy as np
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import HalvingGridSearchCV

from qcml.bench.benchmark import _nested_order

MIN_TRAIN = 20
MIN_TEST = 10


class _Subsample:
    """A fraction of every fold of ``base_cv``."""

    def __init__(self, base_cv, fraction, seed, classification, ordered, min_train):
        self.base_cv = base_cv
        self.fraction = fraction
        self.seed = seed
        self.classification = classification
        self.ordered = ordered
        self.min_train = min_train

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.base_cv.get_n_splits(X, y, groups)

    def split(self, X, y=None, groups=None):
        for train, test in self.base_cv.split(X, y, groups):
            yield self._part(train, y, self.min_train), self._part(test, y, MIN_TEST)

    def _part(self, index, y, smallest):
        n = max(int(self.fraction * len(index)), min(len(index), smallest))
        labels = np.asarray(y)[index]
        if self.ordered:  # the latest samples, going back until no class is lost
            if self.classification:
                last = [np.flatnonzero(labels == c)[-1] for c in np.unique(labels)]
                n = max(n, len(index) - min(last))
            return index[-n:]
        order = _nested_order(index, y, self.seed, self.classification)
        if self.classification:  # one of every class first
            _, first = np.unique(np.asarray(y)[order], return_index=True)
            order = np.concatenate([order[first], np.delete(order, first)])
        return order[:n]


class HalvingSearch(HalvingGridSearchCV):
    """``HalvingGridSearchCV`` with the rounds of :class:`_Subsample`."""

    def __init__(
        self,
        estimator,
        param_grid,
        *,
        classification,
        ordered=False,
        min_train=MIN_TRAIN,
        cv=5,
        scoring=None,
        n_jobs=None,
        error_score="raise",
        random_state=None,
    ):
        super().__init__(
            estimator,
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            error_score=error_score,
            random_state=random_state,
            return_train_score=False,  # never used, and it costs time
        )
        self.classification = classification
        self.ordered = ordered
        self.min_train = min_train

    def _run_search(self, evaluate_candidates, *, callback_ctx=None):
        # scikit-learn 1.10 passes callback_ctx to methods that name it
        extra = {} if callback_ctx is None else {"callback_ctx": callback_ctx}

        def evaluate(candidates, cv, **kwargs):
            cv = _Subsample(
                cv.base_cv,
                cv.fraction,
                self.random_state,
                self.classification,
                self.ordered,
                self.min_train,
            )
            return evaluate_candidates(candidates, cv, **kwargs)

        super()._run_search(evaluate, **extra)
