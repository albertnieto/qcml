# Copyright 2024 Xanadu Quantum Technologies Inc.
# Modified by Albert Nieto, 2024.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The "linearly separable" dataset of Bowles et al. (arXiv:2403.07059v2, appendix E).

Source: adapted from XanaduAI/qml-benchmarks, commit 95e5a07e8e9e75ba7e24e67fb32b030112a1309a,
``src/qml_benchmarks/data/linearly_separable.py``.
Differs: a ``random_state``, and too few points outside the margin raise an error; the
formulas are the same.
"""

from __future__ import annotations

import numpy as np
from sklearn.utils import check_random_state

from qcml._validation import check_generator


@check_generator
def generate_linearly_separable(n_samples, n_features, margin, random_state=None):
    """Generate the "linearly separable" dataset.

    Points are drawn uniformly from the cube ``[-1, 1]^n_features``. Points
    closer than ``margin`` (in ``|w . x|``, with ``w = (1, ..., 1)``) to the
    hyperplane ``w . x = 0`` are dropped. The label is ``-1`` above the
    hyperplane and ``1`` below.

    Args:
        n_samples (int): Number of samples.
        n_features (int): Dimension of the data.
        margin (float): Gap kept free around the hyperplane.
        random_state (int, RandomState or None): Seed. ``None`` uses NumPy's global
            random state.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(n_samples, n_features)`` and
        labels ``y`` in ``{-1, 1}``. The classes are not exactly balanced.

    Raises:
        ValueError: If fewer than ``n_samples`` of the ``2 * n_samples``
            candidates are outside the margin (use a smaller margin).

    Example:
        >>> X, y = generate_linearly_separable(20, 3, margin=0.1, random_state=0)
        >>> X.shape, y.shape
        ((20, 3), (20,))
    """
    rng = check_random_state(random_state)
    w_true = np.ones(n_features)

    # sample more data than needed from the cube, keep points outside the margin
    X = 2 * rng.rand(2 * n_samples, n_features) - 1
    X = X[np.abs(X @ w_true) > margin][:n_samples]
    if len(X) < n_samples:
        raise ValueError(
            f"Only {len(X)} of {2 * n_samples} candidate points are outside the "
            f"margin {margin}; use a smaller margin."
        )
    y = np.where(X @ w_true > 0, -1, 1)
    return X, y
