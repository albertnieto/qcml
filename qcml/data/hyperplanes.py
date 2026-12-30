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

"""The "hyperplanes and parity" dataset of Bowles et al. (arXiv:2403.07059v2, appendix E).

Source: adapted from XanaduAI/qml-benchmarks, commit 95e5a07e8e9e75ba7e24e67fb32b030112a1309a,
``src/qml_benchmarks/data/hyperplanes.py``.
Differs: a ``random_state``, and too few points in a class raise an error; the formulas
are the same.
"""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.utils import check_random_state

from qcml._validation import check_generator


def perceptron(x, w, b):
    """Return 1 if ``w . x + b > 0``, else 0."""
    if np.dot(w, x) + b > 0:
        return 1
    return 0


def predict(x, weights, biases):
    """Label of ``x``: ``1`` if it lies on the positive side of an even number of
    hyperplanes, ``-1`` otherwise.

    Args:
        x (ndarray): Input of shape ``(dim_hyperplanes,)``.
        weights (ndarray): Normal vectors of the hyperplanes, ``(n_hyperplanes, dim_hyperplanes)``.
        biases (ndarray): Offsets of the hyperplanes, ``(n_hyperplanes,)``.
    """
    preds = [perceptron(x, w, b) for w, b in zip(weights, biases)]
    n_ones = np.sum(preds)
    if n_ones % 2 == 0:
        return 1
    else:
        return -1


@check_generator
def generate_hyperplanes_parity(
    n_samples, n_features, n_hyperplanes, dim_hyperplanes, random_state=None
):
    """Generate the "hyperplanes and parity" dataset.

    ``n_hyperplanes`` random hyperplanes are drawn in a space of dimension
    ``dim_hyperplanes``. A Gaussian point gets label ``1`` if it is on the
    positive side of an even number of them (a parity function). Equal numbers
    of points of each class are kept, then the points are mapped linearly to
    ``n_features`` dimensions and standardised. The difficulty grows with
    ``n_hyperplanes``.

    Args:
        n_samples (int): Number of samples; half of them in each class.
        n_features (int): Dimension of the data.
        n_hyperplanes (int): Number of hyperplanes in the parity function.
        dim_hyperplanes (int): Dimension of the space of the hyperplanes.
        random_state (int, RandomState or None): Seed. ``None`` uses NumPy's global
            random state.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(2 * (n_samples // 2), n_features)``
        and labels ``y`` in ``{-1, 1}``. The rows are sorted by class
        (class ``-1`` first); shuffle or split them before use.

    Raises:
        ValueError: If one class has too few points among the ``4 * n_samples``
            candidates (try another seed or fewer hyperplanes).
    """
    rng = check_random_state(random_state)

    # define hyperplanes
    weights = rng.uniform(size=(n_hyperplanes, dim_hyperplanes))
    biases = rng.uniform(size=(n_hyperplanes,))

    # create more data than needed, then keep a balanced subset
    X = rng.normal(size=(4 * n_samples, dim_hyperplanes))
    y = np.array([predict(x, weights, biases) for x in X])
    A = X[y == 1]
    B = X[y == -1]
    if min(len(A), len(B)) < n_samples // 2:
        raise ValueError(
            f"Only {min(len(A), len(B))} candidate points in one class, "
            f"{n_samples // 2} needed; try another random_state."
        )
    # The first half of the rows (from A, parity +1) is labelled -1, as in the
    # upstream benchmark. This only swaps the names of the two classes.
    X = np.r_[A[: n_samples // 2], B[: n_samples // 2]]
    y = np.array([-1] * (n_samples // 2) + [1] * (n_samples // 2))

    # embed into feature space by a linear transform
    emb_W = rng.uniform(size=(dim_hyperplanes, n_features))
    X = X @ emb_W
    X = StandardScaler().fit_transform(X)
    return X, y
