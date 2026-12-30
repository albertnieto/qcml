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

"""The "hidden manifold" dataset of Bowles et al. (arXiv:2403.07059v2, appendix E).

Adapted from Goldt et al., "Modelling the influence of data structure on
learning in neural networks", Phys. Rev. X 10, 041044 (2020).

Source: adapted from XanaduAI/qml-benchmarks, commit 95e5a07e8e9e75ba7e24e67fb32b030112a1309a,
``src/qml_benchmarks/data/hidden_manifold.py``.
Differs: a ``random_state``, and an odd ``n_samples`` is refused; the formulas are the same.
"""

from __future__ import annotations

import numpy as np
from sklearn.utils import check_random_state

from qcml._validation import check_generator


def neural_net(x, W, v):
    """Output of a one-hidden-layer network, ``v . tanh(W x) / sqrt(d)``.

    Args:
        x (ndarray): Input of shape ``(manifold_dimension,)``.
        W (ndarray): Hidden weights of shape ``(manifold_dimension, manifold_dimension)``.
        v (ndarray): Output weights of shape ``(manifold_dimension,)``.
    """
    return np.dot(v, np.tanh(W @ x) / np.sqrt(W.shape[0]))


def nonlinearity(X, biases):
    """Element-wise ``tanh(X - biases)``.

    Args:
        X (ndarray): Inputs of shape ``(n_samples, n_features)``.
        biases (ndarray): Biases of shape ``(n_features,)``.
    """
    return np.tanh(X - biases)


@check_generator
def generate_hidden_manifold_model(
    n_samples, n_features, manifold_dimension, random_state=None
):
    """Generate the "hidden manifold" dataset.

    Points ``c`` are drawn from a standard normal distribution in
    ``manifold_dimension`` dimensions and embedded in ``n_features``
    dimensions by ``x = tanh(c F / sqrt(manifold_dimension) - b)`` with a random
    matrix ``F`` and random biases ``b``. The label is the sign of a random
    neural network applied to ``c`` (not to ``x``), shifted by its median so that
    the classes are balanced. The difficulty grows with ``manifold_dimension``.

    Args:
        n_samples (int): Number of samples. Must be even (half in each class).
        n_features (int): Dimension of the data.
        manifold_dimension (int): Dimension of the hidden manifold.
        random_state (int, RandomState or None): Seed. ``None`` uses NumPy's global
            random state.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(n_samples, n_features)`` with
        values in ``(-1, 1)`` and labels ``y`` in ``{-1, 1}``.

    Raises:
        ValueError: If ``n_samples`` is odd.

    Example:
        >>> X, y = generate_hidden_manifold_model(10, 4, 2, random_state=0)
        >>> X.shape, int((y == 1).sum())
        ((10, 4), 5)
    """
    if n_samples % 2:
        raise ValueError(
            f"n_samples must be even to balance the classes, got {n_samples}."
        )
    rng = check_random_state(random_state)

    # feature matrix F controls the embedding of the manifold
    F = rng.normal(size=(manifold_dimension, n_features))
    # coordinates on the hidden manifold
    C = rng.normal(size=(n_samples, manifold_dimension), loc=0, scale=1)
    # embed data, adding an element-wise nonlinearity
    biases = 2 * rng.uniform(size=(n_features,)) - 1
    X = nonlinearity(C @ F / np.sqrt(manifold_dimension), biases)

    # labels from a random neural network on the manifold coordinates
    W = rng.normal(size=(manifold_dimension, manifold_dimension))
    v = rng.normal(size=(manifold_dimension,))
    y = np.array([neural_net(c, W, v) for c in C])

    # shift by the median to get balanced classes
    y = y - np.median(y)
    y = np.where(y < 0, -1, 1)
    return X, y
