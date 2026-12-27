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

"""Classic two-dimensional (and a few higher-dimensional) toy datasets.

All generators return ``(X, y)`` and take ``random_state``. With two classes the
labels are ``-1`` and ``1``; with more they are ``0, 1, 2, ...``. The rows are in
random order.
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import (
    make_blobs,
    make_circles,
    make_gaussian_quantiles,
    make_moons,
)
from sklearn.utils import check_random_state

__all__ = [
    "generate_moons",
    "generate_circles",
    "generate_xor",
    "generate_spirals",
    "generate_checkerboard",
    "generate_blobs",
    "generate_gaussian_quantiles",
]


from qcml.data._checks import check_n_samples


def _labels(y: np.ndarray) -> np.ndarray:
    """``0, 1`` become ``-1, 1``; more classes stay ``0, 1, 2, ...``."""
    return np.where(y == 0, -1, 1) if y.max() <= 1 else y


@check_n_samples
def generate_moons(n_samples, noise=0.1, random_state=None):
    """Two interleaving half circles (scikit-learn's ``make_moons``).

    Args:
        n_samples (int): Number of samples.
        noise (float): Standard deviation of the noise added to the points.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(n_samples, 2)`` and ``y``.

    Example:
        >>> X, y = generate_moons(10, random_state=0)
        >>> X.shape, sorted(set(y.tolist()))
        ((10, 2), [-1, 1])
    """
    X, y = make_moons(n_samples, noise=noise, random_state=random_state)
    return X, _labels(y)


@check_n_samples
def generate_circles(n_samples, noise=0.05, factor=0.5, random_state=None):
    """A small circle inside a large one (scikit-learn's ``make_circles``).

    Args:
        n_samples (int): Number of samples.
        noise (float): Standard deviation of the noise added to the points.
        factor (float): Radius of the inner circle; the outer one has radius 1.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(n_samples, 2)`` and ``y``.
    """
    X, y = make_circles(
        n_samples, noise=noise, factor=factor, random_state=random_state
    )
    return X, _labels(y)


@check_n_samples
def generate_xor(n_samples, n_features=2, noise=0.0, random_state=None):
    """Parity of the signs: ``y`` is the sign of ``x_1 * x_2 * ... * x_n``.

    Points are uniform in ``[-1, 1]^n_features``, labelled, and only then moved
    by Gaussian noise. With two features this is the XOR problem.

    Args:
        n_samples (int): Number of samples.
        n_features (int): Dimension of the data.
        noise (float): Standard deviation of the noise added after labelling.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(n_samples, n_features)`` and
        ``y`` in ``{-1, 1}``.
    """
    rng = check_random_state(random_state)
    X = rng.uniform(-1, 1, size=(n_samples, n_features))
    y = np.where(np.prod(X, axis=1) > 0, 1, -1)
    return X + noise * rng.normal(size=X.shape), y


@check_n_samples
def generate_spirals(n_samples, turns=1.5, noise=0.02, random_state=None):
    """Two interleaved spirals; the second is the first turned by 180 degrees.

    Args:
        n_samples (int): Number of samples (split evenly between the spirals).
        turns (float): Number of turns of each spiral. More turns are harder.
        noise (float): Standard deviation of the noise added to the points.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(n_samples, 2)``, roughly in
        the unit disc, and ``y`` in ``{-1, 1}``.
    """
    rng = check_random_state(random_state)
    y = rng.permutation(np.where(np.arange(n_samples) % 2 == 0, -1, 1))
    # the square root spreads the points evenly along the spiral's length
    radius = np.sqrt(rng.uniform(0.05, 1.0, size=n_samples))
    angle = 2 * np.pi * turns * radius + np.where(y == 1, np.pi, 0.0)
    X = radius[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
    return X + noise * rng.normal(size=X.shape), y


@check_n_samples
def generate_checkerboard(n_samples, n_squares=3, random_state=None):
    """Points in ``[-1, 1]^2`` coloured like a board with ``n_squares`` per side.

    Args:
        n_samples (int): Number of samples.
        n_squares (int): Squares along each side. More squares are harder.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(n_samples, 2)`` and ``y`` in
        ``{-1, 1}``.
    """
    rng = check_random_state(random_state)
    cell = rng.uniform(0, n_squares, size=(n_samples, 2))
    y = np.where(np.floor(cell).sum(axis=1) % 2 == 0, -1, 1)
    return 2 * cell / n_squares - 1, y


@check_n_samples
def generate_blobs(
    n_samples, n_features=2, n_classes=3, cluster_std=1.0, random_state=None
):
    """One Gaussian cloud per class (scikit-learn's ``make_blobs``).

    The centres are drawn at random, so each seed is a different problem.

    Args:
        n_samples (int): Number of samples.
        n_features (int): Dimension of the data.
        n_classes (int): Number of clouds and of classes.
        cluster_std (float): Standard deviation of each cloud.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(n_samples, n_features)`` and ``y``.
    """
    X, y = make_blobs(
        n_samples,
        n_features=n_features,
        centers=n_classes,
        cluster_std=cluster_std,
        random_state=random_state,
    )
    return X, _labels(y)


@check_n_samples
def generate_gaussian_quantiles(
    n_samples, n_features=2, n_classes=2, random_state=None
):
    """One Gaussian cloud cut into shells: the class is the distance from 0.

    See scikit-learn's ``make_gaussian_quantiles``.

    Args:
        n_samples (int): Number of samples.
        n_features (int): Dimension of the data.
        n_classes (int): Number of shells and of classes.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(n_samples, n_features)`` and ``y``.
    """
    X, y = make_gaussian_quantiles(
        n_samples=n_samples,
        n_features=n_features,
        n_classes=n_classes,
        random_state=random_state,
    )
    return X, _labels(y)
