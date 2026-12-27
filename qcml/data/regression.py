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

"""Datasets for regression: the target is a number.

The synthetic ones are Friedman's benchmarks and simple functions; the real one
ships with scikit-learn.
"""

from __future__ import annotations

import numpy as np
from sklearn import datasets
from sklearn.utils import check_random_state

from qcml.data.real import _sample

__all__ = [
    "generate_sine",
    "generate_linear_regression",
    "generate_friedman1",
    "generate_friedman2",
    "generate_friedman3",
    "load_diabetes",
]


from qcml.data._checks import check_n_samples


@check_n_samples
def generate_sine(n_samples, frequency=2.0, noise=0.05, random_state=None):
    """``y = sin(frequency * x) + noise`` with ``x`` uniform in ``[-2, 2]``.

    Args:
        n_samples (int): Number of samples.
        frequency (float): Higher is harder.
        noise (float): Standard deviation of the noise on ``y``.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(n_samples, 1)`` and ``y``.

    Example:
        >>> X, y = generate_sine(5, random_state=0)
        >>> X.shape, y.shape
        ((5, 1), (5,))
    """
    rng = check_random_state(random_state)
    X = rng.uniform(-2, 2, size=(n_samples, 1))
    return X, np.sin(frequency * X[:, 0]) + noise * rng.normal(size=n_samples)


@check_n_samples
def generate_linear_regression(n_samples, n_features=4, noise=1.0, random_state=None):
    """A random linear function plus noise (scikit-learn's ``make_regression``).

    All features matter. A linear model is the right one here, so it shows what
    a more complex model loses.

    Args:
        n_samples (int): Number of samples.
        n_features (int): Dimension of the data.
        noise (float): Standard deviation of the noise on ``y``.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` and ``y``.
    """
    return datasets.make_regression(
        n_samples,
        n_features=n_features,
        n_informative=n_features,
        noise=noise,
        random_state=random_state,
    )


@check_n_samples
def generate_friedman1(n_samples, n_features=5, noise=1.0, random_state=None):
    """Friedman's first problem; features after the fifth do nothing.

    ``y = 10 sin(pi x1 x2) + 20 (x3 - 0.5)^2 + 10 x4 + 5 x5 + noise``, with
    features uniform in ``[0, 1]``.

    Args:
        n_samples (int): Number of samples.
        n_features (int): At least 5.
        noise (float): Standard deviation of the noise on ``y``.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` and ``y``.
    """
    return datasets.make_friedman1(
        n_samples, n_features=n_features, noise=noise, random_state=random_state
    )


@check_n_samples
def generate_friedman2(n_samples, noise=0.0, random_state=None):
    """Friedman's second problem: 4 features with very different sizes.

    ``y = sqrt(x1^2 + (x2 x3 - 1 / (x2 x4))^2) + noise``. Scale the features.

    Args:
        n_samples (int): Number of samples.
        noise (float): Standard deviation of the noise on ``y``.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` and ``y``.
    """
    return datasets.make_friedman2(n_samples, noise=noise, random_state=random_state)


@check_n_samples
def generate_friedman3(n_samples, noise=0.0, random_state=None):
    """Friedman's third problem: ``y = arctan((x2 x3 - 1 / (x2 x4)) / x1) + noise``.

    Args:
        n_samples (int): Number of samples.
        noise (float): Standard deviation of the noise on ``y``.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` (4 features) and ``y``.
    """
    return datasets.make_friedman3(n_samples, noise=noise, random_state=random_state)


def load_diabetes(n_samples=None, random_state=None):
    """Diabetes progression: 442 patients, 10 measurements (already scaled).

    Args:
        n_samples (int or None): Take this many. ``None``: all.
        random_state (int, RandomState or None): Seed for the choice and order.

    Returns:
        tuple[ndarray, ndarray]: ``X`` and the progression one year later.
    """
    X, y = datasets.load_diabetes(return_X_y=True)
    return _sample(X, y, n_samples, random_state, stratify=False)
