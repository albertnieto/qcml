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

"""Real datasets: small ones shipped with scikit-learn, larger ones from OpenML.

Features are returned as they are (no scaling and no reduction), so that nothing
is learned from the test part. Scale or reduce them inside the model, for example
with ``run_benchmark(feature_scaling=...)``.
"""

from __future__ import annotations

import logging

import numpy as np
from sklearn import datasets
from sklearn.utils import check_random_state

logger = logging.getLogger(__name__)

__all__ = [
    "load_iris",
    "load_wine",
    "load_breast_cancer",
    "load_digits",
    "load_openml",
    "load_fashion_mnist",
]


def _sample(X, y, n_samples, random_state, stratify: bool):
    """``n_samples`` rows in random order; with classes, in their proportions."""
    rng = check_random_state(random_state)
    order = rng.permutation(len(y))
    if n_samples is None or n_samples >= len(y):
        if n_samples is not None and n_samples > len(y):
            logger.warning("Only %d samples exist; using all of them.", len(y))
        return X[order], y[order]
    if stratify:
        # take evenly from each class: sort by the position within the class
        position = np.empty(len(y))
        for label in np.unique(y):
            members = np.flatnonzero(y[order] == label)
            position[members] = (np.arange(len(members)) + 0.5) / len(members)
        order = order[np.argsort(position, kind="stable")]
    chosen = rng.permutation(order[:n_samples])
    return X[chosen], y[chosen]


def _classification(X, codes, n_samples, random_state):
    """Labels ``-1, 1`` for two classes, else ``0, 1, ...``."""
    X, codes = _sample(X, codes, n_samples, random_state, stratify=True)
    if codes.max() == 1 and codes.min() == 0:
        codes = np.where(codes == 0, -1, 1)
    return X, codes


def _bundled(loader, n_samples, random_state):
    X, y = loader(return_X_y=True)
    return _classification(X, y, n_samples, random_state)


def load_iris(n_samples=None, random_state=None):
    """Iris flowers: 150 samples, 4 features, 3 species.

    Args:
        n_samples (int or None): Take this many, keeping the class proportions.
            ``None`` (or more than exist): all of them.
        random_state (int, RandomState or None): Seed for the choice and order.

    Returns:
        tuple[ndarray, ndarray]: ``X`` and labels ``0, 1, 2``.

    Example:
        >>> X, y = load_iris(30, random_state=0)
        >>> X.shape, [int((y == k).sum()) for k in range(3)]
        ((30, 4), [10, 10, 10])
    """
    return _bundled(datasets.load_iris, n_samples, random_state)


def load_wine(n_samples=None, random_state=None):
    """Wines from three growers: 178 samples, 13 measurements, 3 classes.

    The measurements have very different sizes, so scale them.

    Args:
        n_samples (int or None): Take this many, keeping the class proportions.
        random_state (int, RandomState or None): Seed for the choice and order.

    Returns:
        tuple[ndarray, ndarray]: ``X`` and labels ``0, 1, 2``.
    """
    return _bundled(datasets.load_wine, n_samples, random_state)


def load_breast_cancer(n_samples=None, random_state=None):
    """Breast tumours: 569 samples, 30 measurements, malignant or benign.

    ``-1`` is malignant and ``1`` is benign (scikit-learn's 0 and 1).

    Args:
        n_samples (int or None): Take this many, keeping the class proportions.
        random_state (int, RandomState or None): Seed for the choice and order.

    Returns:
        tuple[ndarray, ndarray]: ``X`` and labels ``-1, 1``.
    """
    return _bundled(datasets.load_breast_cancer, n_samples, random_state)


def load_digits(n_samples=None, random_state=None):
    """Handwritten digits as 8 x 8 images: 1797 samples, 64 features, 10 classes.

    Args:
        n_samples (int or None): Take this many, keeping the class proportions.
        random_state (int, RandomState or None): Seed for the choice and order.

    Returns:
        tuple[ndarray, ndarray]: ``X`` and labels ``0, ..., 9``.
    """
    return _bundled(datasets.load_digits, n_samples, random_state)


def load_openml(
    name, n_samples=None, random_state=None, *, version="active", data_home=None
):
    """A classification dataset from `OpenML <https://www.openml.org>`_.

    It is downloaded on first use and then read from a cache on disk.

    Args:
        name (str or int): Dataset name, or its OpenML id.
        n_samples (int or None): Take this many, keeping the class proportions.
        random_state (int, RandomState or None): Seed for the choice and order.
        version (int or str): Version of a named dataset. Give a number in work
            that others should be able to repeat: ``"active"`` can change.
        data_home (str or None): Cache folder (default: scikit-learn's).

    Returns:
        tuple[ndarray, ndarray]: Numeric ``X`` and labels (``-1, 1`` or
        ``0, 1, ...``, in the sorted order of the original class names).

    Raises:
        ValueError: If a feature is not a number or is missing: clean such data
            yourself and pass arrays to the benchmark.
    """
    query = {"data_id": name} if isinstance(name, int) else {"name": name}
    if not isinstance(name, int):
        query["version"] = version
    bunch = datasets.fetch_openml(**query, data_home=data_home, as_frame=False)
    data = bunch.data
    if hasattr(data, "toarray"):  # some datasets are stored sparse
        data = data.toarray()
    try:
        X = np.asarray(data, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"OpenML {name!r} has features that are not numbers.") from exc
    target = np.asarray(bunch.target)
    missing = target.ndim != 1 or any(t is None or t != t for t in target.tolist())
    if missing or not np.isfinite(X).all():
        raise ValueError(f"OpenML {name!r} has missing values or several targets.")
    _, codes = np.unique(target.astype(str), return_inverse=True)
    return _classification(X, codes, n_samples, random_state)


def load_fashion_mnist(n_samples=None, random_state=None, *, data_home=None):
    """Fashion-MNIST: 70 000 pictures of clothes, 28 x 28 = 784 features, 10 classes.

    Downloaded from OpenML (a download of about 40 MB) on first use. Pixels are 0 to 255.

    Args:
        n_samples (int or None): Take this many, keeping the class proportions.
        random_state (int, RandomState or None): Seed for the choice and order.
        data_home (str or None): Cache folder.

    Returns:
        tuple[ndarray, ndarray]: ``X`` and labels ``0, ..., 9``.
    """
    return load_openml(
        "Fashion-MNIST", n_samples, random_state, version=1, data_home=data_home
    )
