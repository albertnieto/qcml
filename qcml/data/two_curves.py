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

"""The "two curves" dataset of Bowles et al. (arXiv:2403.07059v2, appendix E).

Source: adapted from XanaduAI/qml-benchmarks, commit 95e5a07e8e9e75ba7e24e67fb32b030112a1309a,
``src/qml_benchmarks/data/two_curves.py``.
Differs: a ``random_state``; the formulas are the same.
"""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.utils import check_random_state

from qcml._validation import check_generator


def fourier_series(t, coeffs, degree=5, noise=0.00, random_state=None):
    """Evaluate a truncated Fourier series at ``t`` and add Gaussian noise.

    ``f(t) = c_00 + c_01 + sum_{k=1}^{degree} c_k0 cos(pi k t) + c_k1 sin(pi k t)``

    Args:
        t (float): Point on the curve, in ``[0, 1]``.
        coeffs (ndarray): Coefficients of shape ``(degree + 1, 2)``.
        degree (int): Highest frequency of the series.
        noise (float): Standard deviation of the Gaussian noise added to the output.
        random_state (int, RandomState or None): Source of the noise. ``None`` uses
            NumPy's global random state.

    Returns:
        float: The noisy value of the series.
    """
    rng = check_random_state(random_state)
    scaling = 0.5 * 2 * np.pi
    res = coeffs[0, 0] + coeffs[0, 1]
    for frequency in range(1, degree + 1):
        res += coeffs[frequency, 0] * np.cos(frequency * scaling * t) + coeffs[
            frequency, 1
        ] * np.sin(frequency * scaling * t)
    return res + rng.normal(loc=0, scale=noise)


@check_generator
def generate_two_curves(
    n_samples, n_features, degree, offset, noise, random_state=None
):
    """Generate the "two curves" dataset.

    Each class lies on a one-dimensional curve embedded in ``n_features``
    dimensions. Every coordinate of the curve is a random Fourier series of
    degree ``degree`` (higher degree: more wiggly curves). The second curve is
    the first one shifted by ``offset`` in every direction. Gaussian noise is
    added, and the features are standardised.

    Args:
        n_samples (int): Number of samples; half of them in each class.
        n_features (int): Dimension of the data.
        degree (int): Highest frequency of the Fourier series.
        offset (float): Distance between the two curves in each coordinate.
        noise (float): Standard deviation of the Gaussian noise.
        random_state (int, RandomState or None): Seed. ``None`` uses NumPy's global
            random state (so ``np.random.seed`` still works as in qcml 0.1).

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(2 * (n_samples // 2), n_features)``
        and labels ``y`` in ``{-1, 1}``.

    Example:
        >>> X, y = generate_two_curves(10, 3, degree=2, offset=0.1, noise=0.01,
        ...                            random_state=0)
        >>> X.shape, sorted(set(y.tolist()))
        ((10, 3), [-1, 1])
    """
    rng = check_random_state(random_state)
    fourier_coeffs = rng.uniform(size=(n_features, degree + 1, 2))
    fourier_coeffs = fourier_coeffs / np.linalg.norm(fourier_coeffs)

    def sample_curve():
        points = np.zeros(shape=(n_samples // 2, n_features))
        for s in range(n_samples // 2):
            t = rng.rand()  # a point on the curve
            for i in range(n_features):  # each coordinate is its own series
                points[s, i] = fourier_series(
                    t, fourier_coeffs[i], degree=degree, noise=noise, random_state=rng
                )
        return points

    A = sample_curve()
    B = sample_curve() + offset  # same curve, shifted

    X = np.r_[A, B]
    y = np.array([-1] * (n_samples // 2) + [1] * (n_samples // 2))
    X = StandardScaler().fit_transform(X)
    return X, y
