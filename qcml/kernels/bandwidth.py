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

r"""Choose a kernel bandwidth from the data: the median heuristic.

Distance kernels such as :math:`e^{-\gamma\,d(x,y)}` need a ``gamma`` that fits
the data: too large and every point is unlike every other, too small and all look
alike. A common starting point is one over the median distance between the
training points, so that a typical pair gets the value :math:`e^{-1}`.

The median heuristic is common practice; no paper was read for it.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist
from sklearn.utils import check_random_state

__all__ = ["median_gamma"]

_METRICS = {"sqeuclidean": "sqeuclidean", "manhattan": "cityblock"}


def median_gamma(
    X,
    metric="sqeuclidean",
    per_feature=False,
    max_samples=2000,
    random_state=0,
):
    r"""``gamma = 1 / median`` of the distances between the points of ``X``.

    Use ``metric="sqeuclidean"`` for :func:`~qcml.kernels.rbf_kernel` and
    ``"manhattan"`` for :func:`~qcml.kernels.laplacian_kernel`. Compute it on
    **training data only**.

    Some authors write the Gaussian kernel as :math:`e^{-d^2/(2\sigma^2)}` with
    :math:`\sigma` the median distance; that is half of this ``gamma``. Search
    over a few multiples of the value if the result matters.

    Args:
        X: Data of shape ``(n_samples, n_features)``.
        metric (str): ``"sqeuclidean"`` or ``"manhattan"``.
        per_feature (bool): Return one value per feature,
            ``1 / (n_features * median_j)``, with the median taken in feature
            ``j`` alone. A typical pair still gets about :math:`e^{-1}`, and
            features on very different scales count equally.
        max_samples (int): Use a random part of this size for larger data.
        random_state (int, RandomState or None): Seed for that part.

    Returns:
        float or ndarray: ``gamma``. Where the median is 0 (many equal values,
        for example with bits) the mean is used; a constant feature gets 0, or
        ``1.0`` is returned if all points are equal.

    Raises:
        ValueError: For an unknown metric, fewer than two samples or values that
            are not finite.

    Example:
        >>> median_gamma([[0.0], [1.0], [3.0]])  # squared distances 1, 9, 4
        0.25
    """
    if metric not in _METRICS:
        raise ValueError(f"metric must be one of {sorted(_METRICS)}, got {metric!r}.")
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or len(X) < 2 or not np.isfinite(X).all():
        raise ValueError("X must be a finite array (n_samples >= 2, n_features).")
    if len(X) > max_samples:
        rng = check_random_state(random_state)
        X = X[rng.choice(len(X), max_samples, replace=False)]

    def typical(data) -> float:
        distances = pdist(data, _METRICS[metric])
        return float(np.median(distances) or distances.mean())

    if not per_feature:
        value = typical(X)
        return 1.0 / value if value > 0 else 1.0
    values = np.array([typical(X[:, [j]]) for j in range(X.shape[1])])
    with np.errstate(divide="ignore"):
        return np.where(values > 0, 1.0 / (X.shape[1] * values), 0.0)
