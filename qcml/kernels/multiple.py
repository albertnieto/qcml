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

r"""Learn how much each of several kernels should count.

The weights maximise the **centred kernel alignment** with the labels: a number
between -1 and 1 saying how well "similar by the kernel" agrees with "same
label" (Cortes, Mohri and Rostamizadeh, 2012).

Centred alignment as in Cortes, Mohri and Rostamizadeh (2012), named from the
literature; the paper was not read.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls

from qcml.kernels.combine import CombinedKernel

__all__ = ["learn_kernel_weights"]

_METHODS = ("alignf", "align", "uniform")


def _centre(K: np.ndarray) -> np.ndarray:
    return K - K.mean(axis=0) - K.mean(axis=1, keepdims=True) + K.mean()


def _target(y, task: str) -> np.ndarray:
    """The centred "ideal kernel" of the labels."""
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError("y must be one-dimensional.")
    if task == "classification":
        classes = np.unique(y)
        if len(classes) < 2:
            raise ValueError("y needs at least two classes.")
        Y = (y[:, None] == classes[None, :]).astype(float)  # one column per class
    else:
        Y = y.astype(float)[:, None]
        if np.ptp(Y) == 0:
            raise ValueError("y is constant.")
    return _centre(Y @ Y.T)


def learn_kernel_weights(
    kernels, X, y, method="alignf", task="classification"
) -> CombinedKernel:
    r"""A weighted sum of ``kernels`` that fits the labels.

    With centred training matrices :math:`K_k^c` and the label matrix
    :math:`T` (same class or not, centred):

    - ``"align"``: each weight is the alignment of that kernel alone,
      :math:`w_k \propto \langle K_k^c, T\rangle / \lVert K_k^c\rVert`
      (negative ones become 0).
    - ``"alignf"``: the weights :math:`w \ge 0` whose **combined** kernel has the
      largest alignment (a non-negative least-squares problem). It accounts for
      kernels that say the same thing.
    - ``"uniform"``: equal weights, the baseline to beat.

    Weights are scaled to add to 1. Use **training data only**;
    :class:`~qcml.models.classical.kernel_models.MultipleKernelSVC` does this
    inside ``fit``.

    Args:
        kernels: List of kernels or ``(kernel, params)`` pairs, classical or
            quantum.
        X: Training data.
        y: Its labels, or numbers for regression.
        method (str): ``"alignf"``, ``"align"`` or ``"uniform"``.
        task (str): ``"classification"`` (``y`` are classes) or ``"regression"``.

    Returns:
        CombinedKernel: The weighted sum; the weights are its ``weights``.

    Raises:
        ValueError: For an unknown method or task, or if no kernel agrees with
            the labels at all.

    Example:
        >>> import numpy as np
        >>> from qcml.kernels import linear_kernel, rbf_kernel
        >>> X = np.random.default_rng(0).normal(size=(30, 2))
        >>> y = np.where(X[:, 0] > 0, 1, -1)
        >>> combined = learn_kernel_weights([linear_kernel, rbf_kernel], X, y)
        >>> combined.weights.shape
        (2,)
    """
    from qcml.utils.kernel import compute_gram_matrix

    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}.")
    if task not in ("classification", "regression"):
        raise ValueError(f"task must be classification or regression, got {task!r}.")
    parts = CombinedKernel(kernels, "sum").parts
    n_kernels = len(parts)
    if method == "uniform":
        return CombinedKernel(kernels, "sum", np.full(n_kernels, 1.0 / n_kernels))

    target = _target(y, task)
    centred = [
        _centre(np.asarray(compute_gram_matrix(X, X, k, **p), dtype=float))
        for k, p in parts
    ]
    norms = np.array([np.linalg.norm(K) for K in centred])
    usable = norms > 1e-12  # a constant kernel carries no information
    columns = np.stack(
        [K.ravel() / n if ok else K.ravel() * 0.0
         for K, n, ok in zip(centred, norms, usable, strict=True)],
        axis=1,
    )  # fmt: skip
    if method == "align":
        scaled = np.clip(columns.T @ target.ravel(), 0.0, None)
        weights = scaled
    else:
        # min ||sum_k v_k Kc_k/||Kc_k|| - T||^2 with v >= 0, then undo the scaling
        scaled, _ = nnls(columns, target.ravel())
        weights = np.where(usable, scaled / np.where(usable, norms, 1.0), 0.0)
    if not weights.sum() > 0:
        raise ValueError("None of the kernels agrees with the labels.")
    return CombinedKernel(kernels, "sum", weights / weights.sum())
