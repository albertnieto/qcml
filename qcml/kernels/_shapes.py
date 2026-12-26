# Copyright 2026 Albert Nieto

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The shape of a kernel's result: one value, a row or column, or a Gram matrix."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def pairwise(gram_fn: Callable, x1, x2, *args, **kwargs):
    """Evaluate a kernel through its Gram function.

    Args:
        gram_fn: ``gram_fn(X1, X2, *args, **kwargs)``, the matrix of all pairs.
        x1: One vector ``(n_features,)`` or a matrix ``(n1, n_features)``.
        x2: One vector ``(n_features,)`` or a matrix ``(n2, n_features)``.

    Returns:
        A scalar for two vectors, the ``(n1, n2)`` Gram matrix for two
        matrices, and one value per row for a vector and a matrix.

    Raises:
        ValueError: For inputs with more than two dimensions, or with different
            numbers of features.
    """
    ndim1, ndim2 = np.ndim(x1), np.ndim(x2)
    if max(ndim1, ndim2) > 2:
        raise ValueError(
            f"Give vectors or matrices, not arrays of {max(ndim1, ndim2)} dimensions."
        )
    n1, n2 = (np.shape(x)[-1] if np.ndim(x) else 1 for x in (x1, x2))
    if n1 != n2:
        raise ValueError(
            f"The two inputs have different numbers of features: {n1} and {n2}."
        )
    X1, X2 = (
        x
        if np.ndim(x) == 2
        else x.reshape(1, -1)
        if hasattr(x, "reshape")
        else np.reshape(x, (1, -1))
        for x in (x1, x2)
    )
    K = gram_fn(X1, X2, *args, **kwargs)
    if ndim2 < 2:
        K = K[:, 0]
    return K[0] if ndim1 < 2 else K
