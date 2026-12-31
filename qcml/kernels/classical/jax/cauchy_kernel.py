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


"""The cauchy kernel, in JAX.

Own code of a standard formula from the literature; no paper was read for it.
"""

import jax.numpy as jnp

from .._backend import is_number
from ._ard import per_feature


def cauchy_kernel(x1, x2, length_scale=1.0):
    """Cauchy kernel implemented with JAX.

    ``k(x, y) = 1 / (1 + ||x - y||^2 / length_scale^2)``

    Heavy-tailed: distant points keep some similarity. It is the rational
    quadratic kernel with ``alpha = 1`` and ``length_scale / sqrt(2)``.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        length_scale (float | array): Distance scale, positive: one number, or
            one per feature. Default 1.0.

    Returns:
        The kernel value. Leading batch dimensions are broadcast, so passing
        arrays of shape ``(..., n_features)`` returns shape ``(...)``.
    """
    if is_number(length_scale):
        if length_scale <= 0:
            raise ValueError("length_scale must be positive.")
        scale = length_scale
    else:
        scale = per_feature(x1, length_scale, "length_scale", positive=True)
    return 1.0 / (1.0 + jnp.sum(((x1 - x2) / scale) ** 2, axis=-1))
