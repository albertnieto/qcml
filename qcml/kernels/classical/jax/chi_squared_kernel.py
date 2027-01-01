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


"""The chi squared kernel, in JAX.

Own code of ``sum 2 x y / (x + y)``; no paper was read for it. It is not scikit-learn's
``additive_chi2_kernel``, which is ``-sum (x - y)^2 / (x + y)``.
"""

import jax.numpy as jnp


def chi_squared_kernel(x1, x2, eps=1e-8):
    """Additive chi-squared kernel implemented with JAX.

    ``k(x, y) = sum_i 2 * x_i * y_i / (x_i + y_i)``

    This kernel is intended for non-negative features such as histograms.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        eps (float): Small constant that avoids division by zero.

    Returns:
        The kernel value. Leading batch dimensions are broadcast, so passing
        arrays of shape ``(..., n_features)`` returns shape ``(...)``.
    """
    return jnp.sum((2 * x1 * x2) / (x1 + x2 + eps), axis=-1)
