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


"""The inverse multiquadric kernel, in JAX.

Own code of a standard formula from the literature; no paper was read for it.
"""

import jax.numpy as jnp


def inverse_multiquadric_kernel(x1, x2, c=1.0, beta=0.5):
    """Inverse multiquadric kernel implemented with JAX.

    ``k(x, y) = (||x - y||^2 + c^2) ** (-beta)``

    It falls off much more slowly than the RBF kernel. Note that ``k(x, x)`` is
    ``c ** (-2 beta)``, which is 1 only for ``c = 1``.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        c (float): Softening constant, positive. Default 1.0.
        beta (float): Exponent, positive. Default 0.5.

    Returns:
        The kernel value. Leading batch dimensions are broadcast, so passing
        arrays of shape ``(..., n_features)`` returns shape ``(...)``.
    """
    if c <= 0 or beta <= 0:
        raise ValueError("c and beta must be positive.")
    return (jnp.sum((x1 - x2) ** 2, axis=-1) + c**2) ** (-beta)
