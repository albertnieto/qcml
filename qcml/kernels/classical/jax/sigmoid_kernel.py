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


"""The sigmoid kernel, in JAX.

Source: the formula of scikit-learn's ``sklearn.metrics.pairwise.sigmoid_kernel`` with
``gamma=alpha``, ``coef0=c`` (the test ``tests/kernels/test_kernel_sources.py`` checks
it); the code is qcml's own.
"""

import jax.numpy as jnp


def sigmoid_kernel(x1, x2, alpha=1, c=0):
    """Sigmoid (hyperbolic tangent) kernel implemented with JAX.

    ``k(x, y) = tanh(alpha * <x, y> + c)``

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        alpha (float): Slope applied to the inner product.
        c (float): Bias term.

    Returns:
        The kernel value. Leading batch dimensions are broadcast, so passing
        arrays of shape ``(..., n_features)`` returns shape ``(...)``.
    """
    return jnp.tanh(alpha * jnp.sum(x1 * x2, axis=-1) + c)
