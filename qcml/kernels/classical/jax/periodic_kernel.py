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

"""The periodic kernel, in JAX.

Source: the formula of scikit-learn's
``sklearn.gaussian_process.kernels.ExpSineSquared`` (the test
``tests/kernels/test_kernel_sources.py`` checks it); the code is qcml's own.
"""

import math

import jax.numpy as jnp


def _sq(x1, x2):
    return jnp.sum((x1 - x2) ** 2, axis=-1)


def _dist(x1, x2):
    # sqrt has an infinite derivative at 0; the double where keeps gradients finite.
    sq = _sq(x1, x2)
    safe = jnp.where(sq > 0, sq, 1.0)
    return jnp.where(sq > 0, jnp.sqrt(safe), 0.0)


def periodic_kernel(x1, x2, length_scale=1.0, periodicity=1.0):
    """Periodic (exp-sine-squared) kernel. Implemented with JAX.

    ``k(x, y) = exp(-2 sin^2(pi ||x - y|| / periodicity) / length_scale^2)``

    Points whose distance is a multiple of ``periodicity`` are treated as identical. It
    matches ``sklearn.gaussian_process.kernels.ExpSineSquared``.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        length_scale (float): Length scale, must be positive. Default 1.0.
        periodicity (float): Distance after which the pattern repeats, must be positive.
            Default 1.0.

    Returns:
        The kernel value. Leading batch dimensions are broadcast, so passing
        arrays of shape ``(..., n_features)`` returns shape ``(...)``.
    """
    if length_scale <= 0 or periodicity <= 0:
        raise ValueError("length_scale and periodicity must be positive.")
    d = _dist(x1, x2)
    return jnp.exp(-2.0 * jnp.sin(math.pi * d / periodicity) ** 2 / length_scale**2)
