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


import math

import numpy as np


def arc_cosine_kernel(x1, x2, degree=1):
    """Arc-cosine kernel (Cho and Saul, 2009) implemented with NumPy.

    With ``t`` the angle between ``x`` and ``y``:

    ``k(x, y) = (1 / pi) * ||x||^n * ||y||^n * J_n(t)``, where

    * ``J_0 = pi - t``
    * ``J_1 = sin t + (pi - t) cos t``
    * ``J_2 = 3 sin t cos t + (pi - t) (1 + 2 cos^2 t)``

    It is the kernel of an infinitely wide one-layer network with activation
    ``max(0, z)^n`` (``n = 1`` is ReLU). A zero vector gives 0.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        degree (int): ``n``: 0, 1 or 2. Default 1.

    Returns:
        The kernel value. Leading batch dimensions are broadcast, so passing
        arrays of shape ``(..., n_features)`` returns shape ``(...)``.
    """
    if degree not in (0, 1, 2):
        raise ValueError(f"degree must be 0, 1 or 2, got {degree}.")
    norm1 = np.sqrt(np.sum(x1 * x1, axis=-1, keepdims=True))
    norm2 = np.sqrt(np.sum(x2 * x2, axis=-1, keepdims=True))
    u = x1 / np.where(norm1 > 0, norm1, np.ones_like(norm1))
    v = x2 / np.where(norm2 > 0, norm2, np.ones_like(norm2))
    # accurate also for (nearly) parallel vectors, where arccos loses digits
    angle = 2.0 * np.arctan2(
        np.sqrt(np.sum((u - v) ** 2, axis=-1)),
        np.sqrt(np.sum((u + v) ** 2, axis=-1)),
    )
    rest = math.pi - angle
    cos, sin = np.cos(angle), np.sin(angle)
    if degree == 0:
        shape = rest
    elif degree == 1:
        shape = sin + rest * cos
    else:
        shape = 3.0 * sin * cos + rest * (1.0 + 2.0 * cos**2)
    norms = (norm1 * norm2)[..., 0]
    value = norms**degree * shape / math.pi
    return np.where(norms > 0, value, np.zeros_like(value))
