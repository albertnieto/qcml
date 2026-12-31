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

"""The matern kernel, in PyTorch.

Source: the formula of scikit-learn's ``sklearn.gaussian_process.kernels.Matern`` (the
test ``tests/kernels/test_kernel_sources.py`` checks it); the code is qcml's own.
"""

import math

import torch

from .._backend import is_number
from ._ard import per_feature


def _sq(x1, x2):
    return torch.sum((x1 - x2) ** 2, dim=-1)


def _dist(x1, x2):
    # sqrt has an infinite derivative at 0; the double where keeps gradients finite.
    sq = _sq(x1, x2)
    safe = torch.where(sq > 0, sq, torch.ones_like(sq))
    return torch.where(sq > 0, torch.sqrt(safe), torch.zeros_like(sq))


def matern_kernel(x1, x2, length_scale=1.0, nu=1.5):
    """Matern kernel. Implemented with PyTorch.

    With ``d = ||x - y|| / length_scale``:

    * ``nu = 0.5``: ``k = exp(-d)``
    * ``nu = 1.5``: ``k = (1 + sqrt(3) d) exp(-sqrt(3) d)``
    * ``nu = 2.5``: ``k = (1 + sqrt(5) d + 5 d^2 / 3) exp(-sqrt(5) d)``

    Smaller ``nu`` gives less smooth functions. It matches
    ``sklearn.gaussian_process.kernels.Matern`` for these three values of ``nu``.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        length_scale (float | array): Distance scale, positive: one number, or
            one per feature. Default 1.0.
        nu (float): Smoothness, one of 0.5, 1.5 or 2.5. Default 1.5.

    Returns:
        The kernel value. Leading batch dimensions are broadcast, so passing
        arrays of shape ``(..., n_features)`` returns shape ``(...)``.
    """
    if nu not in (0.5, 1.5, 2.5):
        raise ValueError(f"nu must be 0.5, 1.5 or 2.5, got {nu}.")
    if is_number(length_scale):
        if length_scale <= 0:
            raise ValueError(f"length_scale must be positive, got {length_scale}.")
        d = _dist(x1, x2) / length_scale
    else:
        scale = per_feature(x1, length_scale, "length_scale", positive=True)
        d = _dist(x1 / scale, x2 / scale)
    if nu == 0.5:
        return torch.exp(-d)
    if nu == 1.5:
        s = math.sqrt(3.0) * d
        return (1.0 + s) * torch.exp(-s)
    s = math.sqrt(5.0) * d
    return (1.0 + s + s * s / 3.0) * torch.exp(-s)
