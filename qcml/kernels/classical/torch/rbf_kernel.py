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


"""The rbf kernel, in PyTorch.

Source: the formula of scikit-learn's ``sklearn.metrics.pairwise.rbf_kernel`` (the test
``tests/kernels/test_kernel_sources.py`` checks it); the code is qcml's own.
"""

import torch

from .._backend import is_number
from ._ard import per_feature


def rbf_kernel(x1, x2, gamma=None):
    """Radial basis function (RBF) kernel implemented with PyTorch.

    ``k(x, y) = exp(-gamma * ||x - y||^2)``, or
    ``exp(-sum_i gamma_i (x_i - y_i)^2)`` with one ``gamma`` per feature.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        gamma (float | array | None): Inverse length scale: one number, or one
            per feature, each ``>= 0``. ``None``: ``1 / n_features``, the same
            default as scikit-learn.

    Returns:
        The kernel value. Leading batch dimensions are broadcast, so passing
        arrays of shape ``(..., n_features)`` returns shape ``(...)``.
    """
    if gamma is None:
        gamma = 1.0 / x1.shape[-1]
    if not is_number(gamma):
        gamma = per_feature(x1, gamma, "gamma")
        return torch.exp(-torch.sum(gamma * (x1 - x2) ** 2, dim=-1))
    return torch.exp(-gamma * torch.sum((x1 - x2) ** 2, dim=-1))
