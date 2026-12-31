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


"""The exponential chi2 kernel, in PyTorch.

Source: the formula of scikit-learn's ``sklearn.metrics.pairwise.chi2_kernel`` (the test
``tests/kernels/test_kernel_sources.py`` checks it); the code is qcml's own.
"""

import torch


def exponential_chi2_kernel(x1, x2, gamma=1.0):
    """Exponential chi-squared kernel implemented with PyTorch.

    ``k(x, y) = exp(-gamma * sum_i (x_i - y_i)^2 / (x_i + y_i))``

    For non-negative features such as histograms. Terms with ``x_i = y_i = 0``
    count as 0. It matches ``sklearn.metrics.pairwise.chi2_kernel``.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        gamma (float): Inverse scale, non-negative. Default 1.0.

    Returns:
        The kernel value. Leading batch dimensions are broadcast, so passing
        arrays of shape ``(..., n_features)`` returns shape ``(...)``.
    """
    if gamma < 0:
        raise ValueError("gamma must be non-negative.")
    if (x1 < 0).any() or (x2 < 0).any():
        raise ValueError("The features must be non-negative.")
    total = x1 + x2
    safe = torch.where(total > 0, total, torch.ones_like(total))
    terms = torch.where(total > 0, (x1 - x2) ** 2 / safe, torch.zeros_like(safe))
    return torch.exp(-gamma * torch.sum(terms, dim=-1))
