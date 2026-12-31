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


"""The histogram intersection kernel, in PyTorch.

Own code of a standard formula from the literature; no paper was read for it.
"""

import torch


def histogram_intersection_kernel(x1, x2):
    """Histogram intersection kernel implemented with PyTorch.

    ``k(x, y) = sum_i min(x_i, y_i)``

    This kernel is intended for non-negative features such as histograms.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.

    Returns:
        The kernel value. Leading batch dimensions are broadcast, so passing
        arrays of shape ``(..., n_features)`` returns shape ``(...)``.
    """
    return torch.sum(torch.minimum(x1, x2), dim=-1)
