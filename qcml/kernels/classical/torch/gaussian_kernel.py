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


"""The gaussian kernel, in PyTorch.

Source: the formula of scikit-learn's ``sklearn.metrics.pairwise.rbf_kernel`` with
``gamma=1`` (the test ``tests/kernels/test_kernel_sources.py`` checks it); the code is
qcml's own.
"""

from .rbf_kernel import rbf_kernel


def gaussian_kernel(x1, x2, gamma=1):
    """Gaussian kernel implemented with PyTorch.

    ``k(x, y) = exp(-gamma * ||x - y||^2)``

    The same kernel as :func:`rbf_kernel`; only the default ``gamma`` differs
    (1 here, ``1 / n_features`` there).

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        gamma (float | array): Inverse length scale: one number, or one per
            feature.

    Returns:
        The kernel value. Leading batch dimensions are broadcast, so passing
        arrays of shape ``(..., n_features)`` returns shape ``(...)``.
    """
    return rbf_kernel(x1, x2, gamma=gamma)
