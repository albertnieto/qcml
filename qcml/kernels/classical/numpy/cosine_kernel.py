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

"""The cosine kernel.

Source: the formula of scikit-learn's ``sklearn.metrics.pairwise.cosine_similarity``
(the test ``tests/kernels/test_kernel_sources.py`` checks it); the code is qcml's own.
"""

import numpy as np


def cosine_kernel(x1, x2):
    """Cosine kernel implemented with NumPy.

    ``k(x, y) = <x, y> / (||x|| ||y||)``, the cosine of the angle between ``x`` and ``y``.
    It does not depend on the length of the vectors. If one of them is the zero vector,
    the value is 0 (as in scikit-learn).

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.

    Returns:
        The kernel value, in ``[-1, 1]``. Leading batch dimensions are broadcast, so passing
        arrays of shape ``(..., n_features)`` returns shape ``(...)``.
    """
    dot = np.sum(x1 * x2, axis=-1)
    norm = np.sqrt(np.sum(x1 * x1, axis=-1) * np.sum(x2 * x2, axis=-1))
    return np.where(norm > 0, dot / np.where(norm > 0, norm, 1.0), 0.0)
