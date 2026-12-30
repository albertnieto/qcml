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


"""Laplacian kernel; the NumPy, JAX and PyTorch versions compute the same formula.

Source: scikit-learn 1.10.0, ``sklearn.metrics.pairwise.laplacian_kernel``. Differs: ``gamma`` defaults to 1, not
``1 / n_features``, and can be one number per feature.
"""

from ._backend import check_inputs, get_backend


@check_inputs
def laplacian_kernel(x1, x2, backend="numpy", gamma=1):
    """Laplacian kernel.

    ``k(x, y) = exp(-gamma * ||x - y||_1)``

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        backend (str): Array library to use: ``"numpy"`` (default), ``"jax"`` or ``"torch"``.
        gamma (float | array): One number, or one per feature.

    Returns:
        The kernel value, as an array of the selected backend.

    Raises:
        ValueError: If ``backend`` is not supported.
        ImportError: If the backend library is not installed.

    Example:
        >>> import numpy as np
        >>> from qcml.kernels import laplacian_kernel
        >>> x, y = np.array([1.0, 2.0]), np.array([2.0, 0.5])
        >>> round(float(laplacian_kernel(x, y)), 4)
        0.0821
    """
    return get_backend(backend).laplacian_kernel(x1, x2, gamma=gamma)
