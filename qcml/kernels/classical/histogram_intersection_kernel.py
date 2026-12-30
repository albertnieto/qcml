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


"""Histogram intersection kernel; the NumPy, JAX and PyTorch versions compute the same formula.

Own implementation of the standard form ``sum min(x_i, y_i)``; no paper was read.
"""

from ._backend import check_inputs, get_backend


@check_inputs
def histogram_intersection_kernel(x1, x2, backend="numpy"):
    """Histogram intersection kernel.

    ``k(x, y) = sum_i min(x_i, y_i)``

    This kernel is intended for non-negative features such as histograms.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        backend (str): Array library to use: ``"numpy"`` (default), ``"jax"`` or ``"torch"``.

    Returns:
        The kernel value, as an array of the selected backend.

    Raises:
        ValueError: If ``backend`` is not supported.
        ImportError: If the backend library is not installed.

    Example:
        >>> import numpy as np
        >>> from qcml.kernels import histogram_intersection_kernel
        >>> x, y = np.array([1.0, 2.0]), np.array([2.0, 0.5])
        >>> round(float(histogram_intersection_kernel(x, y)), 4)
        1.5
    """
    return get_backend(backend).histogram_intersection_kernel(x1, x2)
