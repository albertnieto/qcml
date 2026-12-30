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

"""Cauchy kernel; the NumPy, JAX and PyTorch versions compute the same formula.

Own design choice of the standard form ``1 / (1 + ||x - y||^2 / l^2)``; no paper was read.
"""

from ._backend import check_inputs, get_backend


@check_inputs
def cauchy_kernel(x1, x2, backend="numpy", length_scale=1.0):
    """Cauchy kernel.

    ``k(x, y) = 1 / (1 + ||x - y||^2 / length_scale^2)``

    Heavy-tailed: distant points keep some similarity. It is the rational
    quadratic kernel with ``alpha = 1`` and ``length_scale / sqrt(2)``.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        backend (str): ``"numpy"`` (default), ``"jax"`` or ``"torch"``.
        length_scale (float | array): Distance scale, positive: one number, or
            one per feature. Default 1.0.

    Returns:
        The kernel value. Leading batch dimensions are broadcast, so passing
        arrays of shape ``(..., n_features)`` returns shape ``(...)``.

    Raises:
        ValueError: For invalid settings or an unknown backend.

    Example:
        >>> import numpy as np
        >>> from qcml.kernels import cauchy_kernel
        >>> float(cauchy_kernel(np.array([0.0]), np.array([1.0])))
        0.5
    """
    return get_backend(backend).cauchy_kernel(x1, x2, length_scale=length_scale)
