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

"""Rational quadratic kernel; the NumPy, JAX and PyTorch versions compute the same formula.

Source: scikit-learn 1.10.0, ``sklearn.gaussian_process.kernels.RationalQuadratic``, followed exactly; one length scale per
feature is own design.
"""

from ._backend import check_inputs, get_backend


@check_inputs
def rational_quadratic_kernel(x1, x2, length_scale=1.0, alpha=1.0, backend="numpy"):
    """Rational quadratic kernel.

    ``k(x, y) = (1 + ||x - y||^2 / (2 alpha length_scale^2)) ** (-alpha)``

    A mixture of RBF kernels with many length scales. It tends to the RBF kernel when
    ``alpha`` goes to infinity. It matches
    ``sklearn.gaussian_process.kernels.RationalQuadratic``.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        length_scale (float | array): One number, or one per feature.
        alpha (float): Mixing parameter, must be positive. Default 1.0.
        backend (str): Array library: ``"numpy"`` (default), ``"jax"`` or ``"torch"``.

    Returns:
        The kernel value. Leading batch dimensions are broadcast, so passing
        arrays of shape ``(..., n_features)`` returns shape ``(...)``.

    Raises:
        ValueError: If a parameter is invalid or ``backend`` is not supported.
        ImportError: If the backend library is not installed.

    Example:
        >>> import numpy as np
        >>> from qcml.kernels import rational_quadratic_kernel
        >>> round(float(rational_quadratic_kernel(np.array([0.0]), np.array([1.0]))), 4)
        0.6667
    """
    return get_backend(backend).rational_quadratic_kernel(x1, x2, length_scale, alpha)
