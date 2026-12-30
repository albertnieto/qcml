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

"""Matern kernel; the NumPy, JAX and PyTorch versions compute the same formula.

Source: scikit-learn 1.10.0, ``sklearn.gaussian_process.kernels.Matern``, followed exactly for ``nu`` 0.5, 1.5 and 2.5.
"""

from ._backend import check_inputs, get_backend


@check_inputs
def matern_kernel(x1, x2, length_scale=1.0, nu=1.5, backend="numpy"):
    """Matern kernel.

    With ``d = ||x - y|| / length_scale``:

    * ``nu = 0.5``: ``k = exp(-d)``
    * ``nu = 1.5``: ``k = (1 + sqrt(3) d) exp(-sqrt(3) d)``
    * ``nu = 2.5``: ``k = (1 + sqrt(5) d + 5 d^2 / 3) exp(-sqrt(5) d)``

    Smaller ``nu`` gives less smooth functions. It matches
    ``sklearn.gaussian_process.kernels.Matern`` for these three values of ``nu``.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        length_scale (float | array): One number, or one per feature.
        nu (float): Smoothness, one of 0.5, 1.5 or 2.5. Default 1.5.
        backend (str): Array library: ``"numpy"`` (default), ``"jax"`` or ``"torch"``.

    Returns:
        The kernel value. Leading batch dimensions are broadcast, so passing
        arrays of shape ``(..., n_features)`` returns shape ``(...)``.

    Raises:
        ValueError: If a parameter is invalid or ``backend`` is not supported.
        ImportError: If the backend library is not installed.

    Example:
        >>> import numpy as np
        >>> from qcml.kernels import matern_kernel
        >>> round(float(matern_kernel(np.array([0.0]), np.array([1.0]), nu=0.5)), 4)
        0.3679
    """
    return get_backend(backend).matern_kernel(x1, x2, length_scale, nu)
