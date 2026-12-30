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

"""Inverse multiquadric kernel; the NumPy, JAX and PyTorch versions compute the same formula.

Own implementation of the standard form ``(||x - y||^2 + c^2)^-beta``; no paper was read.
"""

from ._backend import check_inputs, get_backend


@check_inputs
def inverse_multiquadric_kernel(x1, x2, backend="numpy", c=1.0, beta=0.5):
    """Inverse multiquadric kernel.

    ``k(x, y) = (||x - y||^2 + c^2) ** (-beta)``

    It falls off much more slowly than the RBF kernel. Note that ``k(x, x)`` is
    ``c ** (-2 beta)``, which is 1 only for ``c = 1``.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        backend (str): ``"numpy"`` (default), ``"jax"`` or ``"torch"``.
        c (float): Softening constant, positive. Default 1.0.
        beta (float): Exponent, positive. Default 0.5.

    Returns:
        The kernel value. Leading batch dimensions are broadcast, so passing
        arrays of shape ``(..., n_features)`` returns shape ``(...)``.

    Raises:
        ValueError: For invalid settings or an unknown backend.

    Example:
        >>> import numpy as np
        >>> from qcml.kernels import inverse_multiquadric_kernel
        >>> float(inverse_multiquadric_kernel(np.array([0.0]), np.array([0.0]), c=2.0))
        0.5
    """
    return get_backend(backend).inverse_multiquadric_kernel(x1, x2, c=c, beta=beta)
