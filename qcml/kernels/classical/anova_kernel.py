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


"""Anova kernel; the NumPy, JAX and PyTorch versions compute the same formula.

Own design: ``(sum_i exp(-sigma (x_i - y_i)^2))^d``. No paper was read for this form.
"""

from ._backend import check_inputs, get_backend


@check_inputs
def anova_kernel(x1, x2, backend="numpy", d=2, sigma=1):
    """ANOVA kernel.

    ``k(x, y) = (sum_i exp(-sigma * (x_i - y_i)^2)) ** d``

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        backend (str): Array library to use: ``"numpy"`` (default), ``"jax"`` or ``"torch"``.
        d (int): Degree of the kernel.
        sigma (float): Width parameter.

    Returns:
        The kernel value, as an array of the selected backend.

    Raises:
        ValueError: If ``backend`` is not supported.
        ImportError: If the backend library is not installed.

    Example:
        >>> import numpy as np
        >>> from qcml.kernels import anova_kernel
        >>> x, y = np.array([1.0, 2.0]), np.array([2.0, 0.5])
        >>> round(float(anova_kernel(x, y)), 4)
        0.224
    """
    return get_backend(backend).anova_kernel(x1, x2, d=d, sigma=sigma)
