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

"""Exponential chi2 kernel; the NumPy, JAX and PyTorch versions compute the same formula.

Source: scikit-learn 1.10.0, ``sklearn.metrics.pairwise.chi2_kernel``, followed exactly for one ``gamma``.
"""

from ._backend import check_inputs, get_backend


@check_inputs
def exponential_chi2_kernel(x1, x2, backend="numpy", gamma=1.0):
    """Exponential chi-squared kernel.

    ``k(x, y) = exp(-gamma * sum_i (x_i - y_i)^2 / (x_i + y_i))``

    For non-negative features such as histograms. Terms with ``x_i = y_i = 0``
    count as 0. It matches ``sklearn.metrics.pairwise.chi2_kernel``.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        backend (str): ``"numpy"`` (default), ``"jax"`` or ``"torch"``.
        gamma (float): Inverse scale, non-negative. Default 1.0.

    Returns:
        The kernel value. Leading batch dimensions are broadcast, so passing
        arrays of shape ``(..., n_features)`` returns shape ``(...)``.

    Raises:
        ValueError: For invalid settings or an unknown backend.

    Example:
        >>> import numpy as np
        >>> from qcml.kernels import exponential_chi2_kernel
        >>> x = np.array([0.0, 1.0])
        >>> float(exponential_chi2_kernel(x, x))
        1.0
    """
    return get_backend(backend).exponential_chi2_kernel(x1, x2, gamma=gamma)
