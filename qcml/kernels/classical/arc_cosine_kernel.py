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

"""Arc cosine kernel; the NumPy, JAX and PyTorch versions compute the same formula.

Source: the arc-cosine kernel of Cho and Saul (2009). That paper was not read; degree 1
was compared with the form in Lee et al., arXiv:1711.00165v3, appendix B, Eq. (11).
"""

from ._backend import check_inputs, get_backend


@check_inputs
def arc_cosine_kernel(x1, x2, backend="numpy", degree=1):
    """Arc-cosine kernel (Cho and Saul, 2009).

    With ``t`` the angle between ``x`` and ``y``:

    ``k(x, y) = (1 / pi) * ||x||^n * ||y||^n * J_n(t)``, where

    * ``J_0 = pi - t``
    * ``J_1 = sin t + (pi - t) cos t``
    * ``J_2 = 3 sin t cos t + (pi - t) (1 + 2 cos^2 t)``

    It is the kernel of an infinitely wide one-layer network with activation
    ``max(0, z)^n`` (``n = 1`` is ReLU). A zero vector gives 0.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        backend (str): ``"numpy"`` (default), ``"jax"`` or ``"torch"``.
        degree (int): ``n``: 0, 1 or 2. Default 1.

    Returns:
        The kernel value. Leading batch dimensions are broadcast, so passing
        arrays of shape ``(..., n_features)`` returns shape ``(...)``.

    Raises:
        ValueError: For invalid settings or an unknown backend.

    Example:
        >>> import numpy as np
        >>> from qcml.kernels import arc_cosine_kernel
        >>> x, y = np.array([1.0, 0.0]), np.array([0.0, 1.0])
        >>> round(float(arc_cosine_kernel(x, y, degree=0)), 6)
        0.5
    """
    return get_backend(backend).arc_cosine_kernel(x1, x2, degree=degree)
