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

"""Spectral mixture kernel; the NumPy, JAX and PyTorch versions compute the same formula.

Source: Wilson and Adams, arXiv:1302.4245v3, Eq. (12), followed exactly. The default
parameters are own design.
"""

from ._backend import check_inputs, get_backend


@check_inputs
def spectral_mixture_kernel(
    x1, x2, backend="numpy", weights=None, means=None, variances=None
):
    """Spectral mixture kernel (Wilson and Adams, 2013).

    With ``t = x - y``, ``Q`` components and ``d`` features:

    ``k(x, y) = sum_q w_q * prod_p exp(-2 pi^2 t_p^2 v_qp) * cos(2 pi t_p m_qp)``

    A mixture of Gaussians in frequency space: it can describe repeating and
    fading patterns at once. With the defaults it is the RBF kernel with
    ``gamma = 0.5``.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        backend (str): ``"numpy"`` (default), ``"jax"`` or ``"torch"``.
        weights (array): ``w``, shape ``(Q,)``, non-negative. Default ``[1.0]``.
        means (float | array): Frequencies ``m``: one number or shape ``(Q, d)``.
            Default 0.
        variances (float | array): ``v``, non-negative: one number or shape
            ``(Q, d)``. Default ``1 / (4 pi^2)``.

    Returns:
        The kernel value. Leading batch dimensions are broadcast, so passing
        arrays of shape ``(..., n_features)`` returns shape ``(...)``.

    Raises:
        ValueError: For invalid settings or an unknown backend.

    Example:
        >>> import numpy as np
        >>> from qcml.kernels import spectral_mixture_kernel
        >>> x = np.array([0.3, 0.1])
        >>> float(spectral_mixture_kernel(x, x, weights=[0.25, 0.75]))
        1.0
    """
    return get_backend(backend).spectral_mixture_kernel(
        x1, x2, weights=weights, means=means, variances=variances
    )
