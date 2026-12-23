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


import math

import torch


def spectral_mixture_kernel(x1, x2, weights=None, means=None, variances=None):
    """Spectral mixture kernel (Wilson and Adams, 2013) implemented with PyTorch.

    With ``t = x - y``, ``Q`` components and ``d`` features:

    ``k(x, y) = sum_q w_q * prod_p exp(-2 pi^2 t_p^2 v_qp) * cos(2 pi t_p m_qp)``

    A mixture of Gaussians in frequency space: it can describe repeating and
    fading patterns at once. With the defaults it is the RBF kernel with
    ``gamma = 0.5``.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        weights (array): ``w``, shape ``(Q,)``, non-negative. Default ``[1.0]``.
        means (float | array): Frequencies ``m``: one number or shape ``(Q, d)``.
            Default 0.
        variances (float | array): ``v``, non-negative: one number or shape
            ``(Q, d)``. Default ``1 / (4 pi^2)``.

    Returns:
        The kernel value. Leading batch dimensions are broadcast, so passing
        arrays of shape ``(..., n_features)`` returns shape ``(...)``.
    """
    n_features = x1.shape[-1]
    weights = torch.as_tensor(
        [1.0] if weights is None else weights, dtype=x1.dtype, device=x1.device
    )
    means = torch.as_tensor(
        0.0 if means is None else means, dtype=x1.dtype, device=x1.device
    )
    variances = torch.as_tensor(
        1.0 / (4.0 * math.pi**2) if variances is None else variances,
        dtype=x1.dtype,
        device=x1.device,
    )
    if weights.ndim != 1:
        raise ValueError("weights must have shape (Q,).")
    expected = (weights.shape[0], n_features)
    for name, value in (("means", means), ("variances", variances)):
        if value.ndim != 0 and tuple(value.shape) != expected:
            raise ValueError(f"{name} must be a number or have shape {expected}.")
    if (weights < 0).any() or (variances < 0).any():
        raise ValueError("weights and variances must be non-negative.")
    lag = (x1 - x2)[..., None, :]  # one copy per component
    factors = torch.exp(-2.0 * math.pi**2 * lag**2 * variances) * torch.cos(
        2.0 * math.pi * lag * means
    )
    return torch.sum(weights * torch.prod(factors, dim=-1), dim=-1)
