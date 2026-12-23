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

"""One ``gamma`` or ``length_scale`` per feature (PyTorch)."""

import torch


def per_feature(x, value, name, *, positive=False):
    """``value`` as a tensor with one entry per feature of ``x``, checked."""
    value = torch.as_tensor(value, dtype=x.dtype, device=x.device)
    if value.shape != (x.shape[-1],):
        raise ValueError(
            f"{name} must be a number or have shape ({x.shape[-1]},), "
            f"got {tuple(value.shape)}."
        )
    if (value <= 0).any() if positive else (value < 0).any():
        raise ValueError(
            f"{name} must be {'positive' if positive else 'non-negative'}."
        )
    return value
