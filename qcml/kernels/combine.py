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

r"""Make new kernels by adding and multiplying kernels.

A weighted sum (with weights :math:`\ge 0`) and a product of valid kernels are
valid kernels again. The parts can be classical, quantum, or your own.

Own implementation of standard closure rules; no paper was read.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

__all__ = ["CombinedKernel", "sum_kernel", "product_kernel"]


class CombinedKernel:
    """A sum or product of kernels; build it with :func:`sum_kernel` or
    :func:`product_kernel`.

    Call it on two vectors (or batches, if every part broadcasts), or use
    :meth:`gram_matrix`, which computes each part's matrix the fastest way.
    """

    def __init__(self, parts: Sequence, operation: str, weights=None):
        if operation not in ("sum", "product"):
            raise ValueError(
                f"operation must be 'sum' or 'product', got {operation!r}."
            )
        self.parts: list[tuple[Callable, dict]] = []
        for part in parts:
            kernel, params = part if isinstance(part, tuple) else (part, {})
            if not callable(kernel):
                raise ValueError(
                    f"Each part must be a kernel or (kernel, params), got {part!r}."
                )
            self.parts.append((kernel, dict(params)))
        if not self.parts:
            raise ValueError("Give at least one kernel.")
        if weights is not None:
            weights = np.asarray(weights, dtype=float)
            if operation != "sum":
                raise ValueError("Only a sum takes weights.")
            if weights.shape != (len(self.parts),) or not (weights >= 0).all():
                raise ValueError(
                    "weights must be one number >= 0 per kernel; negative weights "
                    "would not give a kernel."
                )
        self.operation = operation
        self.weights = weights
        self.__name__ = f"{operation}_kernel"

    def _combine(self, values):
        if self.weights is not None:
            values = [w * v for w, v in zip(self.weights.tolist(), values, strict=True)]
        total = values[0]
        for value in values[1:]:
            total = total + value if self.operation == "sum" else total * value
        return total

    def __call__(self, x1, x2):
        return self._combine([kernel(x1, x2, **p) for kernel, p in self.parts])

    def gram_matrix(self, X1, X2) -> np.ndarray:
        """``K[i, j] = k(X1[i], X2[j])`` as a NumPy array."""
        from qcml.utils.kernel import compute_gram_matrix

        return self._combine(
            [
                np.asarray(compute_gram_matrix(X1, X2, kernel, **p), dtype=float)
                for kernel, p in self.parts
            ]
        )

    def __repr__(self) -> str:
        names = [getattr(k, "__name__", type(k).__name__) for k, _ in self.parts]
        return f"CombinedKernel({self.operation}: {', '.join(names)})"


def sum_kernel(*kernels, weights=None) -> CombinedKernel:
    r""":math:`k(x,y) = \sum_i w_i\, k_i(x,y)`.

    A sum says two points are similar when **any** of the parts says so.

    Args:
        *kernels: Kernels, or ``(kernel, params)`` pairs to fix their settings.
        weights: One number ``>= 0`` per kernel. ``None``: all 1. With fidelity
            kernels, weights that add to 1 keep ``k(x, x) = 1``.

    Returns:
        CombinedKernel: Usable wherever a qcml kernel is.

    Raises:
        ValueError: For no kernels or bad weights.

    Example:
        >>> import numpy as np
        >>> from qcml.kernels import linear_kernel, rbf_kernel
        >>> k = sum_kernel((rbf_kernel, {"gamma": 1.0}), linear_kernel)
        >>> x = np.array([1.0, 0.0])
        >>> float(k(x, x))
        2.0
    """
    return CombinedKernel(kernels, "sum", weights)


def product_kernel(*kernels) -> CombinedKernel:
    r""":math:`k(x,y) = \prod_i k_i(x,y)`.

    A product says two points are similar only when **all** parts say so.

    Args:
        *kernels: Kernels, or ``(kernel, params)`` pairs to fix their settings.

    Returns:
        CombinedKernel: Usable wherever a qcml kernel is.

    Raises:
        ValueError: For no kernels.

    Example:
        >>> import numpy as np
        >>> from qcml.kernels import periodic_kernel, rbf_kernel
        >>> fading_wave = product_kernel(periodic_kernel, (rbf_kernel, {"gamma": 0.1}))
        >>> x = np.array([0.3])
        >>> float(fading_wave(x, x))
        1.0
    """
    return CombinedKernel(kernels, "product")
