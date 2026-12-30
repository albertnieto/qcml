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

"""Cosine kernel; the NumPy, JAX and PyTorch versions compute the same formula.

Source: scikit-learn 1.10.0, ``sklearn.metrics.pairwise.cosine_similarity``, followed exactly.
"""

from ._backend import check_inputs, get_backend


@check_inputs
def cosine_kernel(x1, x2, backend="numpy"):
    """Cosine kernel.

    ``k(x, y) = <x, y> / (||x|| ||y||)``, the cosine of the angle between ``x`` and ``y``.
    It does not depend on the length of the vectors. If one of them is the zero vector,
    the value is 0 (as in scikit-learn).

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        backend (str): Array library to use: ``"numpy"`` (default), ``"jax"`` or ``"torch"``.

    Returns:
        The kernel value, as an array of the selected backend, in ``[-1, 1]``. Leading batch dimensions are broadcast, so passing
        arrays of shape ``(..., n_features)`` returns shape ``(...)``.

    Raises:
        ValueError: If ``backend`` is not supported.
        ImportError: If the backend library is not installed.

    Example:
        >>> import numpy as np
        >>> from qcml.kernels import cosine_kernel
        >>> round(float(cosine_kernel(np.array([1.0, 0.0]), np.array([1.0, 1.0]))), 4)
        0.7071
    """
    return get_backend(backend).cosine_kernel(x1, x2)
