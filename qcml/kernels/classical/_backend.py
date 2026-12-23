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

"""Lazy loading of the array backends used by the classical kernels.

Each backend lives in its own sub-package (``numpy``, ``jax``, ``torch``) and is
only imported the first time it is requested. This keeps ``import qcml.kernels``
fast and means that optional libraries such as PyTorch are not required unless
they are actually used.
"""

from __future__ import annotations

import importlib
import numbers
from types import ModuleType

SUPPORTED_BACKENDS: tuple[str, ...] = ("numpy", "jax", "torch")

_INSTALL_HINT = {
    "numpy": "pip install numpy",
    "jax": "pip install jax",
    "torch": 'pip install "qcml[torch]"',
}


def get_backend(name: str) -> ModuleType:
    """Return the kernel module for ``name``, importing it on first use.

    Args:
        name: One of ``"numpy"``, ``"jax"`` or ``"torch"``.

    Returns:
        The sub-package that implements every classical kernel for that backend.

    Raises:
        ValueError: If ``name`` is not a supported backend.
        ImportError: If the backend library is not installed.
    """
    if name not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unknown backend {name!r}. Expected one of {SUPPORTED_BACKENDS}."
        )
    try:
        return importlib.import_module(f"qcml.kernels.classical.{name}")
    except ImportError as exc:
        raise ImportError(
            f"The {name!r} backend is not available because a required package is "
            f"missing. Install it with: {_INSTALL_HINT[name]}"
        ) from exc


def is_number(value) -> bool:
    """One number (also a zero-dimensional array or tensor), not one per feature."""
    return isinstance(value, numbers.Number) or getattr(value, "ndim", None) == 0
