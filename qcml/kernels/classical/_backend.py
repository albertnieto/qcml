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

import functools
import importlib
import inspect
import numbers
from collections.abc import Callable
from types import ModuleType

import numpy as np

from qcml._validation import check_finite, check_kernel_inputs

SUPPORTED_BACKENDS: tuple[str, ...] = ("numpy", "jax", "torch")

_INSTALL_HINT = {
    "numpy": "pip install numpy",
    "jax": 'pip install "qcml[jax]"',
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


def _as_tensors(x1, x2):
    """``x1`` and ``x2`` as PyTorch tensors; tensors are returned unchanged."""
    try:
        import torch
    except ImportError:
        return x1, x2  # get_backend reports the missing library
    given = [x for x in (x1, x2) if isinstance(x, torch.Tensor)]
    if len(given) == 2 and all(x.is_floating_point() or x.is_complex() for x in given):
        return x1, x2
    device = given[0].device if given else None
    x1, x2 = (
        x
        if isinstance(x, torch.Tensor)
        else torch.as_tensor(np.array(x), device=device)
        for x in (x1, x2)
    )
    dtype = torch.promote_types(x1.dtype, x2.dtype)
    if not dtype.is_floating_point:
        dtype = torch.float64
    return x1.to(dtype), x2.to(dtype)


def _as_float(x, backend: str):
    """``x`` in floating point if it holds integers or booleans, else unchanged.

    Integer arithmetic wraps around (``uint8``: ``255 + 1 == 0``), which gives wrong
    kernel values. Torch inputs are converted by ``_as_tensors``.
    """
    array = x if hasattr(x, "dtype") and not hasattr(x, "iloc") else np.asarray(x)
    if getattr(array.dtype, "kind", None) not in ("i", "u", "b"):
        return x
    if backend == "jax":
        try:
            import jax.numpy as jnp
        except ImportError:
            return x  # get_backend reports the missing library
        return jnp.asarray(array).astype(jnp.result_type(float))
    return np.asarray(array, dtype=np.float64)


def _is_negative(value) -> bool:
    """Whether ``value`` is one negative number. Traced JAX values are not checked."""
    if value is None or getattr(value, "ndim", 0) != 0:
        return False
    try:
        return bool(value < 0)
    except TypeError:  # a value traced by jax.jit or jax.grad
        return False


_BLOCK = 100  # rows of each input that are compared at once


def _join(blocks: list, axis: int, backend: str):
    if backend == "torch":
        import torch

        return torch.cat(blocks, dim=axis)
    if backend == "jax":
        import jax.numpy as jnp

        return jnp.concatenate(blocks, axis=axis)
    return np.concatenate(blocks, axis=axis)


def _gram(kernel: Callable, arguments: dict, backend: str):
    """``K[i, j] = k(x1[i], x2[j])``, computed block by block to bound memory."""
    x1, x2 = arguments["x1"], arguments["x2"]
    if x1.shape[1] != x2.shape[1]:
        raise ValueError(
            "The two inputs have different numbers of features: "
            f"{x1.shape[1]} and {x2.shape[1]}."
        )
    rows = []
    for i in range(0, max(x1.shape[0], 1), _BLOCK):
        columns = [
            kernel(
                **{
                    **arguments,
                    "x1": x1[i : i + _BLOCK, None, :],
                    "x2": x2[None, j : j + _BLOCK, :],
                }
            )
            for j in range(0, max(x2.shape[0], 1), _BLOCK)
        ]
        rows.append(_join(columns, 1, backend))
    return _join(rows, 0, backend)


def check_inputs(kernel: Callable) -> Callable:
    """Check and convert the arguments of a kernel before it reaches a backend.

    Two matrices give the Gram matrix ``K[i, j] = k(x1[i], x2[j])``, which is
    what scikit-learn expects from ``SVC(kernel=...)``; two vectors give one
    number; a vector and a matrix give one value per row. More than two
    dimensions are refused, except while qcml builds a table. With ``backend="torch"``, inputs that
    are not tensors are converted. A negative ``gamma`` is rejected, because the
    result is then not a kernel.
    """
    signature = inspect.signature(kernel)

    @functools.wraps(kernel)
    def wrapper(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = bound.arguments
        backend = arguments["backend"]
        x1, x2 = arguments["x1"], arguments["x2"]
        if backend == "torch":
            x1, x2 = _as_tensors(x1, x2)
        else:
            x1, x2 = _as_float(x1, backend), _as_float(x2, backend)
        arguments["x1"], arguments["x2"] = x1, x2
        if _is_negative(arguments.get("gamma")):
            raise ValueError(f"gamma must be non-negative, got {arguments['gamma']}.")
        check_kernel_inputs(x1, x2)
        if np.ndim(x1) == 2 and np.ndim(x2) == 2:
            # lists and data frames cannot be sliced like arrays
            for key in ("x1", "x2"):
                value = arguments[key]
                if not hasattr(value, "ndim") or hasattr(value, "iloc"):
                    arguments[key] = np.asarray(value)
            result = _gram(kernel, arguments, backend)
        else:
            result = kernel(*bound.args, **bound.kwargs)
        check_finite("the kernel value (are the inputs very large?)", result)
        return result

    return wrapper
