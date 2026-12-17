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

"""Array backends for the state-vector simulator.

The simulator only needs a handful of array operations. Each backend wraps one
array library behind the same small interface (:class:`ArrayBackend`), and the
library is imported only when that backend is first used.

The default backend is NumPy. It can be changed globally with
:func:`set_backend` or the ``QCML_SIMULATOR_BACKEND`` environment variable, or
per simulator with ``QuantumSimulator(..., backend="jax")``.
"""

from __future__ import annotations

import os
from typing import Any

SUPPORTED_BACKENDS: tuple[str, ...] = ("numpy", "jax", "torch")

_current_backend = os.environ.get(
    "QCML_SIMULATOR_BACKEND", os.environ.get("SIMULATOR_BACKEND", "numpy")
)


class ArrayBackend:
    """Minimal array interface used by the simulator.

    Attributes:
        name: Backend name (``"numpy"``, ``"jax"`` or ``"torch"``).
        xp: The underlying array module (``numpy``, ``jax.numpy`` or ``torch``).
        complex_dtype: Complex dtype used for states and gates.
    """

    name: str
    xp: Any
    complex_dtype: Any

    def asarray(self, value):
        """Convert ``value`` to a complex array of this backend."""
        raise NotImplementedError

    def tensordot(self, a, b, axes):
        """Contract ``a`` and ``b`` over the given pairs of axes."""
        return self.xp.tensordot(a, b, axes=axes)

    def moveaxis(self, a, source, destination):
        """Move axes of ``a`` to new positions."""
        return self.xp.moveaxis(a, source, destination)

    def reshape(self, a, shape):
        """Reshape ``a`` without copying when possible."""
        return self.xp.reshape(a, shape)

    def probabilities(self, state):
        """Return ``|amplitude|^2`` for every basis state as a real array."""
        return self.xp.abs(state) ** 2

    def sample(self, probabilities, num_shots: int, seed: int | None):
        """Draw ``num_shots`` basis-state indices from ``probabilities``."""
        raise NotImplementedError


class NumpyBackend(ArrayBackend):
    def __init__(self) -> None:
        import numpy as np

        self.name = "numpy"
        self.xp = np
        self.complex_dtype = np.complex128
        self._rng = None

    def asarray(self, value):
        return self.xp.asarray(value, dtype=self.complex_dtype)

    def sample(self, probabilities, num_shots, seed):
        np = self.xp
        if seed is not None or self._rng is None:
            self._rng = np.random.default_rng(seed)
        p = np.asarray(probabilities, dtype=np.float64)
        return self._rng.choice(p.shape[0], size=num_shots, p=p / p.sum())


class JaxBackend(ArrayBackend):
    def __init__(self) -> None:
        import jax
        import jax.numpy as jnp

        self.name = "jax"
        self.xp = jnp
        self._jax = jax
        self.complex_dtype = (
            jnp.complex128 if jax.config.read("jax_enable_x64") else jnp.complex64
        )
        self._key = None

    def asarray(self, value):
        return self.xp.asarray(value, dtype=self.complex_dtype)

    def sample(self, probabilities, num_shots, seed):
        random = self._jax.random
        if seed is not None or self._key is None:
            self._key = random.PRNGKey(0 if seed is None else seed)
        self._key, subkey = random.split(self._key)
        p = probabilities / probabilities.sum()
        return random.choice(subkey, p.shape[0], shape=(num_shots,), p=p)


class TorchBackend(ArrayBackend):
    def __init__(self) -> None:
        import torch

        self.name = "torch"
        self.xp = torch
        self.complex_dtype = torch.complex128
        self._generator = None

    def asarray(self, value):
        torch = self.xp
        if isinstance(value, torch.Tensor):
            return value.to(self.complex_dtype)
        return torch.as_tensor(value, dtype=self.complex_dtype)

    def tensordot(self, a, b, axes):
        return self.xp.tensordot(a, b, dims=axes)

    def moveaxis(self, a, source, destination):
        return self.xp.movedim(a, source, destination)

    def sample(self, probabilities, num_shots, seed):
        torch = self.xp
        if seed is not None or self._generator is None:
            self._generator = torch.Generator()
            if seed is not None:
                self._generator.manual_seed(seed)
        return torch.multinomial(
            probabilities, num_shots, replacement=True, generator=self._generator
        )


_BACKEND_CLASSES = {"numpy": NumpyBackend, "jax": JaxBackend, "torch": TorchBackend}


def _validate(name: str) -> None:
    if name not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unsupported simulator backend {name!r}. "
            f"Expected one of {SUPPORTED_BACKENDS}."
        )


def get_backend(name: str | None = None) -> ArrayBackend:
    """Create the array backend ``name`` (or the current default).

    Raises:
        ValueError: If ``name`` is not a supported backend.
        ImportError: If the backend library is not installed.
    """
    name = _current_backend if name is None else name
    _validate(name)
    try:
        return _BACKEND_CLASSES[name]()
    except ImportError as exc:
        hint = 'pip install "qcml[torch]"' if name == "torch" else f"pip install {name}"
        raise ImportError(
            f"The {name!r} simulator backend needs a package that is not installed. "
            f"Install it with: {hint}"
        ) from exc


def set_backend(name: str) -> None:
    """Set the default backend for simulators created after this call.

    Args:
        name: ``"numpy"``, ``"jax"`` or ``"torch"``.

    Raises:
        ValueError: If ``name`` is not a supported backend.
    """
    global _current_backend
    _validate(name)
    _current_backend = name


def current_backend() -> str:
    """Return the name of the default simulator backend."""
    return _current_backend
