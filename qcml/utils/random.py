# Copyright 2026 Albert Nieto
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http:#www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The random numbers of ``jax.random``, without JAX.

Models drew their start values and batches from ``jax.random``. With the same numbers
from here, a model that trains without JAX gives the results it gave before.

A key is an array of two 32-bit numbers. Threefry (Salmon et al., "Parallel random
numbers: as easy as 1, 2, 3", SC 2011) turns a key and a counter into random bits, so
the numbers of one key are the results for the counters 0, 1, 2, ... The way from bits
to numbers follows JAX 0.10 with 64-bit numbers switched on.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import erfinv

from qcml import _native

__all__ = ["bits", "key", "normal", "permutation", "randint", "split", "uniform"]


def _threefry(key: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Two 32-bit words for each of the counters ``0`` to ``count - 1``."""
    words = _native.threefry(int(key[0]), int(key[1]), count)
    return words[:, 0], words[:, 1]


def key(seed: int) -> np.ndarray:
    """The key of a whole number of at least 0, as ``jax.random.PRNGKey(seed)``."""
    return np.array([seed >> 32, seed & 0xFFFFFFFF], dtype=np.uint32)


def split(key: np.ndarray, count: int = 2) -> np.ndarray:
    """``count`` new keys, one per row, as ``jax.random.split``."""
    return np.stack(_threefry(key, count), axis=1)


def bits(key: np.ndarray, shape: tuple = ()) -> np.ndarray:
    """64 random bits per entry, as ``jax.random.bits``."""
    high, low = _threefry(key, math.prod(shape))
    joined = (high.astype(np.uint64) << np.uint64(32)) | low
    return joined.reshape(shape)


def uniform(
    key: np.ndarray, shape: tuple = (), low: float = 0.0, high: float = 1.0
) -> np.ndarray:
    """Numbers between ``low`` and ``high``, as ``jax.random.uniform``."""
    # 52 random bits behind the exponent of 1 are a number from 1 up to 2
    mantissa = (bits(key, shape) >> np.uint64(12)) | np.uint64(0x3FF << 52)
    return np.maximum(low, (mantissa.view(np.float64) - 1.0) * (high - low) + low)


def normal(key: np.ndarray, shape: tuple = ()) -> np.ndarray:
    """Numbers with mean 0 and variance 1, as ``jax.random.normal``."""
    return np.sqrt(2) * erfinv(uniform(key, shape, np.nextafter(-1.0, 0.0), 1.0))


def randint(key: np.ndarray, shape: tuple, low: int, high: int) -> np.ndarray:
    """Whole numbers from ``low`` up to ``high - 1``, as ``jax.random.randint``.

    ``jax.random.choice(key, n, shape)`` gives the same as ``randint(key, shape, 0, n)``.
    """
    # The remainder of a 128-bit number, so that every result is (almost) equally likely
    span = np.uint64(max(high - low, 1))
    first, second = (bits(k, shape) for k in split(key))
    above = np.uint64(2**64 % int(span))
    offset = ((first % span) * above + second % span) % span
    return low + offset.astype(np.int64)


def permutation(key: np.ndarray, count: int) -> np.ndarray:
    """The numbers from 0 to ``count - 1`` in random order, as
    ``jax.random.permutation``.

    Its first ``n`` numbers are ``jax.random.choice(key, count, (n,), replace=False)``.
    """
    order = np.arange(count)
    # sorted by random 32-bit numbers, often enough that equal ones do not matter
    for _ in range(math.ceil(3 * math.log(max(1, count)) / math.log(2**32 - 1))):
        key, other = split(key)
        first, second = _threefry(other, count)
        order = order[np.argsort(first ^ second, kind="stable")]
    return order
