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
"""The same random numbers as JAX, without JAX."""

import jax
import numpy as np
import pytest

from qcml.utils import random

SEEDS = [0, 42, 999_999, 2**32 + 7]


@pytest.fixture(autouse=True)
def _numbers_of_64_bits():
    with jax.enable_x64(True):
        yield


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("shape", [(), (1,), (3, 4, 3), (1000,), (0,)])
def test_same_numbers_as_jax(seed, shape):
    ours, theirs = random.key(seed), jax.random.PRNGKey(seed)
    np.testing.assert_array_equal(ours, theirs)
    np.testing.assert_array_equal(random.split(ours, 5), jax.random.split(theirs, 5))
    np.testing.assert_array_equal(
        random.uniform(ours, shape), jax.random.uniform(theirs, shape)
    )
    np.testing.assert_allclose(  # JAX rounds the product and the sum together
        random.uniform(ours, shape, -2.0, 5.0),
        jax.random.uniform(theirs, shape, minval=-2.0, maxval=5.0),
        rtol=0,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        random.normal(ours, shape), jax.random.normal(theirs, shape), atol=1e-13
    )
    assert random.uniform(ours, shape).shape == shape


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize(("low", "high"), [(0, 1), (0, 37), (-5, 100_003), (3, 3)])
def test_same_whole_numbers_as_jax(seed, low, high):
    ours, theirs = random.key(seed), jax.random.PRNGKey(seed)
    np.testing.assert_array_equal(
        random.randint(ours, (50, 2), low, high),
        jax.random.randint(theirs, (50, 2), low, high),
    )
    if low == 0:
        np.testing.assert_array_equal(
            random.randint(ours, (32,), 0, high),
            jax.random.choice(theirs, high, (32,)),
        )


@pytest.mark.parametrize("count", [1, 2, 7, 3000])
def test_permutation(count):
    ours = random.permutation(random.key(5), count)
    key = jax.random.PRNGKey(5)
    np.testing.assert_array_equal(ours, jax.random.permutation(key, count))
    some = jax.random.choice(key, count, (count // 2,), replace=False)
    np.testing.assert_array_equal(ours[: count // 2], some)
