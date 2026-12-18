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


"""Tests for the synthetic dataset generators in ``qcml.data``."""

from __future__ import annotations

import numpy as np
import pytest

from qcml.data import (
    generate_bars_and_stripes,
    generate_hidden_manifold_model,
    generate_hyperplanes_parity,
    generate_linearly_separable,
    generate_two_curves,
)

GENERATORS = {
    "two_curves": (generate_two_curves, (20, 3, 3, 0.1, 0.01)),
    "hidden_manifold": (generate_hidden_manifold_model, (20, 4, 3)),
    "hyperplanes": (generate_hyperplanes_parity, (20, 4, 2, 3)),
    "linearly_separable": (generate_linearly_separable, (20, 3, 0.1)),
    "bars_and_stripes": (generate_bars_and_stripes, (20, 4, 4, 0.1)),
}


@pytest.mark.parametrize("name", GENERATORS)
def test_generators_return_arrays_with_labels_minus_one_and_one(name):
    func, args = GENERATORS[name]
    X, y = func(*args, random_state=0)
    assert isinstance(X, np.ndarray)
    assert isinstance(y, np.ndarray)
    assert len(X) == len(y) == 20
    assert set(np.unique(y).tolist()) <= {-1, 1}


@pytest.mark.parametrize("name", GENERATORS)
def test_random_state_makes_generators_reproducible(name):
    func, args = GENERATORS[name]
    X1, y1 = func(*args, random_state=1)
    X2, y2 = func(*args, random_state=1)
    X3, _ = func(*args, random_state=2)
    np.testing.assert_array_equal(X1, X2)
    np.testing.assert_array_equal(y1, y2)
    assert not np.array_equal(X1, X3)


@pytest.mark.parametrize("name", GENERATORS)
def test_without_random_state_the_global_seed_is_used(name):
    func, args = GENERATORS[name]
    np.random.seed(7)
    X1, _ = func(*args)
    np.random.seed(7)
    X2, _ = func(*args)
    np.testing.assert_array_equal(X1, X2)


@pytest.mark.parametrize("name", ["two_curves", "hidden_manifold", "hyperplanes"])
def test_balanced_generators_have_equal_classes(name):
    func, args = GENERATORS[name]
    _, y = func(*args, random_state=0)
    assert (y == 1).sum() == (y == -1).sum() == 10


def test_linearly_separable_respects_the_margin():
    X, y = generate_linearly_separable(200, 4, margin=0.3, random_state=0)
    projection = X.sum(axis=1)
    assert np.all(np.abs(projection) > 0.3)
    np.testing.assert_array_equal(y, np.where(projection > 0, -1, 1))


def test_impossible_requests_raise_value_error():
    with pytest.raises(ValueError, match="even"):
        generate_hidden_manifold_model(21, 4, 3)
    with pytest.raises(ValueError, match="margin"):
        generate_linearly_separable(50, 2, margin=1.9, random_state=0)
