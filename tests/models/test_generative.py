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
"""Energy-based generative models."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone

from qcml.metrics import maximum_mean_discrepancy
from qcml.models.generative import (
    DeepEBM,
    RestrictedBoltzmannMachine,
    _layers,
    _slopes,
    _start_weights,
)

PATTERNS = np.array([[1, 1, 0, 0], [0, 0, 1, 1]])


def _data(n=200):
    return PATTERNS[np.random.default_rng(0).integers(0, 2, n)]


def _mass_on_patterns(model):
    return model.probabilities()[[0b1100, 0b0011]].sum()


def _rbm():
    return RestrictedBoltzmannMachine(4, learning_rate=0.1, n_iter=100)


def _ebm(**kwargs):
    return DeepEBM(max_steps=300, learning_rate=0.02, **kwargs)


def test_mmd_matches_the_double_loop_formula(rng):
    X, Y = rng.normal(size=(6, 3)), rng.normal(1, 1, size=(5, 3))

    def k(a, b, s):
        return np.exp(-((a - b) ** 2).sum() / (2 * s**2))

    def value(s):
        xx = np.mean([k(X[i], X[j], s) for i in range(6) for j in range(6) if i != j])
        yy = np.mean([k(Y[i], Y[j], s) for i in range(5) for j in range(5) if i != j])
        xy = np.mean([k(a, b, s) for a in X for b in Y])
        return xx + yy - 2 * xy

    assert maximum_mean_discrepancy(X, Y, 0.7) == pytest.approx(value(0.7))
    assert maximum_mean_discrepancy(X, Y, [0.7, 2]) == pytest.approx(
        (value(0.7) + value(2)) / 2
    )
    with pytest.raises(ValueError, match="at least two"):
        maximum_mean_discrepancy(X[:1], Y)
    with pytest.raises(ValueError, match="positive"):
        maximum_mean_discrepancy(X, Y, 0)


def test_rbm_probabilities_match_summing_over_hidden_bits():
    model = RestrictedBoltzmannMachine(3, learning_rate=0.1, n_iter=5).fit(_data())
    W, b, c = model.components_, model.intercept_visible_, model.intercept_hidden_
    bits = [np.array(list(np.binary_repr(i, 4)), dtype=int) for i in range(16)]
    hidden = [np.array(list(np.binary_repr(i, 3)), dtype=int) for i in range(8)]
    weights = np.array(
        [sum(np.exp(h @ W @ v + b @ v + c @ h) for h in hidden) for v in bits]
    )
    np.testing.assert_allclose(model.probabilities(), weights / weights.sum())


@pytest.mark.parametrize("make", [_rbm, _ebm])
def test_learns_two_patterns(make):
    model = make()
    assert model.fit(_data()) is model
    assert model.probabilities().sum() == pytest.approx(1)
    # an untrained model puts 2/16 on the two patterns
    assert _mass_on_patterns(model) > 0.5
    clone(model).get_params()


def _check_samples(model, num_steps, expected):
    samples = model.sample(4000, num_steps=num_steps)
    assert samples.shape == (4000, 4)
    assert set(np.unique(samples)) <= {0, 1}
    frequency = np.bincount(samples @ [8, 4, 2, 1], minlength=16) / 4000
    assert 0.5 * np.abs(frequency - expected).sum() < 0.05
    np.testing.assert_array_equal(samples, model.sample(4000, num_steps=num_steps))


def test_rbm_samples_follow_the_exact_probabilities():
    # a briefly trained model: its chains can still move between all states
    model = RestrictedBoltzmannMachine(4, learning_rate=0.1, n_iter=10).fit(_data())
    assert model.probabilities().std() > 0.02  # far from uniform
    _check_samples(model, 300, model.probabilities())


@pytest.mark.parametrize("num_steps", [1, 10, 300])
def test_ebm_samples_follow_the_exact_metropolis_chain(num_steps):
    model = DeepEBM(max_steps=100, learning_rate=0.02).fit(_data())
    p = model.probabilities()
    # the probability to go from one bit string to another in one move
    move = np.zeros((16, 16))
    for old in range(16):
        for new in (old ^ 1, old ^ 2, old ^ 4, old ^ 8):
            move[old, new] = min(1, p[new] / p[old]) / 4
        move[old, old] = 1 - move[old].sum()
    np.testing.assert_allclose(p @ move, p)  # where the chains end after many moves
    start = np.full(16, 1 / 16)
    _check_samples(model, num_steps, start @ np.linalg.matrix_power(move, num_steps))


def test_scores_prefer_the_training_patterns():
    for model in (
        _ebm(mmd_samples=100, mmd_steps=100),
        _rbm().set_params(score_fn="mmd", mmd_samples=100, mmd_steps=100),
    ):
        model.fit(_data())
        other = np.array([[1, 0, 1, 0], [0, 1, 0, 1]] * 20)
        assert model.score(_data(40)) > model.score(other)
    assert np.isfinite(_rbm().fit(_data()).score(_data(20)))


def test_deep_ebm_training_is_reproducible_and_chunking_changes_nothing():
    a, b, c = _ebm(), _ebm(), _ebm(max_vmap=8)
    for model in (a, b, c):
        model.set_params(max_steps=20).fit(_data())
    np.testing.assert_array_equal(a.probabilities(), b.probabilities())
    np.testing.assert_allclose(a.probabilities(), c.probabilities(), atol=1e-5)
    assert len(a.loss_history_) == 20


def test_deep_ebm_slopes_match_finite_differences(rng):
    params = _start_weights(rng, (4, 5, 3, 1))
    X, weigh = rng.integers(0, 2, size=(6, 4)), rng.normal(size=6)
    slopes = _slopes(params, _layers(params, X), weigh)
    assert slopes.keys() == params.keys()
    for name, values in params.items():
        for place in np.ndindex(values.shape):
            step = np.zeros_like(values)
            step[place] = 1e-6
            high, low = (
                weigh @ _layers({**params, name: values + sign * step}, X)[-1]
                for sign in (1, -1)
            )
            assert slopes[name][place] == pytest.approx((high - low) / 2e-6, abs=1e-7)


def test_generative_input_validation():
    with pytest.raises(ValueError, match="zeros and ones"):
        DeepEBM().fit(np.full((4, 2), 0.5))
    with pytest.raises(ValueError, match="between 0 and 1"):
        RestrictedBoltzmannMachine(2).fit(np.full((4, 2), -1.0))
    with pytest.raises(ValueError, match="score_fn"):
        RestrictedBoltzmannMachine(2, score_fn="x").fit(_data()).score(_data())
    wide = RestrictedBoltzmannMachine(2, n_iter=1).fit(np.zeros((4, 21)))
    with pytest.raises(ValueError, match="limit"):
        wide.probabilities()
