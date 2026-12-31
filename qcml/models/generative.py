# Copyright 2024 Xanadu Quantum Technologies Inc.
# Modified by Albert Nieto
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

r"""Generative models: learn what the data looks like, then make new samples.

Both models are **energy-based**: they give every bit string :math:`v` an energy
:math:`E(v)` and a probability :math:`p(v) = e^{-E(v)}/Z`, where :math:`Z` makes
the probabilities add up to 1. Training lowers the energy of strings that look
like the data. They are classical baselines for quantum generative models and
need no labels, so they are not part of the classifier list in ``qcml.models``.

Source: adapted from XanaduAI/qml-benchmarks, commit 95e5a07e8e9e75ba7e24e67fb32b030112a1309a,
``src/qml_benchmarks/models/energy_based_model.py`` and ``models/base.py``. Differs: the
network of ``DeepEBM`` and its training are written with NumPy, not flax and JAX; sampling
and exact probabilities are written anew.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.special import expit, logsumexp
from sklearn.base import BaseEstimator
from sklearn.neural_network import BernoulliRBM
from sklearn.utils.validation import check_is_fitted

from qcml.metrics import maximum_mean_discrepancy
from qcml.utils.model import descend

__all__ = ["RestrictedBoltzmannMachine", "DeepEBM"]

_MAX_EXACT_BITS = 20


def _all_bitstrings(n_bits: int) -> np.ndarray:
    """All ``2**n_bits`` bit strings, counting up with the first bit highest."""
    if n_bits > _MAX_EXACT_BITS:
        raise ValueError(
            f"Exact probabilities need all 2**{n_bits} bit strings; the limit is "
            f"{_MAX_EXACT_BITS} bits. Use sample() instead."
        )
    return np.array(list(itertools.product([0, 1], repeat=n_bits)), dtype=int)


def _initial_bits(rng, n_samples: int, n_bits: int) -> np.ndarray:
    return rng.integers(0, 2, size=(n_samples, n_bits))


class RestrictedBoltzmannMachine(BernoulliRBM):
    r"""scikit-learn's ``BernoulliRBM`` with sampling and exact probabilities.

    Visible bits :math:`v` and hidden bits :math:`h` have the energy
    :math:`E(v, h) = -h^\top W v - b^\top v - c^\top h`. Training is
    (persistent) contrastive divergence, as in scikit-learn.

    Args:
        n_components: Number of hidden bits.
        learning_rate: Learning rate.
        batch_size: Examples per update.
        n_iter: Passes over the data.
        verbose: Verbosity.
        random_state: Seed for training and, by default, sampling.
        score_fn: What :meth:`score` returns (higher is better):
            ``"pseudolikelihood"`` or ``"mmd"``, minus the
            :func:`~qcml.metrics.maximum_mean_discrepancy` between ``X`` and
            samples of the model.
        mmd_sigma: Kernel width of the MMD score (a number or a list).
        mmd_samples: Samples drawn for the MMD score.
        mmd_steps: Gibbs steps of those samples.
    """

    def __init__(
        self,
        n_components=256,
        *,
        learning_rate=0.0001,
        batch_size=10,
        n_iter=10,
        verbose=0,
        random_state=42,
        score_fn="pseudolikelihood",
        mmd_sigma=1.0,
        mmd_samples=1000,
        mmd_steps=1000,
    ):
        super().__init__(
            n_components=n_components,
            learning_rate=learning_rate,
            batch_size=batch_size,
            n_iter=n_iter,
            verbose=verbose,
            random_state=random_state,
        )
        self.score_fn = score_fn
        self.mmd_sigma = mmd_sigma
        self.mmd_samples = mmd_samples
        self.mmd_steps = mmd_steps

    def fit(self, X, y=None):
        """Train on ``X`` of shape ``(n_samples, n_bits)`` with values in [0, 1]."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.min() < 0 or X.max() > 1:
            raise ValueError("X must be 2D with values between 0 and 1.")
        super().fit(X)
        return self

    def sample(self, num_samples: int, num_steps: int = 1000, random_state=None):
        """Draw bit strings by Gibbs sampling from random starting points.

        Args:
            num_samples: Number of independent chains.
            num_steps: Gibbs steps per chain. Too few gives samples that still
                look random.
            random_state: Seed. ``None`` uses the model's ``random_state``.

        Returns:
            ndarray: Bits of shape ``(num_samples, n_bits)``.
        """
        check_is_fitted(self)
        seed = self.random_state if random_state is None else random_state
        rng = np.random.default_rng(seed)
        W, b, c = self.components_, self.intercept_visible_, self.intercept_hidden_
        v = _initial_bits(rng, num_samples, W.shape[1])
        for _ in range(num_steps):
            p_h = expit(v @ W.T + c)
            h = rng.random(p_h.shape) < p_h
            p_v = expit(h @ W + b)
            v = (rng.random(p_v.shape) < p_v).astype(int)
        return v

    def probabilities(self) -> np.ndarray:
        r"""The exact probability of every bit string (at most 20 bits).

        The hidden bits are summed out in closed form:
        :math:`p(v) \propto e^{b^\top v} \prod_j (1 + e^{c_j + W_j v})`.

        Returns:
            ndarray: Length ``2**n_bits``; the first bit is the highest.
        """
        check_is_fitted(self)
        v = _all_bitstrings(self.components_.shape[1])
        log_p = v @ self.intercept_visible_ + np.logaddexp(
            0, v @ self.components_.T + self.intercept_hidden_
        ).sum(axis=1)
        return np.exp(log_p - logsumexp(log_p))

    def score(self, X, y=None) -> float:
        """Higher is better; see ``score_fn``."""
        if self.score_fn == "pseudolikelihood":
            return float(np.mean(self.score_samples(X)))
        if self.score_fn == "mmd":
            samples = self.sample(self.mmd_samples, self.mmd_steps)
            return -maximum_mean_discrepancy(X, samples, self.mmd_sigma)
        raise ValueError(
            f"score_fn must be 'pseudolikelihood' or 'mmd', got {self.score_fn!r}."
        )


def _start_weights(rng, widths: tuple[int, ...]) -> dict:
    """Random weights with variance 1/inputs, and offsets of zero."""
    params = {}
    for layer, (inputs, outputs) in enumerate(itertools.pairwise(widths)):
        params[f"weights_{layer}"] = rng.normal(size=(inputs, outputs)) / inputs**0.5
        params[f"offsets_{layer}"] = np.zeros(outputs)
    return params


def _layers(params: dict, X) -> list[np.ndarray]:
    """What goes into each layer of the network, and last the energies."""
    values = [np.asarray(X, dtype=float)]
    last = len(params) // 2 - 1
    for layer in range(last + 1):
        out = values[-1] @ params[f"weights_{layer}"] + params[f"offsets_{layer}"]
        values.append(out[:, 0] if layer == last else np.tanh(out))
    return values


def _slopes(params: dict, values: list[np.ndarray], weigh: np.ndarray) -> dict:
    """The slopes of ``weigh @ energies`` for each parameter, last layer first."""
    slopes = {}
    back = weigh[:, None]
    for layer in reversed(range(len(params) // 2)):
        into = values[layer]
        slopes[f"weights_{layer}"] = into.T @ back
        slopes[f"offsets_{layer}"] = back.sum(axis=0)
        if layer:  # the slope of tanh is 1 - tanh**2
            back = (back @ params[f"weights_{layer}"].T) * (1 - into**2)
    return slopes


class DeepEBM(BaseEstimator):
    r"""Energy-based model whose energy is a small neural network.

    Trained with *contrastive divergence* (CD-k): start a chain at each training
    example, make ``cdiv_steps`` Metropolis moves (flip one random bit, keep the
    flip with probability :math:`\min(1, e^{E_\text{old} - E_\text{new}})`), and
    lower the energy of the data relative to where the chains ended.

    Args:
        hidden_layers: Width of each hidden layer.
        learning_rate: Adam learning rate.
        batch_size: Examples per step.
        max_steps: Number of training steps.
        cdiv_steps: Metropolis moves per chain during training.
        convergence_interval: ``None`` runs exactly ``max_steps``. A number
            stops early when the loss is flat over that many steps.
        max_vmap: Chunk size to save memory; divides ``batch_size``.
        jit: Has no effect; it stays so that older code works.
        random_state: Seed.
        mmd_sigma: Kernel width of :meth:`score` (a number or a list).
        mmd_samples: Samples drawn for :meth:`score`.
        mmd_steps: Metropolis moves of those samples.

    Attributes:
        params_: The weights and offsets of each layer of the network.
        loss_history_: Contrastive-divergence loss per step, scaled to [-1, 1].
            It is not a likelihood and need not go down.
    """

    def __init__(
        self,
        hidden_layers=(8, 4),
        learning_rate=0.001,
        batch_size=32,
        max_steps=10000,
        cdiv_steps=1,
        convergence_interval=None,
        max_vmap=None,
        jit=True,
        random_state=42,
        mmd_sigma=1.0,
        mmd_samples=1000,
        mmd_steps=1000,
    ):
        self.hidden_layers = hidden_layers
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_steps = max_steps
        self.cdiv_steps = cdiv_steps
        self.convergence_interval = convergence_interval
        self.max_vmap = max_vmap
        self.jit = jit
        self.random_state = random_state
        self.mmd_sigma = mmd_sigma
        self.mmd_samples = mmd_samples
        self.mmd_steps = mmd_steps

    def energy(self, X, params=None) -> np.ndarray:
        """The energy of each row of ``X`` (lower means more likely)."""
        if params is None:
            check_is_fitted(self, "params_")
            params = self.params_
        return _layers(params, X)[-1]

    def _chains(self, params, x, moves) -> np.ndarray:
        """Run one Metropolis chain per row of ``x`` and return where they end.

        Each move is, for every chain, the bit to flip and a random number in [0, 1).
        """
        x = np.array(x)
        rows = np.arange(len(x))
        energy = self.energy(x, params)
        for flip, chance in moves:
            flipped = x.copy()
            flipped[rows, flip] ^= 1
            new = self.energy(flipped, params)
            accept = chance < np.exp(np.minimum(energy - new, 0))
            x[accept] = flipped[accept]
            energy = np.where(accept, new, energy)
        return x

    def fit(self, X, y=None):
        """Train on bit strings ``X`` of shape ``(n_samples, n_bits)``.

        Raises:
            ValueError: If ``X`` is not a 2D array of zeros and ones.
        """
        X = np.asarray(X)
        if X.ndim != 2 or not np.isin(X, [0, 1]).all():
            raise ValueError("X must be a 2D array of zeros and ones.")
        X = X.astype(int)
        self.rng_ = np.random.default_rng(self.random_state)
        n_bits = self.n_features_in_ = X.shape[1]
        self.params_ = _start_weights(self.rng_, (n_bits, *self.hidden_layers, 1))

        def batch(X, y, rng, batch_size):
            size = (batch_size, self.cdiv_steps)
            rows = rng.integers(len(X), size=batch_size)
            return X[rows], rng.integers(n_bits, size=size), rng.random(size)

        def value_and_grad(params, x, flips, chances):
            ends = self._chains(params, x, zip(flips.T, chances.T, strict=True))
            weigh = np.repeat([1 / len(x), -1 / len(x)], len(x))
            values = _layers(params, np.concatenate([x, ends]))
            return weigh @ values[-1], _slopes(params, values, weigh)

        self.params_ = descend(
            self,
            value_and_grad,
            X,
            None,
            lambda: self.rng_,
            convergence_interval=self.convergence_interval,
            batch_fn=batch,
        )
        return self

    def sample(self, num_samples: int, num_steps: int = 1000, random_state=None):
        """Draw bit strings with Metropolis chains from random starting points.

        Args:
            num_samples: Number of independent chains.
            num_steps: Moves per chain; each flips at most one bit.
            random_state: Seed. ``None`` uses the model's ``random_state``.

        Returns:
            ndarray: Bits of shape ``(num_samples, n_bits)``.
        """
        check_is_fitted(self, "params_")
        seed = self.random_state if random_state is None else random_state
        rng = np.random.default_rng(seed)
        n_bits = self.n_features_in_
        moves = (
            (rng.integers(n_bits, size=num_samples), rng.random(num_samples))
            for _ in range(num_steps)
        )
        return self._chains(
            self.params_, _initial_bits(rng, num_samples, n_bits), moves
        )

    def probabilities(self) -> np.ndarray:
        """The exact probability of every bit string (at most 20 bits).

        Returns:
            ndarray: Length ``2**n_bits``; the first bit is the highest.
        """
        check_is_fitted(self, "params_")
        energies = self.energy(_all_bitstrings(self.n_features_in_))
        return np.exp(-energies - logsumexp(-energies))

    def score(self, X, y=None) -> float:
        """Minus the maximum mean discrepancy to samples of the model."""
        samples = self.sample(self.mmd_samples, self.mmd_steps)
        return -maximum_mean_discrepancy(X, samples, self.mmd_sigma)
