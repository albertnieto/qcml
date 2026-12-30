# Copyright 2024 Xanadu Quantum Technologies Inc.
# Modified by Albert Nieto, 2024.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""QuantumBoltzmannMachine: a quantum model for scikit-learn.

Source: adapted from XanaduAI/qml-benchmarks, commit 95e5a07e8e9e75ba7e24e67fb32b030112a1309a,
``src/qml_benchmarks/models/quantum_boltzmann_machine.py``, class ``QuantumBoltzmannMachine``.
Differs: the circuit is a qcml :class:`~qcml.circuits.Circuit`, run on qcml's own simulator
or another backend (``backend``); PennyLane and JAX are used only when asked for
(``qnode_kwargs`` defaults to None).
"""

import itertools

import numpy as np
from sklearn.preprocessing import StandardScaler

from qcml.measurement import signs
from qcml.models.quantum._circuit_model import CircuitClassifier
from qcml.utils import random


def _zs(n: int, qubits) -> np.ndarray:
    """The diagonal of the product of Z on ``qubits``."""
    return signs("".join("Z" if q in qubits else "I" for q in range(n)))


class _GibbsState:
    r"""Expectation values of a diagonal observable in :math:`e^{-H/T}/Z`.

    Each row of a table has the coefficients of the terms of ``H``: Z and X of each
    qubit in turn, then ZZ of each pair.
    """

    def __init__(self, n: int, observable: np.ndarray, temperature: float) -> None:
        self.n = 2 * n  # a matrix has 4**n numbers
        self.observable, self.temperature = observable, temperature
        self.index = np.arange(2**n)
        self.flipped = [self.index ^ (1 << (n - 1 - q)) for q in range(n)]
        pairs = itertools.combinations(range(n), 2)
        self.diagonals = np.array(
            [_zs(n, q) for q in [*((q,) for q in range(n)), *pairs]]
        )
        # the columns of the terms that are diagonal
        self.columns = [*range(0, 2 * n, 2), *range(2 * n, 2 * n + n * (n - 1) // 2)]

    def _solve(self, table) -> tuple:
        """Eigenvalues of ``-H/T`` (the largest is 0), eigenvectors, ``Z`` and rho."""
        H = np.zeros((len(table), len(self.index), len(self.index)))
        H[:, self.index, self.index] = table[:, self.columns] @ self.diagonals
        for q, flipped in enumerate(self.flipped):
            H[:, self.index, flipped] = table[:, 2 * q + 1, None]
        values, vectors = np.linalg.eigh(-H / self.temperature)
        values -= values[:, -1:]
        weights = np.exp(values)
        total = weights.sum(axis=1)
        chances = np.einsum("rik,rk->ri", vectors**2, weights) / total[:, None]
        return values, vectors, total, chances @ self.observable

    def values(self, table, starts=None) -> np.ndarray:
        return self._solve(table)[3][:, None]

    def gradient(self, table, slopes, wanted=None, starts=None) -> np.ndarray:
        values, vectors, total, means = self._solve(table)
        # The derivative of exp(L) in the basis of its eigenvectors has the factors
        # (exp(a) - exp(b)) / (a - b) for the eigenvalues a and b.
        a, b = values[:, :, None], values[:, None, :]
        gap = np.abs(a - b)
        factors = -np.expm1(-gap) / np.where(gap > 0, gap, 1.0)
        factors = np.exp(np.maximum(a, b)) * np.where(gap > 0, factors, 1.0)
        back = vectors.transpose(0, 2, 1)
        inner = factors * (back @ (self.observable[:, None] * vectors))
        rho = (vectors * np.exp(values)[:, None]) @ back
        matrix = vectors @ inner @ back - means[:, None, None] * rho
        matrix *= -(slopes(means[:, None])[:, 0] / total / self.temperature)[
            :, None, None
        ]
        gradient = np.empty(table.shape)
        diagonal = matrix[:, self.index, self.index]
        gradient[:, self.columns] = diagonal @ self.diagonals.T
        for q, flipped in enumerate(self.flipped):
            gradient[:, 2 * q + 1] = matrix[:, self.index, flipped].sum(axis=1)
        return gradient


class _QubitGibbsStates:
    """The same for each qubit on its own: the means of Z."""

    n = 0

    def __init__(self, temperature: float) -> None:
        self.temperature = temperature

    def values(self, table, starts=None) -> np.ndarray:
        z, x = table[:, 0::2], table[:, 1::2]
        length = np.hypot(z, x)
        return -z * _tanh_ratio(length, self.temperature)

    def gradient(self, table, slopes, wanted=None, starts=None) -> np.ndarray:
        z, x = table[:, 0::2], table[:, 1::2]
        length = np.hypot(z, x)
        ratio = _tanh_ratio(length, self.temperature)
        slopes = slopes(-z * ratio)
        # the derivative of the ratio, divided by the length
        flat = (1 - (ratio * length) ** 2) / self.temperature - ratio
        safe = np.where(length > 1e-6, length, 1.0)
        change = np.where(length > 1e-6, flat / safe**2, 0.0)
        gradient = np.empty(table.shape)
        gradient[:, 0::2] = -slopes * (ratio + z**2 * change)
        gradient[:, 1::2] = -slopes * z * x * change
        return gradient


def _tanh_ratio(length, temperature):
    """``tanh(length / temperature) / length``, also for the length 0."""
    safe = np.where(length > 0, length, 1.0)
    ratio = np.tanh(safe / temperature) / safe
    return np.where(length > 0, ratio, 1 / temperature)


class QuantumBoltzmannMachine(CircuitClassifier):
    """
    Variational Quantum Boltzmann Machine from https://arxiv.org/abs/2006.06004

    The model works as follows
    1. One prepares a gibbs state :math:`e^{-H(\vec{theta},x)/K_b T}/Z`, where :math:`H(\theta,x)` is a parameterised n_qubit
        Hamiltonian and :math:`Z` is the partition function normalisation. Here we take n_qubits equal to the number of features
    2. A :math:`\\pm1` valued observable :math:`O` is measured on a subset of qubits (called 'visible qubits'). The forward
        function of the model is then

    .. maths::

        f(x, \theta) = Tr[O e^{-H(\vec{theta},x)/k_b T}/Z]

    from this expectation value, the class probabilities are computed and used in a binary cross entropy loss.

    The specific Hamiltonian we use is a generalisation of the one used in the plots:

    .. maths::

        H(x, \theta) = \\sum_i Z_i \theta_i\\cdot x + \\sum_i X_i \theta_{i+n_qubits}\\cdot x + \\sum_{ij} Z_iZ_j \theta_{i+2*n_qubits}\\cdot x

    The observable use can be either a sum or tensor product of Z operators on the visible qubits.

    In practice, the full algorithm involves parameterising a trial state for the gibbs state and performing variational imaginary
    time evolution to approximate the true gibbs state in each optimisation step. Since this is quite computationally involved, we
    here assume (as they do in the plots numerics) that we have access to the perfect Gibbs state. It is thus unclear whether the full
    algorithm can be expected to perform as well as this implementation.

    Args:
        visible_qubits (str): The subset of qubits used for prediction. if 'single' a single qubit is used
            if 'half' half are used and if 'all' all are used.
        observable_type (str): If 'sum' a sum of Z operators is used, if 'product' a tensor product is used.
        temperature (int): The temperature of the Gibbs state in units of K_bT. e.g. temperature = 2 is equivalent to K_bT=2.
        learning_rate (float): learning rate for gradient descent.
        batch_size (int): Number of data points to subsample in each training step.
        max_vmap (int): The largest size of vmap used (to control memory).
        jit (bool): Whether to use just in time compilation.
        convergence_threshold (float): If loss changes less than this threshold for 10 consecutive steps we stop training.
        max_steps (int): Maximum number of training steps. A warning will be raised if training did not converge.
        random_state (int): Seed used for pseudorandom number generation
        scaling (float): The data is scaled by this factor after standardisation
    """

    _choices = {
        "observable_type": ("sum", "product"),
        "visible_qubits": ("single", "half", "full"),
    }

    def __init__(
        self,
        visible_qubits="single",
        observable_type="sum",
        temperature=1,
        learning_rate=0.001,
        batch_size=32,
        max_vmap=None,
        jit=True,
        max_steps=10000,
        convergence_threshold=1e-6,
        random_state=42,
        scaling=1.0,
    ):
        # attributes that do not depend on data
        self.visible_qubits = visible_qubits
        self.observable_type = observable_type
        self.temperature = temperature
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_vmap = max_vmap
        self.jit = jit
        self.max_steps = max_steps
        self.convergence_threshold = convergence_threshold
        self.batch_size = batch_size
        self.scaling = scaling
        self.random_state = random_state

        self.max_vmap = max_vmap

        # data-dependant attributes
        # which will be initialised by calling "fit"

    def _uses_pennylane(self):
        return False

    def _new_scaler(self):
        return StandardScaler()

    def _qubits_for(self, n_features):
        n = self.n_qubits = n_features
        self.n_visible = {"single": 1, "half": n // 2, "full": n}[self.visible_qubits]
        self.n_params_ = 2 * n + n * (n - 1) // 2
        return n

    def construct_model(self):
        n, visible = self.n_qubits, range(self.n_visible)
        if self.observable_type == "sum":
            observable = sum(_zs(n, (q,)) for q in visible) / self.n_visible
        else:
            observable = _zs(n, visible)
        self._run = _GibbsState(n, observable, self.temperature)

    def initialize_params(self):
        # initialise the trainable parameters
        shape = (self.n_params_, self.n_qubits)
        self.params_ = {"thetas": random.normal(self.generate_key(), shape)}

    def _angles(self, params, X, xp):
        return X @ params["thetas"].T

    def _angles_slopes(self, params, X, slopes):
        return {"thetas": slopes.T @ X}

    def _trained_angles(self, params):
        return None  # all

    def _loss(self, output, y, params, xp):
        # binary cross entropy loss
        return -xp.mean(xp.log((1 + xp.where(y > 0, output, -output)) / 2))

    def _loss_slopes(self, output, y, params):
        sign = np.where(y > 0, 1, -1)
        return -sign / (1 + sign * output) / len(y), {}


class QuantumBoltzmannMachineSeparable(QuantumBoltzmannMachine):
    """:class:`QuantumBoltzmannMachine` without two-qubit terms.

    Ablation from Bowles et al. (2024): the Hamiltonian has only the
    single-qubit ``Z`` and ``X`` terms, so the Gibbs state is a product of
    single-qubit states and each visible qubit is computed on its own.
    """

    def _qubits_for(self, n_features):
        n = super()._qubits_for(n_features)
        self.n_params_ = 2 * n
        return n

    def construct_model(self):
        self._run = _QubitGibbsStates(self.temperature)

    def _output(self, means, params, xp):
        visible = means[:, : self.n_visible]
        if self.observable_type == "sum":
            return visible.mean(axis=1)
        return visible.prod(axis=1)

    def _output_slopes(self, means, params, slopes):
        found = np.zeros(means.shape)
        for q in range(self.n_visible):
            if self.observable_type == "sum":
                found[:, q] = slopes / self.n_visible
            else:
                others = [k for k in range(self.n_visible) if k != q]
                found[:, q] = slopes * means[:, others].prod(axis=1)
        return found, {}
