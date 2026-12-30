# Copyright 2026 Albert Nieto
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

r"""Quantum circuit Born machine (Liu and Wang, 2018, arXiv:1804.04168).

A generative model for bit strings: the probability of ``x`` is
``p(x) = |<x|psi(theta)>|^2``, so measuring the circuit makes new samples.
Training makes the maximum mean discrepancy to the data small (Eq. 1), with the
exact gradient of Eq. 2. The circuit and its CNOT tree are those of Sec. II A.

Version read: arXiv:1804.04168v1.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from qcml.algorithms.common import as_backend
from qcml.backends import Backend
from qcml.circuits import Circuit, Parameter

_MAX_QUBITS = 12


def born_circuit(
    n_qubits: int, depth: int, pairs: Sequence[tuple[int, int]]
) -> Circuit:
    """The circuit of Sec. II A.

    ``depth + 1`` rotation layers ``rz, rx, rz`` on every qubit, with a ``cx``
    on each of ``pairs`` between two layers. The first ``rz`` of the first layer
    and the last ``rz`` of the last one cannot change any probability and are
    left out, which gives ``(3 * depth + 1) * n_qubits`` parameters.

    Args:
        n_qubits: Number of qubits.
        depth: Number of ``cx`` layers, ``d`` in the paper.
        pairs: ``(control, target)`` of the gates of one ``cx`` layer.

    Examples:
        >>> from qcml.algorithms import born_circuit
        >>> born_circuit(2, depth=1, pairs=[(0, 1)]).n_params
        8
    """
    gates: list[tuple] = []
    count = 0
    for layer in range(depth + 1):
        names = ["rz", "rx", "rz"]
        if layer == 0:
            names = names[1:]
        if layer == depth:
            names = names[:-1]
        for qubit in range(n_qubits):
            for name in names:
                gates.append((name, (qubit,), Parameter(count)))
                count += 1
        if layer < depth:
            gates += [("cx", tuple(pair)) for pair in pairs]
    return Circuit(n_qubits, gates)


def _mutual_information(x: np.ndarray) -> np.ndarray:
    """``I[i, j]`` of the columns of the 0/1 array ``x``."""
    joint = np.array(
        [[(x == a).T.astype(float) @ (x == b) for b in (0, 1)] for a in (0, 1)]
    ) / len(x)
    single = np.stack([1 - x.mean(axis=0), x.mean(axis=0)])
    independent = single[:, None, :, None] * single[None, :, None, :]
    # A value that never occurs adds nothing: 0 log 0 = 0.
    ratio = np.divide(joint, independent, out=np.ones_like(joint), where=joint > 0)
    return (joint * np.log(ratio)).sum(axis=(0, 1))


def chow_liu_tree(x, random_state: int | None = 0) -> list[tuple[int, int]]:
    """The tree that links the most dependent bits of the data (Chow and Liu).

    A maximum spanning tree, built with Kruskal's algorithm, of the mutual
    information between every two columns. Which end of an edge is the control
    of the ``cx`` is chosen at random, as in the paper.

    Args:
        x: Array of 0 and 1, shape ``(n_samples, n_bits)``.
        random_state: Seed of the directions.

    Returns:
        ``n_bits - 1`` pairs ``(control, target)``, strongest link first.
    """
    x = _check_bits(x)
    information = _mutual_information(x)
    n = x.shape[1]
    edges = sorted(
        ((i, j) for i in range(n) for j in range(i + 1, n)),
        key=lambda edge: -information[edge],
    )
    group = list(range(n))
    tree = []
    rng = np.random.default_rng(random_state)
    for i, j in edges:
        if group[i] != group[j]:
            old = group[j]
            group = [group[i] if g == old else g for g in group]
            tree.append((i, j) if rng.random() < 0.5 else (j, i))
    return tree


def _basis_bits(n_bits: int) -> np.ndarray:
    return (np.arange(2**n_bits)[:, None] >> np.arange(n_bits - 1, -1, -1)) & 1


def mmd_kernel(
    n_bits: int, bandwidths: Sequence[float] = (0.5, 1.0, 2.0, 4.0)
) -> np.ndarray:
    r"""The kernel of Sec. II B between all bit strings.

    ``K(x, y) = 1/c sum_i exp(-|x - y|^2 / (2 sigma_i))``. ``sigma_i`` stands
    where a variance stands in the usual Gaussian kernel.

    Args:
        n_bits: Length of the bit strings.
        bandwidths: The ``sigma_i``.

    Returns:
        Array of shape ``(2**n_bits, 2**n_bits)``.
    """
    bits = _basis_bits(n_bits)
    squared = (bits[:, None, :] != bits[None, :, :]).sum(axis=-1)
    return np.mean([np.exp(-squared / (2 * s)) for s in bandwidths], axis=0)


def mmd_loss(p, q, kernel: np.ndarray) -> float:
    """Squared maximum mean discrepancy of two distributions (Eq. 1)."""
    difference = np.asarray(p) - np.asarray(q)
    return float(difference @ kernel @ difference)


def mmd_gradient(
    backend: str | Backend,
    circuit: Circuit,
    params,
    target: np.ndarray,
    kernel: np.ndarray,
    shots: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[float, np.ndarray]:
    """Loss of Eq. 1 and its gradient of Eq. 2.

    Each parameter of :func:`born_circuit` is moved by ``+pi/2`` and ``-pi/2``.

    Args:
        backend: Name or :class:`~qcml.backends.Backend`.
        circuit: A circuit in which every parameter is used once, as the angle
            of a rotation.
        params: The point.
        target: Probabilities of the data.
        kernel: From :func:`mmd_kernel`.
        shots: Estimate every distribution from this many samples (``N`` in the
            paper) instead of using the exact one.
        rng: Random numbers for the samples.

    Returns:
        ``(loss, gradient)``.
    """
    params = np.asarray(params, dtype=float)
    steps = np.eye(len(params)) * (np.pi / 2)
    points = np.vstack([params, params + steps, params - steps])
    probabilities = np.asarray(as_backend(backend).probabilities(circuit, points))
    if shots is not None:
        rng = np.random.default_rng(0) if rng is None else rng
        probabilities = np.clip(probabilities, 0, None)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        probabilities = rng.multinomial(shots, probabilities) / shots
    p, plus, minus = np.split(probabilities, [1, len(params) + 1])
    difference = p[0] - target
    gradient = (plus - minus) @ (kernel @ difference)
    return mmd_loss(p[0], target, kernel), gradient


def _adam(objective, x, iterations: int, rate: float):
    """Algorithm 1 of Kingma and Ba (2015), arXiv:1412.6980."""
    beta1, beta2, epsilon = 0.9, 0.999, 1e-8
    first, second = np.zeros_like(x), np.zeros_like(x)
    history = []
    for t in range(1, iterations + 1):
        value, gradient = objective(x)
        history.append(value)
        first = beta1 * first + (1 - beta1) * gradient
        second = beta2 * second + (1 - beta2) * gradient**2
        x = x - rate * (first / (1 - beta1**t)) / (
            np.sqrt(second / (1 - beta2**t)) + epsilon
        )
    history.append(objective(x)[0])
    return x, history


def _check_bits(x) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim != 2 or len(x) == 0:
        raise ValueError("the data must be a 2-D array (n_samples, n_bits)")
    if not np.isin(x, (0, 1)).all():
        raise ValueError("every value of the data must be 0 or 1")
    return x.astype(int)


class QuantumCircuitBornMachine(BaseEstimator):
    """A quantum generative model for bit strings.

    Args:
        depth: Number of ``cx`` layers of :func:`born_circuit`.
        pairs: ``(control, target)`` of one ``cx`` layer (default:
            :func:`chow_liu_tree` of the training data).
        bandwidths: ``sigma_i`` of :func:`mmd_kernel`.
        optimizer: ``"L-BFGS-B"`` (exact gradients only) or ``"adam"``.
        max_iterations: Iteration limit.
        learning_rate: Step size of Adam.
        shots: Number of samples per estimate while training (default: exact
            probabilities).
        backend: Name or :class:`~qcml.backends.Backend`.
        random_state: Seed of the start point, the tree directions and the shots.

    Attributes:
        circuit_: The circuit.
        params_: Its trained values.
        pairs_: The ``cx`` pairs used.
        loss_history_: The loss at the start and after each iteration.
        n_bits_: Length of the bit strings.

    Examples:
        >>> import numpy as np
        >>> from qcml.algorithms import QuantumCircuitBornMachine
        >>> data = np.array([[0, 0], [1, 1]])
        >>> model = QuantumCircuitBornMachine(depth=2).fit(data)
        >>> np.abs(model.probabilities().round(2)).tolist()
        [0.5, 0.0, 0.0, 0.5]
    """

    def __init__(
        self,
        depth: int = 10,
        pairs: Sequence[tuple[int, int]] | None = None,
        bandwidths: Sequence[float] = (0.5, 1.0, 2.0, 4.0),
        optimizer: str = "L-BFGS-B",
        max_iterations: int = 500,
        learning_rate: float = 0.1,
        shots: int | None = None,
        backend: str | Backend = "qcml",
        random_state: int | None = 0,
    ) -> None:
        self.depth = depth
        self.pairs = pairs
        self.bandwidths = bandwidths
        self.optimizer = optimizer
        self.max_iterations = max_iterations
        self.learning_rate = learning_rate
        self.shots = shots
        self.backend = backend
        self.random_state = random_state

    def _check_settings(self, n_bits: int) -> None:
        if n_bits > _MAX_QUBITS:
            raise ValueError(f"at most {_MAX_QUBITS} bits, got {n_bits}")
        if self.depth < 0:
            raise ValueError(f"depth must not be negative, got {self.depth}")
        if len(self.bandwidths) == 0 or min(self.bandwidths) <= 0:
            raise ValueError("every bandwidth must be positive, and one is needed")
        if self.optimizer not in ("L-BFGS-B", "adam"):
            raise ValueError(f"optimizer must be L-BFGS-B or adam: {self.optimizer}")
        if self.shots is not None:
            if self.shots < 1:
                raise ValueError(f"shots must be positive, got {self.shots}")
            if self.optimizer != "adam":
                raise ValueError("noisy gradients from shots need optimizer='adam'")
        for pair in self.pairs or []:
            if len(set(pair)) != 2 or not all(0 <= q < n_bits for q in pair):
                raise ValueError(f"not a pair of different qubits: {pair}")

    def fit(self, X, y=None) -> QuantumCircuitBornMachine:
        """Learn the distribution of the rows of ``X`` (0 and 1); ``y`` is ignored."""
        X = _check_bits(X)
        n = X.shape[1]
        self._check_settings(n)
        self.n_bits_ = n
        self.pairs_ = (
            chow_liu_tree(X, self.random_state)
            if self.pairs is None
            else [tuple(pair) for pair in self.pairs]
        )
        self.circuit_ = born_circuit(n, self.depth, self.pairs_)
        codes = X @ (2 ** np.arange(n - 1, -1, -1))
        target = np.bincount(codes, minlength=2**n) / len(X)
        kernel = mmd_kernel(n, self.bandwidths)
        backend = as_backend(self.backend)
        rng = np.random.default_rng(self.random_state)
        start = rng.uniform(0, 2 * np.pi, self.circuit_.n_params)

        def objective(params):
            return mmd_gradient(
                backend, self.circuit_, params, target, kernel, self.shots, rng
            )

        if self.optimizer == "adam":
            self.params_, self.loss_history_ = _adam(
                objective, start, self.max_iterations, self.learning_rate
            )
        else:
            history = [objective(start)[0]]
            result = minimize(
                objective,
                start,
                jac=True,
                method="L-BFGS-B",
                callback=lambda intermediate_result: history.append(
                    float(intermediate_result.fun)
                ),
                # The loss gets very small: stop on the iteration limit instead.
                options={"maxiter": self.max_iterations, "ftol": 0, "gtol": 1e-10},
            )
            self.params_, self.loss_history_ = result.x, history
        return self

    def probabilities(self) -> np.ndarray:
        """``p(x)`` of all bit strings, counting up with the first bit highest."""
        check_is_fitted(self, "params_")
        backend = as_backend(self.backend)
        return np.asarray(backend.probabilities(self.circuit_, self.params_))

    def sample(self, n_samples: int, random_state: int | None = None) -> np.ndarray:
        """New bit strings, shape ``(n_samples, n_bits_)``."""
        p = np.clip(self.probabilities(), 0, None)
        rng = np.random.default_rng(random_state)
        codes = rng.choice(len(p), size=n_samples, p=p / p.sum())
        return _basis_bits(self.n_bits_)[codes]
