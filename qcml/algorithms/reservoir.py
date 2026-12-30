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

r"""Quantum reservoir computing (Fujii and Nakajima, 2017, arXiv:1602.08159).

A fixed, random quantum system (the reservoir) is fed a sequence of numbers, one
per time step. Only a linear readout of what is measured on it is trained.

At step ``k`` qubit 0 is replaced by
``sqrt(1 - s_k)|0> + sqrt(s_k)|1>`` (Eqs. 6 and 7), then all qubits evolve for a
time ``tau`` under ``H = sum_{i<j} J_ij X_i X_j + h sum_i Z_i`` (Eq. 16). The
signals ``(<Z_i> + 1) / 2`` are read at ``V`` evenly spaced times of each step.

The states here are density matrices computed with NumPy, not circuits run on a
backend: the reservoir needs the average over all measurements at every step.

Version read: arXiv:1602.08159v2, Eqs. (6), (7) and (16).
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

_MAX_QUBITS = 8


def narma(inputs, order: int = 10) -> np.ndarray:
    """The NARMA series driven by ``inputs`` (Eqs. 17 and 18).

    A standard test of memory and nonlinearity. Element ``k`` of the result is
    ``y_{k+1}``, the value that follows input ``s_k``; values before the start
    are 0.

    Args:
        inputs: The ``s_k``, usually in ``[0, 0.2]``.
        order: 2 uses Eq. 17; larger values use Eq. 18.

    Raises:
        ValueError: If ``order`` is below 2 or the series grows without bound.
    """
    s = np.asarray(inputs, dtype=float)
    if order < 2:
        raise ValueError(f"order must be at least 2, got {order}")
    y = np.zeros(len(s) + 1)
    for k in range(len(s)):
        if order == 2:
            before = y[k - 1] if k else 0.0
            y[k + 1] = 0.4 * y[k] + 0.4 * y[k] * before + 0.6 * s[k] ** 3 + 0.1
        else:
            past = y[max(0, k - order + 1) : k + 1].sum()
            delayed = s[k - order + 1] if k >= order - 1 else 0.0
            y[k + 1] = 0.3 * y[k] + 0.05 * y[k] * past + 1.5 * delayed * s[k] + 0.1
        if not abs(y[k + 1]) < 1e6:
            raise ValueError("the series diverges: use smaller inputs")
    return y[1:]


def nmse(target, prediction) -> float:
    """``sum (target - prediction)^2 / sum target^2`` (Eq. A1)."""
    target = np.asarray(target, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    return float(np.sum((target - prediction) ** 2) / np.sum(target**2))


class QuantumReservoir(RegressorMixin, BaseEstimator):
    """Predict a sequence from another one with a quantum reservoir.

    Args:
        n_qubits: Size of the reservoir.
        virtual_nodes: ``V``: how often the signals are read during one step.
        tau: Evolution time of one step (``tau * Delta`` in the paper).
        coupling: ``J``: the ``J_ij`` are uniform in ``[-J/2, J/2]``.
        field: ``h``.
        washout: Steps at the start that are not used for training, while the
            reservoir forgets its initial state.
        random_state: Seed of the ``J_ij``.

    Attributes:
        weights_: The readout, one row for the constant 1 and one per signal.

    Examples:
        >>> import numpy as np
        >>> from qcml.algorithms import QuantumReservoir
        >>> s = np.random.default_rng(0).integers(0, 2, 300)  # 0s and 1s
        >>> previous = np.concatenate([[0], s[:-1]])
        >>> model = QuantumReservoir(n_qubits=4, virtual_nodes=5, washout=50)
        >>> bool(model.fit(s, previous).score(s, previous) > 0.8)
        True
    """

    def __init__(
        self,
        n_qubits: int = 6,
        virtual_nodes: int = 10,
        tau: float = 1.0,
        coupling: float = 1.0,
        field: float = 0.5,
        washout: int = 1000,
        random_state: int | None = 0,
    ) -> None:
        self.n_qubits = n_qubits
        self.virtual_nodes = virtual_nodes
        self.tau = tau
        self.coupling = coupling
        self.field = field
        self.washout = washout
        self.random_state = random_state

    def hamiltonian(self) -> np.ndarray:
        """The matrix of Eq. 16, qubit 0 the most significant bit."""
        if not 1 <= self.n_qubits <= _MAX_QUBITS:
            raise ValueError(f"n_qubits must be from 1 to {_MAX_QUBITS}")
        n = self.n_qubits
        rng = np.random.default_rng(self.random_state)
        index = np.arange(2**n)
        bits = (index[:, None] >> np.arange(n - 1, -1, -1)) & 1
        matrix = np.diag(self.field * (1 - 2 * bits).sum(axis=1)).astype(float)
        for i in range(n):
            for j in range(i + 1, n):
                strength = rng.uniform(-self.coupling / 2, self.coupling / 2)
                flipped = index ^ (1 << (n - 1 - i)) ^ (1 << (n - 1 - j))
                matrix[flipped, index] += strength
        return matrix

    def signals(self, inputs) -> np.ndarray:
        """``(<Z_i> + 1) / 2`` after each virtual node of each step.

        Args:
            inputs: 1-D sequence of values in ``[0, 1]``.

        Returns:
            Shape ``(n_steps, virtual_nodes * n_qubits)``, starting from all
            qubits in ``|0>``.

        Raises:
            ValueError: For inputs outside ``[0, 1]`` or wrong settings.
        """
        s = np.asarray(inputs, dtype=float)
        if s.ndim != 1 or len(s) == 0 or not ((s >= 0) & (s <= 1)).all():
            raise ValueError("inputs must be a 1-D sequence of values in [0, 1]")
        if self.virtual_nodes < 1 or self.tau <= 0:
            raise ValueError("virtual_nodes must be at least 1 and tau positive")
        energies, vectors = np.linalg.eigh(self.hamiltonian())
        phases = np.exp(-1j * energies * self.tau / self.virtual_nodes)
        step = (vectors * phases) @ vectors.conj().T
        back = step.conj().T
        n, half = self.n_qubits, 2 ** (self.n_qubits - 1)
        ones = (np.arange(2**n)[:, None] >> np.arange(n - 1, -1, -1)) & 1
        zero_chance = (1 - ones).T.astype(float)
        rho = np.zeros((2**n, 2**n), dtype=complex)
        rho[0, 0] = 1
        out = np.empty((len(s), self.virtual_nodes, n))
        for k, value in enumerate(s):
            rest = rho[:half, :half] + rho[half:, half:]
            qubit = np.sqrt([1 - value, value])
            rho = np.kron(np.outer(qubit, qubit), rest)
            for v in range(self.virtual_nodes):
                rho = step @ rho @ back
                out[k, v] = zero_chance @ np.diagonal(rho).real
        return out.reshape(len(s), -1)

    def _design(self, inputs) -> np.ndarray:
        signals = self.signals(inputs)
        return np.hstack([np.ones((len(signals), 1)), signals])

    def fit(self, X, y) -> QuantumReservoir:
        """Train the readout by least squares (Eq. 13).

        Args:
            X: The input sequence, shape ``(n_steps,)``, values in ``[0, 1]``.
            y: Target of each step, ``(n_steps,)`` or ``(n_steps, n_targets)``.
        """
        design = self._design(X)
        y = np.asarray(y, dtype=float)
        if len(y) != len(design):
            raise ValueError(f"X has {len(design)} steps but y has {len(y)}")
        if not 0 <= self.washout < len(y):
            raise ValueError(f"washout must be from 0 to {len(y) - 1}")
        self.weights_ = np.linalg.lstsq(
            design[self.washout :], y[self.washout :], rcond=None
        )[0]
        return self

    def predict(self, X) -> np.ndarray:
        """The readout at every step of ``X``.

        The reservoir starts fresh, so the first ``washout`` values are not
        reliable. To continue a training sequence, pass it with the new steps
        behind it and keep the last values.
        """
        check_is_fitted(self, "weights_")
        return self._design(X) @ self.weights_

    def score(self, X, y, sample_weight=None) -> float:
        """R^2 of the predictions after the washout (1 is a perfect fit)."""
        from sklearn.metrics import r2_score

        weight = None if sample_weight is None else sample_weight[self.washout :]
        return float(
            r2_score(
                np.asarray(y)[self.washout :],
                self.predict(X)[self.washout :],
                sample_weight=weight,
            )
        )
