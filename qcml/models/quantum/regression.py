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
"""Regression with a trained circuit.

arXiv versions of the works named above: arXiv:1907.02085v3.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils import check_array, check_X_y
from sklearn.utils.validation import check_is_fitted

from qcml.circuits import Circuit, Parameter
from qcml.models.quantum._circuit_model import (
    _SQUARE,
    CircuitModel,
    entangling_layers,
    weights_and_data,
)
from qcml.models.quantum.kernel_regression import _angle_scaler

__all__ = [
    "QuantumNeuralNetworkRegressor",
]


class QuantumNeuralNetworkRegressor(CircuitModel, RegressorMixin, BaseEstimator):
    r"""A trained circuit that predicts a number.

    Each layer writes the input into the qubits (by default ``RX`` angles, one
    qubit per feature; "data re-uploading", Pérez-Salinas et al., 2020) and then
    applies trainable rotations and ``CNOT`` gates. The prediction is
    :math:`\bar y + s\,(a\,\langle Z\rangle + b)`, where :math:`\langle Z\rangle`
    is the average of ``Z`` over the qubits, :math:`\bar y` and :math:`s` are
    the mean and spread of the training targets, and ``a``, ``b`` are trained
    too. The loss is the mean squared error.

    Args:
        n_layers (int): Number of layers. More layers fit wigglier functions.
        scaling (float): Multiplies the input angles.
        learning_rate (float): Adam step size.
        batch_size (int): Data points per training step.
        max_steps (int): Most training steps.
        convergence_interval (int): Stop when the loss is flat over this many
            steps; ``None`` runs ``max_steps`` steps.
        max_vmap (int): Largest group of points simulated at once (default:
            ``batch_size``).
        jit (bool): Compile with JAX (used with ``backend="pennylane"`` or ``dev_type``).
        backend: Where to run the circuits (a qcml backend or its name).
        dev_type (str): Another PennyLane device, used without ``backend``.
        random_state (int): Seed of the start angles and the batches.
        encoding: A :class:`~qcml.encoding.Encoding` that writes the input,
            instead of ``RX``. The input is then given to it as it is, times
            ``scaling``, without being turned into angles first.

    Example:
        >>> import numpy as np
        >>> X = np.linspace(-2, 2, 30).reshape(-1, 1)
        >>> model = QuantumNeuralNetworkRegressor(
        ...     n_layers=2, max_steps=200, convergence_interval=None
        ... ).fit(X, np.sin(X[:, 0]))
        >>> bool(model.score(X, np.sin(X[:, 0])) > 0.95)
        True
    """

    def __init__(
        self,
        n_layers=3,
        scaling=1.0,
        learning_rate=0.05,
        batch_size=32,
        max_steps=2000,
        convergence_interval=200,
        max_vmap=None,
        jit=True,
        backend=None,
        dev_type="default.qubit",
        random_state=42,
        encoding=None,
    ):
        self.n_layers = n_layers
        self.scaling = scaling
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_steps = max_steps
        self.convergence_interval = convergence_interval
        self.max_vmap = max_vmap
        self.jit = jit
        self.backend = backend
        self.dev_type = dev_type
        self.random_state = random_state
        self.encoding = encoding

    def _n_qubits(self) -> int:
        if self.encoding is None:
            return self.n_features_in_
        return self.encoding.n_qubits(self.n_features_in_)

    def _circuit(self):
        n = self._n_qubits()
        size = 3 * n
        if self.encoding is None:
            encoding = [("rx", (q,), Parameter(q)) for q in range(n)]
        else:
            encoding = self.encoding.template(self.n_features_in_).gates
        n_data = sum(isinstance(v, Parameter) for g in encoding for v in g[2:])
        weights, x = weights_and_data(size * self.n_layers, n_data)
        gates = []
        for layer in range(self.n_layers):
            for name, qubits, *values in encoding:
                values = [x[v.index] if isinstance(v, Parameter) else v for v in values]
                gates.append((name, qubits, *values))
            some = weights[size * layer : size * (layer + 1)]
            gates += entangling_layers(some, n, "cx")
        return Circuit(n, gates), ["I" * q + "Z" + "I" * (n - 1 - q) for q in range(n)]

    def _data(self, X):
        """The angles that depend on the input."""
        if self.encoding is None:
            return self.scaler_.transform(X) * self.scaling
        # the encoding decides what its input means
        return np.array([self.encoding.angles(x) for x in X * self.scaling])

    # Rust training: the same output and loss, see _circuit_model._NativeSteps
    _native_loss = _SQUARE

    def _native_extras(self):
        return "b", "a"

    def _output(self, means, params, xp):
        return params["a"] * super()._output(means, params, xp) + params["b"]

    def _output_slopes(self, means, params, slopes):
        z = super()._output(means, params, np)
        for_means, _ = super()._output_slopes(means, params, slopes * params["a"])
        return for_means, {"a": slopes @ z, "b": slopes.sum()}

    def _loss(self, output, y, params, xp):
        return xp.mean((output - y) ** 2)

    def _loss_slopes(self, output, y, params):
        return 2 * (output - y) / len(y), {}

    def fit(self, X, y):
        """Train the angles on ``(X, y)``."""
        X, y = check_X_y(X, y, dtype=float, y_numeric=True)
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be at least 1, got {self.n_layers}.")
        self.n_features_in_ = X.shape[1]
        self.y_mean_ = float(y.mean())
        self.y_scale_ = float(y.std()) or 1.0
        self.scaler_ = _angle_scaler(X)
        self.rng_ = np.random.default_rng(self.random_state)
        shape = (self.n_layers, self._n_qubits(), 3)
        self.params_ = {
            "weights": self.rng_.uniform(0, 2 * np.pi, shape),
            "a": np.array(1.0),
            "b": np.array(0.0),
        }
        self.construct_model()
        self._train(self._data(X), (y - self.y_mean_) / self.y_scale_)
        return self

    def predict(self, X):
        """Predicted values."""
        check_is_fitted(self, "params_")
        X = check_array(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, the model was fitted with "
                f"{self.n_features_in_}."
            )
        output = np.asarray(self.forward(self.params_, self._data(X)))
        return self.y_mean_ + self.y_scale_ * output

    # the compiled circuit cannot be pickled: it is rebuilt when a model is loaded
    def __getstate__(self):
        state = super().__getstate__()
        return {k: v for k, v in state.items() if k not in ("circuit", "_run")}

    def __setstate__(self, state):
        super().__setstate__(state)
        if "params_" in state:
            self.construct_model()
