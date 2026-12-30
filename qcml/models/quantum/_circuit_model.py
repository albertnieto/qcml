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
"""Classifiers that train the angles of one circuit and measure one Pauli word.

A model gives its circuit once, as a :class:`~qcml.circuits.Circuit`. Three things can
run it:

* qcml's own simulator (the normal way), with gradients from one run backwards;
* another backend (``backend=``), with that backend's own gradients;
* PennyLane and JAX, for ``backend="pennylane"``, another ``dev_type`` or
  ``qnode_kwargs``. Only this way loads them.
"""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import MinMaxScaler

from qcml.backends import get_backend
from qcml.backends.base import circuit_backend
from qcml.backends.builtin import QcmlBackend, Trainable
from qcml.circuits import Circuit, Parameter
from qcml.models.quantum._base import QuantumClassifier
from qcml.utils import random
from qcml.utils.model import descend, train, warn_if_slow

_ROWS_AT_ONCE = 1 << 20  # numbers in the states of one batch of predictions


def weights_and_data(n_weights: int, n_data: int) -> tuple[list, list]:
    """The parameters of a model's circuit: the trained angles, then the data."""
    slots = [Parameter(i) for i in range(n_weights + n_data)]
    return slots[:n_weights], slots[n_weights:]


def entangling_layers(weights: list, n: int, two: str = "cz") -> list:
    """The gates of ``qml.StronglyEntanglingLayers``: three angles per qubit and layer."""
    gates = []
    for layer in range(len(weights) // (3 * n)):
        for q in range(n):
            first = 3 * (layer * n + q)
            for name, angle in zip(
                ("rz", "ry", "rz"), weights[first : first + 3], strict=True
            ):
                gates.append((name, (q,), angle))
        if n > 1:
            step = layer % (n - 1) + 1
            gates += [(two, (q, (q + step) % n)) for q in range(n)]
    return gates


class CircuitClassifier(QuantumClassifier):
    """Base class: a model gives its circuit, its loss and its start values.

    The model's value is the measured mean, plus ``params_[_offset]`` if there is one.
    ``params_["weights"]`` holds the trained angles, in the order of the circuit's first
    parameters. The other parameters are the columns of :meth:`_columns`.
    """

    _compiled = ("circuit", "_run")
    _run = None

    #: The PennyLane settings used when ``qnode_kwargs`` is None.
    _qnode_defaults = {"interface": "jax"}

    #: The result is the mean over so many copies of the circuit, each with its own part
    #: of the weights and of the data.
    _copies = 1

    #: Whether :meth:`_columns` gives a start state for each sample instead of angles.
    _loads_states = False

    #: The name of a trained number that is added to the measured mean.
    _offset: str | None = None

    # What a model defines -------------------------------------------------

    def _circuit(self) -> tuple[Circuit, str]:
        """The circuit and the Pauli word that is measured."""
        raise NotImplementedError

    def _qubits_for(self, n_features: int) -> int:
        return n_features

    def _columns(self, X) -> np.ndarray:
        """The angles that depend on the data, one row per sample."""
        return X

    def _loss(self, values, y, xp):
        """The loss of each sample. ``xp`` is NumPy or ``jax.numpy``."""
        raise NotImplementedError

    def _slope(self, values, y) -> np.ndarray:
        """The derivative of each sample's loss with respect to its value."""
        raise NotImplementedError

    # Shared ---------------------------------------------------------------

    def generate_key(self) -> np.ndarray:
        """A key for :mod:`qcml.utils.random` or ``jax.random``."""
        return random.key(int(self.rng_.integers(1000000)))

    def _uses_pennylane(self) -> bool:
        if self.backend is None:
            return self.dev_type != "default.qubit" or self.qnode_kwargs is not None
        return circuit_backend(self.backend) is None

    def initialize(self, n_features, classes=None):
        """Initialize attributes that depend on the number of features and the class labels.

        Args:
            n_features (int): Number of features that the classifier expects
            classes (array-like): class labels that the classifier expects
        """
        self.classes_ = [-1, 1] if classes is None else classes
        self.n_classes_ = len(self.classes_)
        if self.n_classes_ != 2 or 1 not in self.classes_ or -1 not in self.classes_:
            raise ValueError(
                f"{type(self).__name__} supports binary labels -1 and 1, "
                f"got {list(self.classes_)}."
            )
        self.n_features = n_features
        self.n_qubits_ = self._qubits_for(n_features)
        self.initialize_params()
        self.construct_model()

    def construct_model(self):
        """Prepare the circuit for whatever runs it."""
        circuit, word = self._circuit()
        if self._uses_pennylane():
            self.circuit, self._run = _with_pennylane(self, circuit, word)
        else:
            self.circuit = circuit
            self._run = _Simulated(self, circuit, word)

    def forward(self, params, X):
        """The value for each row of ``X``."""
        return self._predictions(params, self._columns(X))

    def _predictions(self, params, columns):
        if self._uses_pennylane():
            return self._run(params, columns)
        weights = np.asarray(params["weights"], dtype=float)
        step = max(1, (_ROWS_AT_ONCE >> self._run.n) // self._copies)
        parts = [
            self._run.values(*self._table(weights, columns[i : i + step]))
            for i in range(0, len(columns), step)
        ]
        return self._combined(np.concatenate(parts), params)

    def _combined(self, means, params) -> np.ndarray:
        values = means.reshape(-1, self._copies).mean(axis=1)
        return values if self._offset is None else values + params[self._offset]

    def _table(self, weights, columns) -> tuple[np.ndarray, np.ndarray | None]:
        """All parameters of the circuit, one row per sample and copy; start states."""
        if self._loads_states:
            shape = (len(columns), weights.size)
            return np.broadcast_to(weights.reshape(-1), shape), columns
        weights = weights.reshape(self._copies, -1)
        columns = np.reshape(columns, (len(columns), self._copies, -1))
        shape = (*columns.shape[:2], weights.shape[1])
        both = (np.broadcast_to(weights, shape), columns)
        table = np.concatenate(both, axis=2)
        return table.reshape(-1, table.shape[2]), None

    def _value_and_grad(self, params, columns, y):
        weights = params["weights"]
        table, starts = self._table(weights, columns)
        found = {}

        def slopes(means):
            values = self._combined(means, params)
            found["loss"] = np.mean(self._loss(values, y, np))
            found["slopes"] = self._slope(values, y) / len(y)
            return np.repeat(found["slopes"] / self._copies, self._copies)

        size = weights.size // self._copies
        gradient = self._run.gradient(table, slopes, range(size), starts)[:, :size]
        gradient = gradient.reshape(-1, weights.size).sum(axis=0)
        gradients = {"weights": gradient.reshape(weights.shape)}
        if self._offset is not None:
            total = np.sum(found["slopes"])
            gradients[self._offset] = np.full(np.shape(params[self._offset]), total)
        return found["loss"], gradients

    def _fit(self, X, y):
        """Fit the model to data X and labels y.

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)
            y (np.ndarray): Labels of shape (n_samples,)
        """
        self.rng_ = np.random.default_rng(self.random_state)
        self.initialize(X.shape[1], np.unique(y))
        if not self._loads_states:
            self.scaler = MinMaxScaler(feature_range=(-np.pi / 2, np.pi / 2))
            self.scaler.fit(X)
        columns = self._columns(self.transform(X))
        interval = getattr(self, "convergence_interval", 200)
        if self._uses_pennylane():
            self.params_ = _train_with_jax(self, columns, y, interval)
        else:
            warn_if_slow(self, stacklevel=5)
            self.params_ = descend(
                self,
                self._value_and_grad,
                (columns, np.asarray(y)),
                self.generate_key,
                convergence_interval=interval,
            )
        return self

    def _predict_proba(self, X):
        """Predict label probabilities for data X.

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)

        Returns:
            y_pred_proba (np.ndarray): Predicted label probabilities of shape
            (n_samples, n_classes)
        """
        values = np.asarray(self.forward(self.params_, self.transform(X)))
        # A trained offset can move the value out of [-1, 1]. Clipping keeps these
        # numbers probabilities and does not change the predicted label.
        values = np.clip(values, -1.0, 1.0)
        return np.c_[(1 - values) / 2, (1 + values) / 2]

    def transform(self, X, preprocess=True):
        """The data as the circuit gets it.

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)
        """
        if preprocess:
            if self.scaler is None:
                # if the model is unfitted, initialise the scaler here
                self.scaler = MinMaxScaler(feature_range=(-np.pi / 2, np.pi / 2))
                self.scaler.fit(X)
            X = self.scaler.transform(X)
        return X * self.scaling


class _Simulated:
    """The measured mean of a circuit and its slopes, on a qcml backend."""

    def __init__(self, model: CircuitClassifier, circuit: Circuit, word: str) -> None:
        backend = model.backend
        if isinstance(backend, str):
            backend = get_backend(backend)
        self.backend, self.circuit, self.n = backend, circuit, circuit.n_qubits
        self.measured = [("expectation", [(word, 1.0)])]
        own = backend is None or type(backend) is QcmlBackend
        self.own = Trainable(circuit, self.measured) if own else None

    def _each(self, starts):
        """The circuit behind each start state, with the row it belongs to."""
        qubits = tuple(range(self.n))
        for row, start in enumerate(starts):
            gates = [("amplitudes", qubits, start), *self.circuit.gates]
            yield slice(row, row + 1), Circuit(self.n, gates)

    def values(self, table, starts=None) -> np.ndarray:
        """One mean for each row of parameters."""
        if self.own is not None:
            return self.own.values(table, starts)[:, 0]
        if starts is None:
            means = self.backend.measured_values(self.circuit, table, self.measured)
        else:
            means = np.concatenate(
                [
                    self.backend.measured_values(circuit, table[row], self.measured)
                    for row, circuit in self._each(starts)
                ]
            )
        return means[:, 0]

    def gradient(self, table, slopes, wanted, starts=None) -> np.ndarray:
        """The gradient for each row. ``slopes`` gets the means and gives the slopes."""
        if self.own is not None:
            return self.own.gradient(
                table, lambda means: slopes(means[:, 0])[:, None], wanted, starts
            )
        weights = slopes(self.values(table, starts))[:, None]
        run = self.backend.weighted_gradient
        if starts is None:
            return np.asarray(run(self.circuit, table, self.measured, weights, wanted))
        return np.concatenate(
            [
                run(circuit, table[row], self.measured, weights[row], wanted)
                for row, circuit in self._each(starts)
            ]
        )


def _with_pennylane(model: CircuitClassifier, circuit: Circuit, word: str):
    """The circuit as a QNode, and a function for the values of a whole batch."""
    import jax
    import jax.numpy as jnp
    import pennylane as qml

    from qcml.backends.pennylane import _apply

    jax.config.update("jax_enable_x64", True)
    device = qml.device(model.dev_type, wires=circuit.n_qubits)

    @qml.qnode(device, **(model.qnode_kwargs or model._qnode_defaults))
    def run(weights, x):
        if model._loads_states:
            qml.StatePrep(x, wires=range(circuit.n_qubits))
        else:
            weights = jnp.concatenate([weights, x])
        for gate in circuit.resolved(weights):
            _apply(*gate)
        return qml.expval(qml.pauli.string_to_pauli_word(word))

    def value(weights, x):
        parts = (jnp.reshape(a, (model._copies, -1)) for a in (weights, x))
        return jnp.mean(jax.vmap(run)(*parts))

    batch = jax.vmap(value, in_axes=(None, 0))
    if model.jit:
        batch = jax.jit(batch)
    size = model.max_vmap or model.batch_size

    def values(params, columns):
        offset = 0.0 if model._offset is None else params[model._offset]
        if len(columns) <= size:
            return batch(params["weights"], jnp.asarray(columns)) + offset
        # every piece has the same size, so that it is compiled once
        rows = np.arange(-(-len(columns) // size) * size) % len(columns)
        padded = jnp.asarray(columns)[rows]
        pieces = [
            batch(params["weights"], padded[i : i + size])
            for i in range(0, len(padded), size)
        ]
        return jnp.concatenate(pieces)[: len(columns)] + offset

    return run, values


def _train_with_jax(model: CircuitClassifier, columns, y, interval) -> dict:
    import jax
    import jax.numpy as jnp
    import optax

    def loss_fn(params, columns, y):
        return jnp.mean(model._loss(model._run(params, columns), y, jnp))

    model.params_ = jax.tree.map(jnp.asarray, model.params_)
    return train(
        model,
        jax.jit(loss_fn) if model.jit else loss_fn,
        optax.adam,
        columns,
        y,
        model.generate_key,
        convergence_interval=interval,
    )
