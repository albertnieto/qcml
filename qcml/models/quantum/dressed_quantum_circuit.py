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

"""DressedQuantumCircuitClassifier: a quantum model for scikit-learn.

Source: adapted from XanaduAI/qml-benchmarks, commit 95e5a07e8e9e75ba7e24e67fb32b030112a1309a,
``src/qml_benchmarks/models/dressed_quantum_circuit.py``, class ``DressedQuantumCircuitClassifier``.
Differs: the circuit is a qcml :class:`~qcml.circuits.Circuit`, run on qcml's own simulator
or another backend (``backend``); PennyLane and JAX are used only when asked for
(``qnode_kwargs`` defaults to None).
"""

import numpy as np
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler

from qcml.circuits import Circuit
from qcml.models.quantum._circuit_model import (
    CircuitClassifier,
    NoCircuit,
    weights_and_data,
)
from qcml.utils import random
from qcml.utils.circuits import _pattern_wires


def _layer(weights, X, xp):
    """A layer of a neural network whose outputs are angles."""
    return xp.tanh(X @ weights.T) * np.pi / 2


def _layer_slopes(weights, X, slopes) -> tuple[np.ndarray, np.ndarray]:
    """The slopes for the weights and for the input."""
    inner = slopes * (1 - np.tanh(X @ weights.T) ** 2) * np.pi / 2
    return inner.T @ X, inner @ weights


class DressedQuantumCircuitClassifier(CircuitClassifier):
    r"""
    Dressed quantum circuit from https://arxiv.org/abs/1912.08278. The model consists of the following sequence
        * a single layer fully connected trainable neural network with tanh activation function
        * a parameterised quantum circuit taking the above outputs as input
        * a single layer fully connected trainable neural network taking local expectation values of the above
          circuit as input

    The last neural network maps to two neurons that we take the softmax of to get class probabilities.
    The model is trained via binary cross entropy loss.

    Args:
        n_layers (int): number of layers in the variational part of the circuit.
        learning_rate (float): initial learning rate for gradient descent.
        max_steps (int): Maximum number of training steps. A warning will be raised if training did not converge.
        max_vmap (int or None): The maximum size of a chunk to vectorise over. Lower values use less memory.
            must divide batch_size.
        batch_size (int): Size of batches used for computing parameter updates.
        convergence_interval (int): The number of loss values to consider to decide convergence.
        jit (bool): Whether to use just in time compilation.
        dev_type (str): string specifying the pennylane device type; e.g. 'default.qubit'.
        qnode_kwargs (str): the keyword arguments passed to the circuit qnode.
        scaling (float): Factor by which to scale the input data.
        random_state (int): Seed used for pseudorandom number generation.
        backend: qcml backend (a name or a ``Backend``) that runs the circuits
            instead of qcml's own simulator.
    """

    def __init__(
        self,
        n_layers=3,
        learning_rate=0.001,
        batch_size=32,
        max_vmap=None,
        jit=True,
        max_steps=100000,
        convergence_interval=200,
        dev_type="default.qubit",
        qnode_kwargs=None,
        scaling=1.0,
        random_state=42,
        backend=None,
    ):
        # attributes that do not depend on data
        self.n_layers = n_layers
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_steps = max_steps
        self.convergence_interval = convergence_interval
        self.dev_type = dev_type
        self.qnode_kwargs = qnode_kwargs
        self.jit = jit
        self.scaling = scaling
        self.random_state = random_state

        self.max_vmap = max_vmap

        # data-dependant attributes
        # which will be initialised by calling "fit"
        self.backend = backend

    def _qubits_for(self, n_features):
        self.n_features_ = n_features
        return n_features

    def _new_scaler(self):
        return StandardScaler()

    def _circuit(self):
        """
        The variational circuit taken from the plots
        """
        n = self.n_qubits_
        weights, x = weights_and_data(n * self.n_layers, n)
        # data encoding
        gates = [("h", (q,)) for q in range(n)]
        gates += [("ry", (q,), x[q]) for q in range(n)]
        # trainable unitary
        for layer in range(self.n_layers):
            gates += [("ry", (q,), weights[layer * n + q]) for q in range(n)]
            gates += [("cx", tuple(pair)) for pair in _pattern_wires(range(n), "ring")]
        return Circuit(n, gates), ["I" * q + "Z" + "I" * (n - 1 - q) for q in range(n)]

    def _angles(self, params, X, xp):
        """The weights of the circuit, then the outputs of the first neural network."""
        weights = params["circuit_weights"].reshape(-1)
        weights = xp.broadcast_to(weights, (len(X), len(weights)))
        x = _layer(params["input_weights"], X, xp)
        return xp.concatenate([weights, x], axis=1)

    def _angles_slopes(self, params, X, slopes):
        weights = params["circuit_weights"]
        for_x = slopes[:, weights.size :]
        return {
            "circuit_weights": slopes[:, : weights.size]
            .sum(axis=0)
            .reshape(weights.shape),
            "input_weights": _layer_slopes(params["input_weights"], X, for_x)[0],
        }

    def _trained_angles(self, params):
        return None  # all

    def _output(self, means, params, xp):
        """The final neural network."""
        return means @ params["output_weights"].T

    def _output_slopes(self, means, params, slopes):
        return slopes @ params["output_weights"], {"output_weights": slopes.T @ means}

    def _loss(self, output, y, params, xp):
        # cross entropy; the columns are the labels -1 and 1
        logs = output - xp.logaddexp(output[:, :1], output[:, 1:])
        return -xp.mean(xp.where(y > 0, logs[:, 1], logs[:, 0]))

    def _loss_slopes(self, output, y, params):
        labels = np.stack([y <= 0, y > 0], axis=1)
        return (softmax(output, axis=1) - labels) / len(y), {}

    def _probabilities(self, output):
        return softmax(output, axis=1)

    def _start_weights(self, *shape) -> np.ndarray:
        return random.normal(self.generate_key(), shape) / self.n_features_

    def initialize_params(self):
        # initialise the trainable parameters
        n = self.n_qubits_
        angles = random.uniform(self.generate_key(), (self.n_layers, n))
        self.params_ = {
            "circuit_weights": 2 * np.pi * angles,
            "input_weights": self._start_weights(n, n),
            "output_weights": self._start_weights(2, n),
        }


class DressedQuantumCircuitClassifierOnlyNN(DressedQuantumCircuitClassifier):
    """:class:`DressedQuantumCircuitClassifier` with the quantum circuit replaced
    by a classical layer.

    Ablation from Bowles et al. (2024): the middle quantum layer becomes
    ``tanh(W x) * pi / 2`` with a trainable square matrix ``W``, so the whole
    model is a classical neural network of the same shape.
    """

    def construct_model(self):
        """There is no circuit: its place is taken by the middle layer."""
        self._run = NoCircuit()

    def _uses_pennylane(self):
        return False

    def _angles(self, params, X, xp):
        x = _layer(params["input_weights"], X, xp)
        return _layer(params["mid_weights"], x, xp)

    def _angles_slopes(self, params, X, slopes):
        x = _layer(params["input_weights"], X, np)
        middle, slopes = _layer_slopes(params["mid_weights"], x, slopes)
        first, _ = _layer_slopes(params["input_weights"], X, slopes)
        return {"mid_weights": middle, "input_weights": first}

    def initialize_params(self):
        # initialise the trainable parameters
        n = self.n_qubits_
        self.params_ = {
            "mid_weights": self._start_weights(n, n),
            "input_weights": self._start_weights(n, n),
            "output_weights": self._start_weights(2, n),
        }


class DressedQuantumCircuitClassifierSeparable(DressedQuantumCircuitClassifier):
    """:class:`DressedQuantumCircuitClassifier` with a circuit without entanglement.

    Ablation from Bowles et al. (2024): the circuit only has single-qubit
    gates (Hadamard and ``RY`` encoding, trainable ``RY`` layers).
    """

    @property
    def _copies(self):
        return self.n_qubits_

    def _circuit(self):
        """The circuit of one qubit."""
        weights, (x,) = weights_and_data(self.n_layers, 1)
        gates = [("h", (0,)), ("ry", (0,), x)]
        gates += [("ry", (0,), weight) for weight in weights]
        return Circuit(1, gates), ["Z"]

    def _angles(self, params, X, xp):
        # (samples, layers, qubits) to one row per sample and qubit
        table = super()._angles(params, X, xp).reshape(len(X), -1, self._copies)
        return table.transpose(0, 2, 1).reshape(len(X) * self._copies, -1)

    def _angles_slopes(self, params, X, slopes):
        slopes = slopes.reshape(len(X), self._copies, -1).transpose(0, 2, 1)
        return super()._angles_slopes(params, X, slopes.reshape(len(X), -1))

    def _output(self, means, params, xp):
        return super()._output(means.reshape(-1, self._copies), params, xp)

    def _output_slopes(self, means, params, slopes):
        means = means.reshape(-1, self._copies)
        slopes, found = super()._output_slopes(means, params, slopes)
        return slopes.reshape(-1, 1), found
