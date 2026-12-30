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

"""QuantumMetricLearner: a quantum model for scikit-learn.

Source: adapted from XanaduAI/qml-benchmarks, commit 95e5a07e8e9e75ba7e24e67fb32b030112a1309a,
``src/qml_benchmarks/models/quantum_metric_learning.py``, class ``QuantumMetricLearner``.
Differs: the circuit is a qcml :class:`~qcml.circuits.Circuit`, run on qcml's own simulator
or another backend (``backend``); PennyLane and JAX are used only when asked for
(``qnode_kwargs`` defaults to None).
"""

import warnings

import numpy as np

from qcml.backends.builtin import _Trained as Prepared
from qcml.circuits import Circuit, Parameter
from qcml.models.quantum._circuit_model import (
    CircuitClassifier,
    is_own,
    weights_and_data,
)
from qcml.utils import random
from qcml.utils.circuits import _pattern_wires


def _random_pairs(A, B, key, batch_size):
    """Draw ``batch_size`` random pairs from class ``A`` and from class ``B``.

    Returns arrays of shape ``(batch_size, 2, n_features)``. All indices are
    drawn independently and uniformly (with replacement), so the mean overlap of
    the pairs is an unbiased estimate of ``tr(rho_A^2)``, ``tr(rho_B^2)`` and,
    pairing ``A[:, 0]`` with ``B[:, 0]``, of ``tr(rho_A rho_B)``.
    """
    key_a, key_b = random.split(np.asarray(key))
    idx_a = random.randint(key_a, (batch_size, 2), 0, len(A))
    idx_b = random.randint(key_b, (batch_size, 2), 0, len(B))
    return A[idx_a], B[idx_b]


def _three_pairs(A, B, key, batch_size):
    """For each member of a batch a pair from ``A``, one from ``B`` and one of both.

    Shape ``(batch_size, 3, 2, n_features)``, and zeros in place of labels.
    """
    a, b = _random_pairs(A, B, key, batch_size)
    both = np.stack([a[:, 0], b[:, 0]], axis=1)
    return np.stack([a, b, both], axis=1), np.zeros(batch_size)


class _Overlaps:
    """The overlaps of pairs of states and their slopes, on qcml's own simulator.

    A row of a table has the weights, the first and the second data point. Each state is
    calculated once, also if it is in several pairs.
    """

    def __init__(self, embedding: Circuit, n_weights: int) -> None:
        self.n, self.n_weights = embedding.n_qubits, n_weights
        self.n_params = embedding.n_params
        self.embedding = Prepared(embedding)

    def _states(self, table):
        n_data = self.n_params - self.n_weights
        weights = table[0, : self.n_weights]
        points, which = np.unique(
            table[:, self.n_weights :].reshape(-1, n_data), axis=0, return_inverse=True
        )
        rows = np.broadcast_to(weights, (len(points), len(weights)))
        angles, states = self.embedding.run(np.concatenate([rows, points], axis=1))
        first, second = which.reshape(-1, 2).T
        amplitudes = np.einsum("ri,ri->r", states[first].conj(), states[second])
        return angles, states, first, second, amplitudes

    def values(self, table, starts=None) -> np.ndarray:
        return np.abs(self._states(table)[-1])[:, None] ** 2

    def gradient(self, table, slopes, wanted=None, starts=None) -> np.ndarray:
        """The slopes for the weights are those of all rows together, in row 0."""
        angles, states, first, second, amplitudes = self._states(table)
        weights = slopes(np.abs(amplitudes)[:, None] ** 2) * amplitudes[:, None]
        cotangents = np.zeros_like(states)
        np.add.at(cotangents, first, weights.conj() * states[second])
        np.add.at(cotangents, second, weights * states[first])
        wanted = range(self.n_weights)
        found = self.embedding.slopes(angles, states, cotangents, self.n_params, wanted)
        gradient = np.zeros(table.shape)
        gradient[0, : self.n_weights] = found[:, : self.n_weights].sum(axis=0)
        return gradient


class QuantumMetricLearner(CircuitClassifier):
    """
    Following https://arxiv.org/abs/2001.03622.

    This classifier uses a trainable embedding to encode inputs into quantum states. Training and prediction
    relies on comparing these states with each other using the fidelity/state overlap:

        * During training, the embedding is optimised to place data from the same class close together and data
          from different classes far apart from each other.
        * Prediction compares a new embedded input with memorised training samples from each class and predicts
          the class whose samples are closest.

    Since pairwise comparison between data points are expensive, training and classification only
    uses samples from the data.

    The trainable embedding uses PennyLane's `QAOAEmbedding`.

    The classifier uses `batch_size*3` circuits for an evaluation of the loss function, and `n_examples_predict*2`
    circuits for prediction.

    Args:
        n_examples_predict (int): Number of examples from each class of the training set used for prediction. They are chosen in ``fit``, so predictions repeat.
        n_layers (int): Number of layers used in the trainable embedding.
        convergence_interval (int): The number of loss values to consider to decide convergence.
        max_steps (int): Maximum number of training steps. A warning will be raised if training did not converge.
        batch_size (int): Size of batches used for computing parameter updates.
        learning_rate (float): Initial learning rate for training.
        max_vmap (int or None): The maximum size of a chunk to vectorise over. Lower values use less memory.
            must divide batch_size.
        jit (bool): Whether to use just in time compilation.
        dev_type (str): Wtring specifying the pennylane device type; e.g. 'default.qubit'
        qnode_kwargs (str): The keyword arguments passed to the circuit qnode
        scaling (float): Factor by which to scale the input data.
        backend: qcml backend (a name or a ``Backend``) that runs the circuits
            instead of qcml's own simulator.

    """

    def __init__(
        self,
        n_layers=3,
        n_examples_predict=32,
        convergence_interval=200,
        max_steps=50000,
        learning_rate=0.01,
        batch_size=32,
        max_vmap=4,
        jit=True,
        random_state=42,
        scaling=1.0,
        dev_type="default.qubit",
        qnode_kwargs=None,
        backend=None,
    ):
        # attributes that do not depend on data
        self.n_examples_predict = n_examples_predict
        self.n_layers = n_layers
        self.convergence_interval = convergence_interval
        self.max_steps = max_steps
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.jit = jit
        self.dev_type = dev_type
        self.qnode_kwargs = qnode_kwargs
        self.scaling = scaling
        self.random_state = random_state

        self.max_vmap = max_vmap

        # data-dependant attributes
        # which will be initialised by calling "fit"
        self.backend = backend

    def _qubits_for(self, n_features):
        self.n_features_ = n_features
        return n_features + 1  # +1 to add constant features as described in the plots

    def _embedding(self) -> tuple[Circuit, int]:
        """The gates of ``qml.QAOAEmbedding``, and how many weights they have."""
        n = self.n_qubits_
        pairs = [tuple(pair) for pair in _pattern_wires(range(n), "ring")]
        size = len(pairs) + n
        weights, x = weights_and_data(size * self.n_layers, n - 1)
        data = [("rx", (q,), x[q]) for q in range(n - 1)] + [("h", (n - 1,))]
        gates = list(data)
        for layer in range(self.n_layers):
            some = weights[size * layer : size * (layer + 1)]
            gates += [("rzz", pair, w) for pair, w in zip(pairs, some, strict=False)]
            gates += [("ry", (q,), some[len(pairs) + q]) for q in range(n)]
            gates += data
        return Circuit(n, gates), len(weights)

    def _circuit(self):
        """The embedding of one point, then the inverse embedding of another. All qubits
        are 0 with a probability equal to the overlap of the two states."""
        embedding, n_weights = self._embedding()
        n = self.n_qubits_

        def of_second(gate):
            name, qubits, *angles = gate
            angles = [
                -(Parameter(a.index + n - 1) if a.index >= n_weights else a)
                for a in angles
            ]
            return (name, qubits, *angles)

        back = [of_second(gate) for gate in reversed(embedding.gates)]
        return Circuit(n, [*embedding.gates, *back]), ["0" * n]

    def _simulated(self, circuit, words):
        if is_own(self.backend):
            return _Overlaps(*self._embedding())
        return super()._simulated(circuit, words)

    def _angles(self, params, X, xp):
        """``X`` has pairs of points: its last axes are 2 and the features."""
        pairs = X.reshape(-1, 2 * X.shape[-1])
        weights = params["weights"].reshape(-1)
        weights = xp.broadcast_to(weights, (len(pairs), len(weights)))
        return xp.concatenate([weights, pairs], axis=1)

    def _output(self, means, params, xp):
        return means[:, 0]

    def _output_slopes(self, means, params, slopes):
        return slopes[:, None], {}

    def _loss(self, output, y, params, xp):
        """Cost 1 - D_hs of Lloyd et al. (2020), estimated from random pairs.

        D_hs = 1/2 tr[(rho_A - rho_B)^2] = 1/2 (tr rho_A^2 + tr rho_B^2) - tr rho_A rho_B,
        where rho_A is the average embedded state of class A. Each overlap is
        estimated from pairs of independently sampled points.
        """
        aa, bb, ab = xp.mean(output.reshape(-1, 3), axis=0)
        return 1 - (0.5 * (aa + bb) - ab)

    def _loss_slopes(self, output, y, params):
        n = len(output) // 3
        return np.tile([-0.5, -0.5, 1.0], n) / n, {}

    def initialize_params(self):
        n = self.n_qubits_
        # one weight for each pair of neighbours in the ring and for each qubit
        shape = (self.n_layers, {1: 1, 2: 3}.get(n, 2 * n))
        self.params_ = {"weights": random.normal(self.generate_key(), shape) * 0.1}

    def _fit(self, X, y):
        """Fit the model to data X and labels y.

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)
            y (np.ndarray): Labels of shape (n_samples,)
        """
        self.rng_ = np.random.default_rng(self.random_state)
        self.initialize(X.shape[1], classes=np.unique(y))
        self.scaler = self._new_scaler().fit(X)
        X = self.transform(X)
        A, B = X[y == -1], X[y == 1]
        self._train(A, B, _three_pairs)
        self.params_["examples_-1"] = A
        self.params_["examples_+1"] = B
        # Fixes which examples predictions are compared with.
        self.reference_seed_ = int(self.rng_.integers(1_000_000))
        return self

    def _predict_proba(self, X):
        """Predict label probabilities for data X using a batch of training examples.
        The examples are stored in the parameter dictionary.

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)

        Returns:
            y_pred_proba (np.ndarray): Predicted label probabilities of shape
            (n_samples, n_classes)
        """
        if "examples_-1" not in self.params_:
            raise ValueError("Model cannot predict without fitting to data first.")
        X = self.transform(X)
        A, B = self.params_["examples_-1"], self.params_["examples_+1"]
        n_examples, max_examples = self.n_examples_predict, min(len(A), len(B))
        if n_examples > max_examples:
            warnings.warn(
                f"n_examples_predict={n_examples} is larger than the smallest class; "
                f"using {max_examples}.",
                stacklevel=2,
            )
            n_examples = max_examples
        keys = random.split(random.key(self.reference_seed_))
        examples = np.concatenate(
            [
                some[random.permutation(k, len(some))[:n_examples]]
                for some, k in zip((A, B), keys, strict=True)
            ]
        )
        # each point with each example
        pairs = np.empty((len(X), len(examples), 2, X.shape[1]))
        pairs[:, :, 0], pairs[:, :, 1] = examples, X[:, None]
        weights = {"weights": self.params_["weights"]}
        overlaps = self.forward(weights, pairs.reshape(-1, 2, X.shape[1]))
        closeness = np.asarray(overlaps).reshape(len(X), 2, -1).mean(axis=2)
        return closeness / closeness.sum(axis=1, keepdims=True)
