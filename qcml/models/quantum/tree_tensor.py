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

"""TreeTensorClassifier: a quantum model for scikit-learn.

Source: adapted from XanaduAI/qml-benchmarks, commit 95e5a07e8e9e75ba7e24e67fb32b030112a1309a,
``src/qml_benchmarks/models/tree_tensor.py``, class ``TreeTensorClassifier``.
Differs: the circuit is a qcml :class:`~qcml.circuits.Circuit`, run on qcml's own simulator
or another backend (``backend``); PennyLane and JAX are used only when asked for
(``qnode_kwargs`` defaults to None).
"""

import numpy as np

from qcml.circuits import Circuit
from qcml.models.quantum._circuit_model import (
    _SQUARE,
    CircuitClassifier,
    weights_and_data,
)
from qcml.utils import random


class TreeTensorClassifier(CircuitClassifier):
    r"""
    Tree tensor network classifier from https://arxiv.org/abs/2011.06258v2 (see figure 1)

    This is a variational model where data is amplitude embedded and a trainiable circuit with a tree like
    structure is used for prediction. Due to the tree structure, the number of qubits must be a power of 2.

    In the plots, the data encoding state for a given input x is approximated  using a variational circuit.
    In practice, this means one has to train an encoding circuit for every training and test
    input. Since this is very expensive, we just use the exact amplitude encoded state. If the input data
    dimension is smaller than the state vector dimension, we pad with a value :math:`1/2^{n_qubits}`.

    The classification is performed via a Z measurement on the first qubit plus a trainable bias. Training
    is via the square loss.

    Args:
        learning_rate (float): Initial learning rate for gradient descent.
        batch_size (int): Size of batches used for computing parameter updates.
        convergence_interval (int): The number of loss values to consider to decide convergence.
        max_steps (int): Maximum number of training steps. A warning will be raised if training did not converge.
        random_state (int): Seed used for pseudorandom number generation
        max_vmap (int or None): The maximum size of a chunk to vectorise over. Lower values use less memory.
            must divide batch_size.
        jit (bool): Whether to use just in time compilation.
        scaling (float): Factor by which to scale the input data.
        dev_type (str): string specifying the pennylane device type; e.g. 'default.qubit'
        qnode_kwargs (str): the key word arguments passed to the circuit qnode
        backend: qcml backend (a name or a ``Backend``) that runs the circuits
            instead of qcml's own simulator.
    """

    def _check_n_features(self, n_features):
        if n_features < 2:
            raise ValueError(
                f"TreeTensorClassifier needs at least 2 features, got n_features={n_features}."
            )

    _loads_states = True
    _offset = "bias"

    def __init__(
        self,
        learning_rate=0.01,
        batch_size=32,
        max_steps=10000,
        convergence_interval=200,
        random_state=42,
        max_vmap=None,
        jit=True,
        scaling=1.0,
        dev_type="default.qubit",
        qnode_kwargs=None,
        backend=None,
    ):
        # attributes that do not depend on data
        self.learning_rate = learning_rate
        self.max_steps = max_steps
        self.convergence_interval = convergence_interval
        self.batch_size = batch_size
        self.dev_type = dev_type
        self.jit = jit
        self.qnode_kwargs = qnode_kwargs
        self.scaling = scaling
        self.random_state = random_state

        self.max_vmap = max_vmap

        # data-dependant attributes
        # which will be initialised by calling "fit"
        self.backend = backend

    def _qubits_for(self, n_features):
        # enough qubits for the amplitudes, and a power of 2
        for_amplitudes = int(np.ceil(np.log2(n_features)))
        self.n_qubits = 2 ** int(np.ceil(np.log2(for_amplitudes)))
        return self.n_qubits

    def _circuit(self):
        """The tree tensor QNN from the plots."""
        n = self.n_qubits
        weights, _ = weights_and_data(2 * n - 1, 0)
        left = iter(weights)
        gates = []
        step = 1
        while step < n:
            gates += [("ry", (q,), next(left)) for q in range(0, n, step)]
            gates += [("cx", (q + step, q)) for q in range(0, n, 2 * step)]
            step *= 2
        gates.append(("ry", (0,), next(left)))
        return Circuit(n, gates), ["Z" + "I" * (n - 1)]

    def initialize_params(self):
        # initialise the trainable parameters
        shape = (2 * self.n_qubits - 1,)
        weights = 2 * np.pi * random.uniform(self.generate_key(), shape)
        bias = 0.1 * random.normal(self.generate_key(), (1,))
        self.params_ = {"weights": weights, "bias": bias}

    def _loss(self, output, y, params, xp):
        return xp.mean((output - y) ** 2)

    def _loss_slopes(self, output, y, params):
        return 2 * (output - y) / len(y), {}

    _native_loss = _SQUARE

    def transform(self, X, preprocess=True):
        """
        The feature vectors padded to the next power of 2 and then normalised.

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)
        """
        n_features = X.shape[1]
        X = X * self.scaling

        n_qubits_ae = int(
            np.ceil(np.log2(n_features))
        )  # the num qubits needed to amplitude encode
        n_qubits = 2 ** int(
            np.ceil(np.log2(n_qubits_ae))
        )  # the model needs 2**m qubits, for some m
        max_n_features = 2**n_qubits
        n_padding = max_n_features - n_features
        padding = np.ones(shape=(len(X), n_padding)) / max_n_features

        X_padded = np.c_[X, padding]
        X_normalised = np.divide(
            X_padded, np.expand_dims(np.linalg.norm(X_padded, axis=1), axis=1)
        )
        return X_normalised
