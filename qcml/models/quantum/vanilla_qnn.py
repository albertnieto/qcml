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

"""VanillaQNN: a quantum model for scikit-learn.

Source: adapted from XanaduAI/qml-benchmarks, commit 95e5a07e8e9e75ba7e24e67fb32b030112a1309a,
``src/qml_benchmarks/models/vanilla_qnn.py``, class ``VanillaQNN``.
Differs: the circuit is a qcml :class:`~qcml.circuits.Circuit`, run on qcml's own simulator
or another backend (``backend``); PennyLane and JAX are used only when asked for
(``qnode_kwargs`` defaults to None).
"""

import numpy as np

from qcml.circuits import Circuit
from qcml.models.quantum import _circuit_model
from qcml.models.quantum._circuit_model import (
    CircuitClassifier,
    entangling_layers,
    weights_and_data,
)
from qcml.utils import random


class VanillaQNN(CircuitClassifier):
    """
    A vanilla implementation of a quantum neural network with layer-wise angle embedding and a layered
    variational circuit.

    Args:
        embedding_layers (int): number of times to repeat the embedding circuit structure.
        variational_layers (int): number of layers in the variational part of the circuit.
        learning_rate (float): learning rate for gradient descent.
        batch_size (int): Number of data points to subsample.
        max_vmap (int): The largest size of vmap used (to control memory)
        jit (bool): Whether to use just in time compilation.
        convergence_threshold (float): If loss changes less than this threshold for 10 consecutive steps we stop training.
        max_steps (int): Maximum number of training steps. A warning will be raised if training did not converge.
        dev_type (str): string specifying the pennylane device type; e.g. 'default.qubit'.
        qnode_kwargs (str): the keyword arguments passed to the circuit qnode.
        random_state (int): Seed used for pseudorandom number generation.
        backend: qcml backend (a name or a ``Backend``) that runs the circuits
            instead of qcml's own simulator.
    """

    def __init__(
        self,
        embedding_layers=2,
        variational_layers=3,
        learning_rate=0.01,
        batch_size=32,
        max_vmap=None,
        jit=True,
        max_steps=10000,
        convergence_threshold=1e-6,
        random_state=42,
        scaling=1.0,
        dev_type="default.qubit",
        qnode_kwargs=None,
        backend=None,
    ):
        # attributes that do not depend on data
        self.embedding_layers = embedding_layers
        self.variational_layers = variational_layers
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_steps = max_steps
        self.convergence_threshold = convergence_threshold
        self.batch_size = batch_size
        self.dev_type = dev_type
        self.qnode_kwargs = qnode_kwargs
        self.jit = jit
        self.scaling = scaling
        self.random_state = random_state

        self.max_vmap = max_vmap

        # data-dependant attributes
        # which will be initialised by calling "fit"
        self.backend = backend

    def _circuit(self):
        """Angle embedding (RX per feature, then a ring of CNOTs) repeated
        embedding_layers times, followed by layers of rotations and CZ gates and a Z
        measurement on the first qubit."""
        n = self.n_qubits_
        weights, x = weights_and_data(3 * n * self.variational_layers, n)
        gates = []
        for _ in range(self.embedding_layers):
            gates += [("rx", (q,), x[q]) for q in range(n)]
            if n > 1:
                gates += [("cx", (q, (q + 1) % n)) for q in range(n)]
        gates += entangling_layers(weights, n)
        return Circuit(n, gates), ["Z" + "I" * (n - 1)]

    def initialize_params(self):
        # initialise the trainable parameters
        shape = (self.variational_layers, self.n_qubits_, 3)
        angles = random.uniform(self.generate_key(), shape)
        self.params_ = {"weights": 2 * np.pi * angles}

    _loss = _circuit_model.odds_loss
    _loss_slopes = _circuit_model.odds_loss_slopes
    _native_loss = _circuit_model._ODDS
