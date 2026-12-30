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

"""IQPVariationalClassifier: a quantum model for scikit-learn.

Source: adapted from XanaduAI/qml-benchmarks, commit 95e5a07e8e9e75ba7e24e67fb32b030112a1309a,
``src/qml_benchmarks/models/iqp_variational.py``, class ``IQPVariationalClassifier``.
Differs: the circuit is a qcml :class:`~qcml.circuits.Circuit`, run on qcml's own simulator
or another backend (``backend``); PennyLane and JAX are used only when asked for
(``qnode_kwargs`` defaults to None).
"""

import itertools

import numpy as np

from qcml.circuits import Circuit
from qcml.models.quantum._circuit_model import (
    _WRONG,
    CircuitClassifier,
    entangling_layers,
    weights_and_data,
)
from qcml.utils import random


class IQPVariationalClassifier(CircuitClassifier):
    r"""
    Variational verison of the classifier from https://arxiv.org/pdf/1804.11326v2.pdf.
    The model is a standard variational quantum classifier

    .. math::

        f(x)=\langle 0 \vert U^\dagger(x)V^\dagger(\theta) H V(\theta)U(x)\vert 0 \rangle

    where the data embedding unitary :math:`U(x)` is based on an IQP circuit stucture and implemented via
    pennylane.IQPEmbedding, and the trainable unitay :math:`V(\theta)` is implemented via
    pennylane.StronglyEntanglingLayers.

    The model is trained using a linear loss function equivalent to the probability of incorrect classification.

    Args:
        repeats (int): Number of times to repeat the IQP embedding circuit structure.
        n_layers (int): Number of layers in the variational part of the circuit.
        learning_rate (float): Learning rate for gradient descent.
        batch_size (int): Size of batches used for computing paraemeter updates.
        max_vmap (int or None): The maximum size of a chunk to vectorise over. Lower values use less memory.
            must divide batch_size.
        jit (bool): Whether to use just in time compilation.
        convergence_threshold (float): If loss changes less than this threshold for 10 consecutive steps we stop training.
        max_steps (int): Maximum number of training steps. A warning will be raised if training did not converge.
        dev_type (str): string specifying the pennylane device type; e.g. 'default.qubit'.
        qnode_kwargs (str): the keyword arguments passed to the circuit qnode.
        random_state (int): Seed used for pseudorandom number generation.
        backend: qcml backend (a name or a ``Backend``) that runs the circuits
            instead of qcml's own simulator.
    """

    def _check_n_features(self, n_features):
        if n_features < 2:
            raise ValueError(
                "IQPVariationalClassifier measures two qubits, one per feature, so "
                f"it needs at least 2 features, got {n_features}."
            )

    def __init__(
        self,
        repeats=1,
        n_layers=10,
        learning_rate=0.001,
        batch_size=32,
        max_vmap=None,
        jit=True,
        max_steps=10000,
        convergence_interval=200,
        random_state=42,
        scaling=1.0,
        dev_type="default.qubit",
        qnode_kwargs=None,
        backend=None,
    ):
        # attributes that do not depend on data
        self.repeats = repeats
        self.n_layers = n_layers
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_steps = max_steps
        self.convergence_interval = convergence_interval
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
        """The variational circuit from the plots. Uses an IQP data embedding.
        We use the same observable as in the plots."""
        n = self.n_qubits_
        pairs = list(itertools.combinations(range(n), 2))
        weights, x = weights_and_data(3 * n * self.n_layers, n + len(pairs))
        gates = []
        for _ in range(self.repeats):
            gates += [("h", (q,)) for q in range(n)]
            gates += [("rz", (q,), x[q]) for q in range(n)]
            gates += [("rzz", pair, x[n + k]) for k, pair in enumerate(pairs)]
        gates += entangling_layers(weights, n)
        return Circuit(n, gates), ["ZZ" + "I" * (n - 2)]

    def _angles(self, params, X, xp):
        """The trained angles, the features and the product of each pair."""
        left, right = np.triu_indices(X.shape[1], 1)
        data = xp.concatenate([X, X[:, left] * X[:, right]], axis=1)
        return super()._angles(params, data, xp)

    def initialize_params(self):
        # initialise the trainable parameters
        shape = (self.n_layers, self.n_qubits_, 3)
        angles = random.uniform(self.generate_key(), shape)
        self.params_ = {"weights": 2 * np.pi * angles}

    def _loss(self, output, y, params, xp):
        return xp.mean(1 - output * y) / 2  # the probability of a wrong classification

    def _loss_slopes(self, output, y, params):
        return -y / 2 / len(y), {}

    _native_loss = _WRONG
