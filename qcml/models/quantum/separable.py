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

"""SeparableVariationalClassifier: a quantum model for scikit-learn.

Source: adapted from XanaduAI/qml-benchmarks, commit 95e5a07e8e9e75ba7e24e67fb32b030112a1309a,
``src/qml_benchmarks/models/separable.py``, class ``SeparableVariationalClassifier``.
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


class SeparableVariationalClassifier(CircuitClassifier):
    r"""
    Variational model that uses only separable operations (i.e. there is no entanglement in the model). The circuit
    consists of layers of encoding gates and parameterised unitaries followed by measurement of an observable.

    Each encoding layer consists of a trainiable arbitrary qubit rotation on each qubit followed by
    a product angle embedding of the input data, using RY gates. A final layer of trainable qubit rotations is
    applied at the end of the circuit.

    The obserable O is the mean value of Pauli Z observables on each of the output qubits. The value of this
    observable is used to predict the probability for class 1 as :math:`P(+1)=\sigma(6\langle O \rangle)`
    where :math`\sigma` is the logistic funciton. The model is then fit using the cross entropy loss.

    Args:
        encoding_layers (int): number of layers in the data encoding circuit.
        learning_rate (float): learning rate for gradient descent.
        batch_size (int): Size of batches used for computing parameter updates.
        max_vmap (int or None): The maximum size of a chunk to vectorise over. Lower values use less memory.
            must divide batch_size.
        jit (bool): Whether to use just in time compilation.
        convergence_interval (int): The number of loss values to consider to decide convergence.
        max_steps (int): Maximum number of training steps. A warning will be raised if training did not converge.
        dev_type (str): string specifying the pennylane device type; e.g. 'default.qubit'.
        qnode_kwargs (str): the keyword arguments passed to the circuit qnode.
        random_state (int): Seed used for pseudorandom number generation
        backend: qcml backend (a name or a ``Backend``) that runs the circuits
            instead of qcml's own simulator.
    """

    def __init__(
        self,
        encoding_layers=1,
        learning_rate=0.001,
        batch_size=32,
        max_vmap=None,
        jit=True,
        max_steps=10000,
        random_state=42,
        scaling=1.0,
        convergence_interval=200,
        dev_type="default.qubit",
        qnode_kwargs=None,
        backend=None,
    ):
        # attributes that do not depend on data
        self.encoding_layers = encoding_layers
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_steps = max_steps
        self.dev_type = dev_type
        self.qnode_kwargs = qnode_kwargs
        self.jit = jit
        self.convergence_interval = convergence_interval
        self.scaling = scaling
        self.random_state = random_state

        self.max_vmap = max_vmap

        # data-dependant attributes
        # which will be initialised by calling "fit"
        self.backend = backend

    @property
    def _copies(self):
        """One circuit per qubit: without entanglement no larger state is needed."""
        return self.n_qubits_

    def _circuit(self):
        """The circuit of one qubit."""
        weights, (x,) = weights_and_data(3 * (self.encoding_layers + 1), 1)
        gates = []
        for layer in range(self.encoding_layers):
            gates += entangling_layers(weights[3 * layer : 3 * layer + 3], 1)
            gates.append(("ry", (0,), x))
        gates += entangling_layers(weights[-3:], 1)
        return Circuit(1, gates), ["Z"]

    def initialize_params(self):
        # initialise the trainable parameters
        shape = (self.n_qubits_, self.encoding_layers + 1, 3)
        angles = random.uniform(self.generate_key(), shape)
        self.params_ = {"weights": 2 * np.pi * angles}

    _loss = _circuit_model.odds_loss
    _loss_slopes = _circuit_model.odds_loss_slopes
    _native_loss = _circuit_model._ODDS
