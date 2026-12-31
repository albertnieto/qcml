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

"""CircuitCentricClassifier: a quantum model for scikit-learn.

Source: adapted from XanaduAI/qml-benchmarks, commit 95e5a07e8e9e75ba7e24e67fb32b030112a1309a,
``src/qml_benchmarks/models/circuit_centric.py``, class ``CircuitCentricClassifier``.
Differs: the circuit is a qcml :class:`~qcml.circuits.Circuit`, run on qcml's own simulator
or another backend (``backend``); PennyLane and JAX are used only when asked for
(``qnode_kwargs`` defaults to None).
"""

import numpy as np

from qcml.circuits import Circuit
from qcml.models.quantum._circuit_model import (
    _HALF_SQUARE,
    CircuitClassifier,
    entangling_layers,
    weights_and_data,
)
from qcml.utils import random


class CircuitCentricClassifier(CircuitClassifier):
    r"""
    The circuit-centric classifier of Schuld, Bocharov, Svore and Wiebe,
    arXiv:1804.00633, with the choices of Xanadu's ``qml-benchmarks``. It differs from
    the paper: the two-qubit gates are plain controlled-NOTs, not trainable controlled
    rotations (the layers are those of PennyLane's ``StronglyEntanglingLayers``), and the
    padding value is ``1/len(x)``. ``qml-benchmarks`` links arXiv:1804.03680, which is
    another paper (Grant et al., hierarchical quantum classifiers).

    Uses amplitude encoding as the data embedding, but implements several
    copies of the initial state. The data vector :math:`x` of size :math:`N`
    gets padded to the next power of 2 by values :math:`1/len(\tilde{x})`
    (so that the new data vector :math:`\tilde{x}` has length :math:`2^n > N`).
    The padded vector gets normalised to :math:`\bar{\tilde{x}}`, and
    embedded into the amplitudes of several copies of :math:`n`-qubit
    quantum states. Altogether, the variational circuit acts on a quantum
    state of amplitudes :math:`\bar{\tilde{x}} \otimes \bar{\tilde{x}} \otimes ...`.

    The total number of qubits :math:`d\lceil \log(n_features) \rceil` of
    this model depends on the number of features :math:`N` and the number
    of copies :math:`d`.

    The variational part of the circuit uses general single qubit rotations
    as trainable gates. Each layer in the ansatz first applies a rotation
    to each qubit, and then controlled-NOT gates connecting each qubit
    :math:`i` to qubit :math:`i+r \text{mod } n`, where :math:`r` repeatedly runs
    through the range :math:`[0,...,n-1]`. The number of layers in the
    ansatz is a hyperparameter of the model.

    The result of the model is the sigma-z expectation of the first qubit,
    plus a trainable scalar bias. Training is via the square loss.

    Args:
        n_input_copies (int): Number of copies of the amplitude embedded
            state to produce.
        n_layers (int): Number of layers in the variational ansatz.
        convergence_interval (int): The number of loss values to consider to decide convergence.
        max_steps (int): Maximum number of training steps. A warning will
            be raised if training did not converge.
        learning_rate (float): Initial learning rate for gradient descent.
        batch_size (int): Size of batches used for computing parameter updates.
        max_vmap (int or None): The maximum size of a chunk to vectorise over. Lower values use less memory.
            must divide batch_size.
        jit (bool): Whether to use just in time compilation.
        dev_type (str): Pennylane device type; e.g. 'default.qubit'.
        qnode_kwargs (str): Keyword arguments for the circuit qnode.
        scaling (float): Factor by which to scale the input data.
        random_state (int): Seed used for pseudorandom number generation.
        backend: qcml backend (a name or a ``Backend``) that runs the circuits
            instead of qcml's own simulator.
    """

    _loads_states = True
    _offset = "b"

    def __init__(
        self,
        n_input_copies=2,
        n_layers=4,
        convergence_interval=200,
        max_steps=10000,
        learning_rate=0.001,
        batch_size=32,
        max_vmap=None,
        jit=True,
        scaling=1.0,
        random_state=42,
        dev_type="default.qubit",
        qnode_kwargs=None,
        backend=None,
    ):
        # attributes that do not depend on data
        self.n_input_copies = n_input_copies
        self.n_layers = n_layers
        self.convergence_interval = convergence_interval
        self.max_steps = max_steps
        self.learning_rate = learning_rate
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

    def _qubits_for(self, n_features):
        return self.n_input_copies * int(np.ceil(np.log2(n_features)))

    def _circuit(self):
        n = self.n_qubits_
        weights, _ = weights_and_data(3 * n * self.n_layers, 0)
        return Circuit(n, entangling_layers(weights, n, "cx")), ["Z" + "I" * (n - 1)]

    def _starts(self, X, xp):
        """``n_input_copies`` copies of each sample side by side."""
        states = X
        for _ in range(self.n_input_copies - 1):
            states = xp.einsum("ri,rj->rij", states, X).reshape(len(X), -1)
        return states

    def initialize_params(self):
        # initialise the trainable parameters
        shape = (self.n_layers, self.n_qubits_, 3)
        weights = random.uniform(self.generate_key(), shape, 0.0, 2 * np.pi)
        self.params_ = {"weights": weights, "b": np.array(0.01)}

    def _loss(self, output, y, params, xp):
        return 0.5 * xp.mean((output - y) ** 2)

    def _loss_slopes(self, output, y, params):
        return (output - y) / len(y), {}

    _native_loss = _HALF_SQUARE

    def transform(self, X, preprocess=False):
        """
        The feature vectors padded to the next power of 2 and then normalised.

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)
        """
        n_features = X.shape[1]
        X = X * self.scaling

        n_qubits_per_copy = int(np.ceil(np.log2(n_features)))
        max_n_features = 2**n_qubits_per_copy
        n_padding = max_n_features - n_features
        padding = np.ones(shape=(len(X), n_padding)) / max_n_features

        X_padded = np.c_[X, padding]
        X_normalised = np.divide(
            X_padded, np.expand_dims(np.linalg.norm(X_padded, axis=1), axis=1)
        )
        return X_normalised
