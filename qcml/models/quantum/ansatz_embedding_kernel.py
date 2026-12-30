# Copyright 2024 Albert Nieto

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import time

import jax
import jax.numpy as jnp
import numpy as np
import pennylane as qml

from qcml.backends.base import circuit_backend
from qcml.backends.pennylane_device import make_device, qnode_settings
from qcml.backends.recorded import model_qnode
from qcml.models.quantum._base import QuantumClassifier
from qcml.utils.circuits import broadcast
from qcml.utils.model import chunk_vmapped_fn, input_scaler, make_kernel_classifier

jax.config.update("jax_enable_x64", True)


class AnsatzEmbeddingKernel(QuantumClassifier):
    r"""
    Kernel version of the classifier from https://arxiv.org/pdf/1804.11326v2.pdf.
    The kernel function is given by

    .. math::
        k(x,x')=\vert\langle 0 \vert U^\dagger(x')U(x)\vert 0 \rangle\vert^2

    where :math:`U(x)` repeats a layer of Hadamard gates, :math:`R_Z(x_i)` for every
    feature, :math:`R_Y` rotations and a ring of controlled :math:`R_Z` gates. The
    angles of the last two are random: ``fit`` draws them once from ``random_state``
    and keeps them in ``ansatz_params_``, so training and prediction use the same
    kernel.

    We precompute the kernel matrix from the data directly, and pass it to scikit-learn's support vector
    classifier SVC. This  allows us to benefit from JAX parallelisation when computing the kernel
    matrices.

    The model requires evaluating a number of circuits given by the square of the number of data
    samples, and is therefore only appropriate for relatively small datasets.

    Args:
        classifier: ``None`` or ``"svc"`` (default SVC), ``"perceptron"``, or a scikit-learn
            estimator that accepts a precomputed kernel matrix. It is cloned on every ``fit``.
        repeats (int): number of times the IQP structure is repeated in the embedding circuit.
        C (float): regularization parameter for SVC. Lower values imply stronger regularization.
        jit (bool): Whether to use just in time compilation.
        dev_type (str): string specifying the pennylane device type; e.g. 'default.qubit'.
        max_vmap (int or None): The maximum size of a chunk to vectorise over. Lower values use less memory.
            must divide batch_size.
        qnode_kwargs (str): the key word arguments passed to the circuit qnode.
        scaling (float): Factor by which to scale the input data.
        random_state (int): seed used for reproducibility.
        rescale (bool): ``True`` (default) first maps every feature of the training
            data to ``[-pi/2, pi/2]``, as in Bowles et al. (2024). This undoes a
            scaling of single features done before the model. ``False`` uses the
            features as they are; choose it to tune the scaling outside the model, for example with
            ``feature_scaling`` in :func:`qcml.bench.run_benchmark`.
        backend: qcml backend (a name or a ``Backend``) that runs the circuits
            instead of ``dev_type``; gradients then use the parameter-shift rule.
    """

    _compiled = ("circuit", "batched_circuit")

    def _rebuild(self):
        self.construct_circuit()

    #: Used when ``qnode_kwargs`` is None.
    _qnode_defaults = {"interface": "jax-jit", "diff_method": None}

    def __init__(
        self,
        classifier=None,
        repeats=2,
        C=1.0,
        jit=False,
        random_state=42,
        scaling=1.0,
        max_vmap=250,
        dev_type="default.qubit",
        qnode_kwargs=None,
        rescale=True,
        backend=None,
    ):
        # attributes that do not depend on data
        self.repeats = repeats
        self.C = C
        self.jit = jit
        self.max_vmap = max_vmap

        self.classifier = classifier

        self.dev_type = dev_type
        self.qnode_kwargs = qnode_kwargs
        self.scaling = scaling
        self.random_state = random_state
        self.rescale = rescale

        # data-dependant attributes
        # which will be initialised by calling "fit"
        self.backend = backend

    def generate_key(self):
        return jax.random.PRNGKey(self.rng_.integers(1000000))

    def construct_circuit(self):
        def layer(x, params, wires, i0=0, inc=1):
            """Building block of the embedding ansatz"""
            i = i0
            for j, wire in enumerate(wires):
                qml.Hadamard(wires=[wire])
                qml.RZ(x[i % len(x)], wires=[wire])
                i += inc
                qml.RY(params[0, j], wires=[wire])
            # A ring of two qubits has one pair, and one qubit has none.
            n_pairs = len(wires) if len(wires) > 2 else len(wires) - 1
            if n_pairs:
                broadcast(
                    unitary=qml.CRZ,
                    pattern="ring",
                    wires=wires,
                    parameters=params[1][:n_pairs],
                )

        def ansatz(x, params, wires):
            """The embedding ansatz"""
            for j, layer_params in enumerate(params):
                layer(x, layer_params, wires, i0=j * len(wires))

        num_wires = self.n_qubits_

        dev = make_device(
            self.dev_type, wires=num_wires, backend=circuit_backend(self.backend)
        )
        wires = dev.wires.tolist()

        @model_qnode(
            dev,
            **qnode_settings(
                self.qnode_kwargs or self._qnode_defaults, circuit_backend(self.backend)
            ),
        )
        def kernel_circuit(x):
            params = self.ansatz_params_
            ansatz(x[: self.n_qubits_], params, wires=wires)
            adjoint_ansatz = qml.adjoint(ansatz)
            adjoint_ansatz(x[self.n_qubits_ :], params, wires=wires)
            return qml.probs(wires=wires)

        self.circuit = kernel_circuit

        if self.jit and circuit_backend(self.backend) is None:
            kernel_circuit = jax.jit(kernel_circuit)
        return kernel_circuit

    def precompute_kernel(self, X1, X2):
        """
        compute the kernel matrix relative to data sets X1 and X2
        Args:
            X1 (np.array): first dataset of input vectors
            X2 (np.array): second dataset of input vectors
        Returns:
            kernel_matrix (np.array): matrix of size (len(X1),len(X2)) with elements K(x_1,x_2)
        """
        dim1 = len(X1)
        dim2 = len(X2)

        # concatenate all pairs of vectors
        Z = jnp.array(
            [np.concatenate((X1[i], X2[j])) for i in range(dim1) for j in range(dim2)]
        )

        circuit = self.construct_circuit()
        self.batched_circuit = chunk_vmapped_fn(
            jax.vmap(circuit, 0), start=0, max_vmap=self.max_vmap or self.batch_size
        )
        kernel_values = self.batched_circuit(Z)[:, 0]

        # reshape the values into the kernel matrix
        kernel_matrix = np.reshape(kernel_values, (dim1, dim2))

        return kernel_matrix

    def initialize(self, n_features, classes=None):
        """Initialize attributes that depend on the number of features and the class labels.

        Args:
            n_features (int): Number of features that the classifier expects
            classes (array-like): class labels that the classifier expects
        """
        if classes is None:
            classes = [-1, 1]

        self.classes_ = classes
        self.n_classes_ = len(self.classes_)
        if self.n_classes_ != 2 or 1 not in self.classes_ or -1 not in self.classes_:
            raise ValueError(
                f"{type(self).__name__} supports binary labels -1 and 1, "
                f"got {list(self.classes_)}."
            )

        self.n_qubits_ = n_features

        self.construct_circuit()

    def _fit(self, X, y):
        """Fit the model to data X and labels y. Uses sklearn's SVM classifier

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)
            y (np.ndarray): Labels of shape (n_samples,)
        """
        self.rng_ = np.random.default_rng(self.random_state)

        self.classifier_ = make_kernel_classifier(
            self.classifier, C=self.C, random_state=int(self.rng_.integers(1_000_000))
        )

        self.initialize(X.shape[1], np.unique(y))
        # One set of angles for the whole model: training and prediction must use
        # the same kernel.
        self.ansatz_params_ = self.rng_.uniform(
            0, 2 * np.pi, (self.repeats, 2, self.n_qubits_)
        )

        self.scaler = input_scaler(self.rescale)
        self.scaler.fit(X)
        X = self.transform(X)

        self.params_ = {"x_train": X}
        kernel_matrix = self.precompute_kernel(X, X)

        start = time.time()
        self.classifier_.fit(kernel_matrix, y)
        end = time.time()
        self.training_time_ = end - start

        return self

    def _predict(self, X):
        """Predict labels for data X.

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)

        Returns:
            y_pred (np.ndarray): Predicted labels of shape (n_samples,)
        """
        X = self.transform(X)
        kernel_matrix = self.precompute_kernel(X, self.params_["x_train"])
        return self.classifier_.predict(kernel_matrix)

    def _predict_proba(self, X):
        """Predict label probabilities for data X.
        note that this may be inconsistent with predict; see the sklearn docummentation for details.

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)

        Returns:
            y_pred_proba (np.ndarray): Predicted label probabilities of shape
            (n_samples, n_classes)
        """

        if "x_train" not in self.params_:
            raise ValueError("Model cannot predict without fitting to data first.")

        X = self.transform(X)
        kernel_matrix = self.precompute_kernel(X, self.params_["x_train"])
        return self.classifier_.predict_proba(kernel_matrix)

    def transform(self, X, preprocess=True):
        """
        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)
        """
        if preprocess:
            if self.scaler is None:
                # if the model is unfitted, initialise the scaler here
                self.scaler = input_scaler(self.rescale)
                self.scaler.fit(X)
            X = self.scaler.transform(X)

        return X * self.scaling
