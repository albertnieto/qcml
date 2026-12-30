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

import numpy as np

from qcml.circuits import Circuit
from qcml.kernels.quantum_kernels import _backend_gram, _fidelity_gram, _way
from qcml.models.quantum._base import QuantumClassifier
from qcml.utils.circuits import _pattern_wires
from qcml.utils.model import input_scaler, make_kernel_classifier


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
    classifier SVC. A simulator runs one circuit for each data sample. A real device runs
    one for each pair of samples, which is only possible for small datasets.

    Args:
        classifier: ``None`` or ``"svc"`` (default SVC), ``"perceptron"``, or a scikit-learn
            estimator that accepts a precomputed kernel matrix. It is cloned on every ``fit``.
        repeats (int): number of times the IQP structure is repeated in the embedding circuit.
        C (float): regularization parameter for SVC. Lower values imply stronger regularization.
        jit (bool): Has no effect; kept for old code.
        dev_type (str): string specifying the pennylane device type; e.g. 'default.qubit'.
        max_vmap (int or None): Has no effect; kept for old code.
        qnode_kwargs (str): Has no effect; kept for old code.
        scaling (float): Factor by which to scale the input data.
        random_state (int): seed used for reproducibility.
        rescale (bool): ``True`` (default) first maps every feature of the training
            data to ``[-pi/2, pi/2]``, as in Bowles et al. (2024). This undoes a
            scaling of single features done before the model. ``False`` uses the
            features as they are; choose it to tune the scaling outside the model, for example with
            ``feature_scaling`` in :func:`qcml.bench.run_benchmark`.
        backend: qcml backend (a name or a ``Backend``) that runs the circuits
            instead of qcml's own simulator.
    """

    _compiled = ()

    def _rebuild(self):
        """Nothing is compiled."""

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

    def _circuit_of(self, x) -> Circuit:
        """The embedding circuit of a data point (or of a column for each feature)."""
        n = self.n_qubits_
        # A ring of two qubits has one pair, and one qubit has none.
        pairs = _pattern_wires(range(n), "ring")
        gates = []
        for rotations, ring in self.ansatz_params_:
            for q in range(n):
                gates += [("h", (q,)), ("rz", (q,), x[q]), ("ry", (q,), rotations[q])]
            gates += [
                ("crz", tuple(pair), angle)
                for pair, angle in zip(pairs, ring, strict=False)
            ]
        return Circuit(n, gates)

    def precompute_kernel(self, X1, X2):
        """
        compute the kernel matrix relative to data sets X1 and X2
        Args:
            X1 (np.array): first dataset of input vectors
            X2 (np.array): second dataset of input vectors
        Returns:
            kernel_matrix (np.array): matrix of size (len(X1),len(X2)) with elements K(x_1,x_2)
        """
        way = _way(X1, X2, self.backend, self.dev_type)
        if way is not None:
            return _backend_gram(way, self._circuit_of, X1, X2)
        from qcml.kernels._quantum_jax import circuit_states

        states = [circuit_states(self._circuit_of, X, self.dev_type) for X in (X1, X2)]
        return np.asarray(_fidelity_gram(*states))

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
