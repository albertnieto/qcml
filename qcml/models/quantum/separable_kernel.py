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

"""SeparableKernelClassifier: a quantum model for scikit-learn.

Source: adapted from XanaduAI/qml-benchmarks, commit 95e5a07e8e9e75ba7e24e67fb32b030112a1309a,
``src/qml_benchmarks/models/separable.py``, class ``SeparableKernelClassifier``.
Differs: the circuit is a qcml :class:`~qcml.circuits.Circuit`, run on qcml's own simulator
or another backend (``backend``); PennyLane and JAX are used only when asked for
(``qnode_kwargs`` defaults to None).
"""

import time

import numpy as np

from qcml.kernels.analysis import _warn_if_concentrated
from qcml.kernels.quantum_kernels import separable_kernel
from qcml.models.quantum._base import QuantumClassifier
from qcml.utils.model import input_scaler, make_kernel_classifier


class SeparableKernelClassifier(QuantumClassifier):
    r"""
    A kernel model that uses a separable embedding. The embedding consists of layers of fixed single qubit X
    rotations by an angle :math:`pi/4` on the Bloch sphere and single qubit Y rotation data encoding gates.

    The kernel is given by

    .. math::
        k(x,x')=\vert\langle 0 \vert U^\dagger(x')U(x)\vert 0 \rangle\vert^2


    Args:
        encoding_layers (int): number of layers in the data encoding circuit.
        classifier: ``None`` or ``"svc"`` (default SVC), ``"perceptron"``, or a scikit-learn
            estimator that accepts a precomputed kernel matrix. It is cloned on every ``fit``.
        C (float): regularization parameter for the SVC. Lower values imply stronger regularization.
        jit (bool): Not used. Kept for backward compatibility.
        random_state (int): Seed used for pseudorandom number generation.
        dev_type (str): Not used: the kernel of a product state is computed
            directly. Kept for backward compatibility.
        qnode_kwargs (dict): Not used. Kept for backward compatibility.
        scaling (float): Factor by which to scale the input data.
        rescale (bool): ``True`` (default) first maps every feature of the training
            data to ``[-pi/2, pi/2]``, as in Bowles et al. (2024). This undoes a
            scaling of single features done before the model. ``False`` uses the
            features as they are; choose it to tune the scaling outside the model, for example with
            ``feature_scaling`` in :func:`qcml.bench.run_benchmark`.
        backend: qcml backend (a name or a ``Backend``) that runs the circuits
            instead of ``dev_type``; gradients then use the parameter-shift rule.
    """

    _compiled = ()

    def _rebuild(self):
        pass

    def __init__(
        self,
        encoding_layers=1,
        classifier=None,
        C=1.0,
        jit=True,
        random_state=42,
        scaling=1.0,
        dev_type="default.qubit",
        qnode_kwargs=None,
        rescale=True,
        backend=None,
    ):
        # attributes that do not depend on data
        self.encoding_layers = encoding_layers
        self.dev_type = dev_type
        self.qnode_kwargs = qnode_kwargs
        self.jit = jit
        self.classifier = classifier
        self.C = C
        self.scaling = scaling
        self.random_state = random_state
        self.rescale = rescale

        # data-dependant attributes
        # which will be initialised by calling "fit"
        self.backend = backend

    def precompute_kernel(self, X1, X2):
        """Compute the kernel matrix ``K[i, j] = k(X1[i], X2[j])``.

        Uses :func:`qcml.kernels.quantum_kernels.separable_kernel`. The state is
        a product state, so the overlap is the product of single-qubit overlaps.

        Args:
            X1 (np.ndarray): First data set, shape ``(n1, n_features)``.
            X2 (np.ndarray): Second data set, shape ``(n2, n_features)``.

        Returns:
            np.ndarray: Kernel matrix of shape ``(n1, n2)``.
        """
        return np.asarray(
            separable_kernel.gram_matrix(
                X1, X2, encoding_layers=self.encoding_layers, backend=self.backend
            )
        )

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
        self.params_ = {}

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

        self.scaler = input_scaler(self.rescale)
        self.scaler.fit(X)
        X = self.transform(X)

        self.params_ = {"x_train": X}
        kernel_matrix = self.precompute_kernel(X, X)
        _warn_if_concentrated(kernel_matrix)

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
