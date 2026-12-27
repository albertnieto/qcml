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

import time

import jax
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from qcml.kernels.analysis import _warn_if_concentrated
from qcml.kernels.quantum_kernels import iqp_embedding_kernel
from qcml.utils.model import input_scaler, make_kernel_classifier

jax.config.update("jax_enable_x64", True)


class IQPKernelClassifier(ClassifierMixin, BaseEstimator):
    r"""
    Kernel version of the IQP classifier (Havlíček et al., 2019, arXiv:1804.11326;
    Bowles et al., 2024, arXiv:2403.07059, Appendix C.9).
    The kernel function is given by

    .. math::
        k(x,x')=\vert\langle 0 \vert U^\dagger(x')U(x)\vert 0 \rangle\vert^2

    where :math:`U(x)` is an IQP circuit implemented via Pennylane's `IQPEmbedding`.

    We precompute the kernel matrix from the data directly, and pass it to scikit-learn's support vector
    classifier SVC. This  allows us to benefit from JAX parallelisation when computing the kernel
    matrices.

    Every data point is simulated once and the kernel matrix is built from the
    overlaps of the resulting state vectors, which gives the same values as running
    the overlap circuit for every pair.

    Args:
        classifier: ``None`` or ``"svc"`` (default SVC), ``"perceptron"``, or a scikit-learn
            estimator that accepts a precomputed kernel matrix. It is cloned on every ``fit``.
        repeats (int): number of times the IQP structure is repeated in the embedding circuit.
        feature_map (str): ``"pennylane"`` (``qml.IQPEmbedding``, as in Bowles et al.)
            or ``"havlicek"`` (the exact feature map of Havlíček et al., 2019). See
            :func:`qcml.kernels.quantum_kernels.iqp_embedding_kernel`.
        C (float): regularization parameter for SVC. Lower values imply stronger regularization.
        jit (bool): Not used. The kernel is always JIT-compiled. Kept so that
            existing hyperparameter grids keep working.
        dev_type (str): PennyLane device used to simulate the states.
        max_vmap (int or None): Not used. Kept for backward compatibility.
        qnode_kwargs (dict): Not used. Kept for backward compatibility.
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

    def __init__(
        self,
        classifier=None,
        repeats=2,
        C=1.0,
        feature_map="pennylane",
        jit=False,
        random_state=42,
        scaling=1.0,
        max_vmap=250,
        dev_type="default.qubit",
        qnode_kwargs={"interface": "jax-jit", "diff_method": None},
        rescale=True,
        backend=None,
    ):
        # attributes that do not depend on data
        self.repeats = repeats
        self.feature_map = feature_map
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
        self.params_ = None
        self.n_qubits_ = None
        self.scaler = None  # data scaler will be fitted on training data
        self.circuit = None
        self.backend = backend

    def __sklearn_is_fitted__(self):
        # params_ exists from the start, as None, until the model is fitted
        return self.params_ is not None

    def generate_key(self):
        return jax.random.PRNGKey(self.rng_.integers(1000000))

    def precompute_kernel(self, X1, X2):
        """Compute the kernel matrix ``K[i, j] = k(X1[i], X2[j])``.

        Uses :func:`qcml.kernels.quantum_kernels.iqp_embedding_kernel`, which
        simulates every data point once and then takes the overlaps of the
        states.

        Args:
            X1 (np.ndarray): First data set, shape ``(n1, n_features)``.
            X2 (np.ndarray): Second data set, shape ``(n2, n_features)``.

        Returns:
            np.ndarray: Kernel matrix of shape ``(n1, n2)``.
        """
        return np.asarray(
            iqp_embedding_kernel.gram_matrix(
                X1,
                X2,
                repeats=self.repeats,
                feature_map=self.feature_map,
                dev_type=self.dev_type,
                backend=self.backend,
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

    def fit(self, X, y):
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

    def predict(self, X):
        """Predict labels for data X.

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)

        Returns:
            y_pred (np.ndarray): Predicted labels of shape (n_samples,)
        """
        check_is_fitted(self)
        X = self.transform(X)
        kernel_matrix = self.precompute_kernel(X, self.params_["x_train"])
        return self.classifier_.predict(kernel_matrix)

    def predict_proba(self, X):
        """Predict label probabilities for data X.
        note that this may be inconsistent with predict; see the sklearn docummentation for details.

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)

        Returns:
            y_pred_proba (np.ndarray): Predicted label probabilities of shape
            (n_samples, n_classes)
        """

        check_is_fitted(self)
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
