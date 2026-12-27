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
import jax.numpy as jnp
import numpy as np
import optax
import pennylane as qml
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils.validation import check_is_fitted

from qcml.backends.pennylane_device import make_device, qnode_settings
from qcml.kernels.analysis import _warn_if_concentrated
from qcml.kernels.quantum_kernels import separable_kernel
from qcml.utils.model import (
    chunk_vmapped_fn,
    input_scaler,
    make_kernel_classifier,
    train,
)

jax.config.update("jax_enable_x64", True)


class SeparableVariationalClassifier(ClassifierMixin, BaseEstimator):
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
            instead of ``dev_type``; gradients then use the parameter-shift rule.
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
        qnode_kwargs={"interface": "jax"},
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

        if max_vmap is None:
            self.max_vmap = self.batch_size
        else:
            self.max_vmap = max_vmap

        # data-dependant attributes
        # which will be initialised by calling "fit"
        self.params_ = None  # Dictionary containing the trainable parameters
        self.n_qubits_ = None
        self.scaler = None  # data scaler will be fitted on training data
        self.circuit = None
        self.backend = backend

    def __sklearn_is_fitted__(self):
        # params_ exists from the start, as None, until the model is fitted
        return self.params_ is not None

    def generate_key(self):
        return jax.random.PRNGKey(self.rng_.integers(1000000))

    def construct_model(self):

        dev = make_device(self.dev_type, wires=1, backend=self.backend)

        @qml.qnode(dev, **qnode_settings(self.qnode_kwargs, self.backend))
        def single_qubit_circuit(weights, x):
            """
            To avoid using large state vectors we define the circuit for a single qubit and combine
            below to get the full circuit
            """
            for layer in range(self.encoding_layers):
                qml.Rot(
                    weights[layer, 0], weights[layer, 1], weights[layer, 2], wires=0
                )
                qml.RY(x, wires=0)
            qml.Rot(
                weights[self.encoding_layers, 0],
                weights[self.encoding_layers, 1],
                weights[self.encoding_layers, 2],
                wires=0,
            )
            return qml.expval(qml.PauliZ(wires=0))

        self.circuit = single_qubit_circuit

        def circuit(params, x):
            return jnp.mean(
                jnp.array(
                    [
                        single_qubit_circuit(params["weights"][i], x[i])
                        for i in range(self.n_qubits_)
                    ]
                )
            )

        if self.jit and self.backend is None:
            circuit = jax.jit(circuit)
        self.forward = jax.vmap(circuit, in_axes=(None, 0))
        self.chunked_forward = chunk_vmapped_fn(self.forward, 1, self.max_vmap)

        return self.forward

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
        self.initialize_params()
        self.construct_model()

    def initialize_params(self):
        # initialise the trainable parameters
        weights = (
            2
            * jnp.pi
            * jax.random.uniform(
                shape=(self.n_qubits_, self.encoding_layers + 1, 3),
                key=self.generate_key(),
            )
        )

        self.params_ = {"weights": weights}

    def fit(self, X, y):
        """Fit the model to data X and labels y.

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)
            y (np.ndarray): Labels of shape (n_samples,)
        """
        self.rng_ = np.random.default_rng(self.random_state)
        self.initialize(X.shape[1], np.unique(y))

        self.scaler = MinMaxScaler(feature_range=(-np.pi / 2, np.pi / 2))
        self.scaler.fit(X)
        X = self.transform(X)

        optimizer = optax.adam

        def loss_fn(params, X, y):
            # we multiply by 6 because a relevant domain of the sigmoid function is [-6,6]
            vals = self.forward(params, X) * 6
            y = jax.nn.relu(y)  # convert to 0,1
            return jnp.mean(optax.sigmoid_binary_cross_entropy(vals, y))

        if self.jit and self.backend is None:
            loss_fn = jax.jit(loss_fn)
        self.params_ = train(
            self,
            loss_fn,
            optimizer,
            X,
            y,
            self.generate_key,
            convergence_interval=self.convergence_interval,
        )

        return self

    def predict(self, X):
        """Predict labels for data X.

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)

        Returns:
            y_pred (np.ndarray): Predicted labels of shape (n_samples,)
        """
        check_is_fitted(self)
        predictions = self.predict_proba(X)
        mapped_predictions = np.argmax(predictions, axis=1)
        return np.take(self.classes_, mapped_predictions)

    def predict_proba(self, X):
        """Predict label probabilities for data X.

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)

        Returns:
            y_pred_proba (np.ndarray): Predicted label probabilities of shape
            (n_samples, n_classes)
        """
        check_is_fitted(self)
        X = self.transform(X)
        predictions = self.chunked_forward(self.params_, X)
        predictions_2d = np.c_[(1 - predictions) / 2, (1 + predictions) / 2]
        return predictions_2d

    def transform(self, X, preprocess=True):
        """
        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)
        """
        if preprocess:
            if self.scaler is None:
                self.scaler = MinMaxScaler(feature_range=(-np.pi / 2, np.pi / 2))
                self.scaler.fit(X)
            X = self.scaler.transform(X)
        return X * self.scaling


class SeparableKernelClassifier(ClassifierMixin, BaseEstimator):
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
        jit (bool): Not used. The kernel is always JIT-compiled. Kept for
            backward compatibility.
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

    def __init__(
        self,
        encoding_layers=1,
        classifier=None,
        C=1.0,
        jit=True,
        random_state=42,
        scaling=1.0,
        dev_type="default.qubit",
        qnode_kwargs={"interface": "jax", "diff_method": None},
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
        self.params_ = None  # Dictionary containing the trainable parameters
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
