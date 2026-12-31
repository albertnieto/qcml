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

"""QuantumKitchenSinks: a quantum model for scikit-learn.

Source: adapted from XanaduAI/qml-benchmarks, commit 95e5a07e8e9e75ba7e24e67fb32b030112a1309a,
``src/qml_benchmarks/models/quantum_kitchen_sinks.py``, class ``QuantumKitchenSinks``.
Differs: the circuit is a qcml :class:`~qcml.circuits.Circuit`, run on qcml's own simulator
or another backend (``backend``); PennyLane and JAX are used only when asked for
(``qnode_kwargs`` defaults to None).
"""

import time
from hashlib import blake2b

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.utils.extmath import softmax

from qcml.backends import get_backend
from qcml.backends.base import circuit_backend
from qcml.circuits import Circuit, Parameter
from qcml.models.quantum._base import QuantumClassifier
from qcml.utils import random
from qcml.utils.circuits import _pattern_wires

_NUMBERS_AT_ONCE = 1 << 22  # numbers in the states calculated together


def _unregularised_logistic_regression():
    """LogisticRegression without regularisation, for any scikit-learn >= 1.4.

    scikit-learn 1.10 replaced ``C`` by ``alpha = 1 / C``; older versions only
    have ``C``.
    """
    if "alpha" in LogisticRegression().get_params():
        return LogisticRegression(alpha=0.0, solver="lbfgs", tol=1e-3)
    return LogisticRegression(C=np.inf, solver="lbfgs", tol=1e-3)


class QuantumKitchenSinks(QuantumClassifier):
    r"""
    Quantum kitchen sinks model classical data classification.

    Based on: https://arxiv.org/pdf/1806.08321.pdf

    Every point and episode is measured once, so the features carry shot noise; use more
    ``n_episodes`` for classes that are close.

    The quantum computer is used to generate random feature vectors which are
    fed to a linear classifier that we implement using scikit-learn's LogisticRegression (note logistic
    regression is a standard method to perform linear classification despite the name)

    The feature map procedure works as follows:

    1. Linearly transform an input feature vector :math:`x` of length :math:`n`
    via :math:`x' = \omega x + \beta` using random :math:`\omega, \beta`.
    The output is of shape `(n_episodes, n_qfeatures)`.

    2. Feed each row vector of the matrix :math:`x'` into a quantum circuit that
    returns `n_qfeatures` samples. The samples are concatenated in a feature vector :math:`x`
    of length `n_episodes*n_qfeatures`, which is the input to the linear model.

    .. note::

        It is not stated in the plots how to generalise the circuits to higher qubit numbers;
        this implementation is a simple generalisation of the circuit in Fig 2(c), which consists
        of encoding the features into single qubits via X rotaiton gates, and perfoming a sequence
        of CNOT gates on nearest neighbour and next-nearest neighbour qubits.

    Args:
        linear_model (sklearn Estimator): linear model to use with the transformed features.
            It is cloned on every call to ``fit``. Defaults to an unregularised
            ``LogisticRegression`` (no regularisation, ``solver="lbfgs"``).
        n_episodes (int): Number of features fed into the linear model after data transformation.
        n_qfeatures (str, int): Determines the number of features fed into the quantum circuit to transform the
            data. This is the number of qubits used by the model. If 'full', the number of qubits is equal
            to the number of input features, if 'half' it is half the number of input features.
        var (float): detemined the variance of the matrix `\omega` used to lienarly transform the input
            features.
        max_vmap (int or None): The maximum size of a chunk to vectorise over. Lower values use less memory.
            must divide batch_size.
        jit (bool): Has no effect; kept for old code.
        dev_type (str): string specifying the pennylane device type; e.g. 'default.qubit'
        qnode_kwargs (str): Has no effect; kept for old code.
        random_state (int): Seed used for pseudorandom number generation.
        backend: qcml backend (a name or a ``Backend``) that runs the circuits
            instead of qcml's own simulator.
    """

    def __init__(
        self,
        linear_model=None,
        n_episodes=100,
        n_qfeatures="full",
        var=1.0,
        jit=True,
        max_vmap=None,
        dev_type="default.qubit",
        qnode_kwargs=None,
        scaling=1.0,
        random_state=42,
        backend=None,
    ):
        # attributes that do not depend on data
        self.linear_model = linear_model
        self.n_episodes = n_episodes
        self.n_qfeatures = n_qfeatures
        self.var = var
        self.jit = jit
        self.dev_type = dev_type
        self.qnode_kwargs = qnode_kwargs
        self.scaling = scaling
        self.random_state = random_state

        self.max_vmap = max_vmap

        # data-dependant attributes
        # which will be initialised by calling "fit"
        self.backend = backend

    _compiled = ("circuit",)

    def generate_key(self):
        return random.key(int(self.rng_.integers(1000000)))

    def construct_model(self):
        """
        The circuit used to generate the feature vectors
        It is not clear from the plots how to generalise this to higher qubit numbers.
        This is a simple generalisation of the circuit in Fig 2(c).
        """
        n = self.n_qubits_
        pairs = _pattern_wires(range(n), "double") + [[i, i + 2] for i in range(n - 2)]
        gates = [("rx", (q,), Parameter(q)) for q in range(n)]
        self.circuit = Circuit(n, gates + [("cx", tuple(pair)) for pair in pairs])

    def forward(self, Q):
        """One measurement of every qubit for each row of angles."""
        backend = self.backend
        if isinstance(backend, str):
            backend = get_backend(backend)
        if getattr(backend, "counts_only", False):  # a real device
            return backend.sample(self.circuit, Q, shots=1)[:, 0]
        chance = self._draws(Q)
        shifts = np.arange(self.n_qubits_)[::-1]
        step = self.max_vmap or max(1, _NUMBERS_AT_ONCE >> self.n_qubits_)
        samples = []
        for i in range(0, len(Q), step):
            sums = np.cumsum(self._chances(backend, Q[i : i + step]), axis=1)
            outcomes = np.sum(sums < chance[i : i + step, None] * sums[:, -1:], axis=1)
            samples.append((outcomes[:, None] >> shifts) & 1)
        return np.concatenate(samples)

    def _draws(self, Q) -> np.ndarray:
        """The random number of each measurement, in ``(0, 1]``.

        It depends on the seed and on the angles of that circuit only: every point and
        episode has its own, and a point gets the same features in any batch.
        """
        seed = np.asarray(self.device_key_).tobytes()
        rows = np.round(np.asarray(Q, dtype=float), 10) + 0.0  # no -0.0
        words = [
            blake2b(row.tobytes(), digest_size=8, key=seed).digest() for row in rows
        ]
        return 1 - (np.frombuffer(b"".join(words), dtype="<u8") >> 11) * 2.0**-53

    def _chances(self, backend, Q) -> np.ndarray:
        if circuit_backend(backend) is None and self.dev_type != "default.qubit":
            from qcml.kernels._quantum_jax import circuit_states

            states = circuit_states(self.circuit.bind, Q, self.dev_type)
            return np.abs(states) ** 2
        return np.asarray((backend or get_backend()).probabilities(self.circuit, Q))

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

        self.n_features_ = n_features

        if self.n_qfeatures == "full":
            self.n_qubits_ = n_features
        elif self.n_qfeatures == "half":
            self.n_qubits_ = int(np.ceil(n_features / 2))
        else:
            self.n_qubits_ = int(self.n_qfeatures)

        self.device_key_ = self.generate_key()
        self.construct_model()
        self.initialize_params()

    def initialize_params(self):
        # initialise the parameters
        shape = (self.n_episodes, self.n_qubits_, self.n_features_)
        omegas = random.normal(self.generate_key(), shape) * np.sqrt(self.var)
        betas = random.uniform(self.generate_key(), shape[:2])
        self.params_ = {"omegas": omegas, "betas": 2 * np.pi * betas}

    def _fit(self, X, y):
        """Fit the model to data X and labels y.

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)
            y (np.ndarray): Labels 1-, 1 of shape (n_samples,)
        """
        self.rng_ = np.random.default_rng(self.random_state)

        base_model = (
            _unregularised_logistic_regression()
            if self.linear_model is None
            else self.linear_model
        )
        self.linear_model_ = clone(base_model)
        self.linear_model_.random_state = self.rng_.integers(100000)

        self.initialize(X.shape[1], np.unique(y))

        self.scaler = MinMaxScaler(feature_range=(-1, 1))
        self.scaler.fit(X)
        features = self.transform(X)

        start = time.time()
        self.linear_model_.fit(features, y)
        end = time.time()
        self.params_["weights"] = self.linear_model_.coef_
        self.training_time_ = end - start
        return self

    def _predict_proba(self, X):
        """Predict label probabilities for data X.

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)

        Returns:
            y_pred_proba (np.ndarray): Predicted label probabilities of shape
            (n_samples, n_classes)
        """
        X = self.transform(X)
        predictions_2d = self.linear_model_.predict_proba(X)
        return softmax(predictions_2d, copy=False)

    def transform(self, X, preprocess=True):
        """
        Apply the feature map: The inputs go through a random linear transformation
        followed by a quantum circuit.

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)
        """
        if (
            self.params_["betas"] is None
            or self.params_["omegas"] is None
            or self.circuit is None
        ):
            raise ValueError("Model cannot predict without fitting to data first.")

        if preprocess:
            if self.scaler is None:
                # if the model is unfitted, initialise the scaler here
                self.scaler = MinMaxScaler(feature_range=(-1, 1))
                self.scaler.fit(X)
            X = self.scaler.transform(X)
        X = X * self.scaling

        # (samples, episodes, qubits)
        angles = np.einsum("eqf,rf->req", self.params_["omegas"], X)
        angles = angles + self.params_["betas"]
        features = self.forward(angles.reshape(-1, self.n_qubits_))
        features = features.reshape(len(X), -1)

        if self.scaler2 is None:
            self.scaler2 = StandardScaler().fit(features)

        return features
