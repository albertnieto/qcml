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

"""ProjectedQuantumKernel: a quantum model for scikit-learn.

Source: adapted from XanaduAI/qml-benchmarks, commit 95e5a07e8e9e75ba7e24e67fb32b030112a1309a,
``src/qml_benchmarks/models/projected_quantum_kernel.py``, class ``ProjectedQuantumKernel``.
Differs: the circuit is a qcml :class:`~qcml.circuits.Circuit`, run on qcml's own simulator
or another backend (``backend``); PennyLane and JAX are used only when asked for
(``qnode_kwargs`` defaults to None).
The classifier (their ``svm``) and ``rescale`` can be chosen.
"""

import time

import numpy as np

from qcml.kernels.analysis import _warn_if_concentrated
from qcml.kernels.quantum_kernels import (
    default_projected_gamma,
    projected_quantum_features,
)
from qcml.models.quantum._base import QuantumClassifier
from qcml.utils.model import input_scaler, make_kernel_classifier


class ProjectedQuantumKernel(QuantumClassifier):
    r"""Projected quantum kernel classifier (Huang et al., 2021, arXiv:2011.01938).

    The kernel is

    .. math::
        k(x_i, x_j) = \exp\Big(-\gamma \sum_k \sum_{P \in \{X, Y, Z\}}
        \big(\mathrm{tr}[P \rho_k(x_i)] - \mathrm{tr}[P \rho_k(x_j)]\big)^2\Big),

    where :math:`\rho_k(x)` is the reduced state of qubit ``k`` of the embedded
    state. The bandwidth is :math:`\gamma = \text{gamma\_factor} \cdot \gamma_0`
    with :math:`\gamma_0 = 1 / (n_\text{features} \mathrm{Var}[\phi])`, where the
    variance is taken over all projected features of the **training** data
    (Huang et al., Appendix L; Bowles et al., 2024, Eq. C24). It is computed once
    in ``fit`` and stored in ``gamma_``.

    For ``embedding="Hamiltonian"`` every qubit starts in a fixed Haar-random
    single-qubit state, followed by a Trotterised evolution of a 1D Heisenberg
    Hamiltonian with couplings given by the data:

    .. math::
        \Big[\prod_{j=1}^n \exp\big(-i \tfrac{\tau}{L} x_j (X_j X_{j+1} + Y_j Y_{j+1}
        + Z_j Z_{j+1})\big)\Big]^L, \qquad \tau = t \cdot n_\text{features}.

    For ``embedding="IQP"`` PennyLane's ``IQPEmbedding`` with two layers is used.
    See :func:`qcml.kernels.quantum_kernels.projected_quantum_features`.

    The kernel matrix is passed to scikit-learn's SVC (or another classifier that
    accepts a precomputed kernel).

    Args:
        classifier: ``None`` or ``"svc"`` (default SVC), ``"perceptron"``, or a
            scikit-learn estimator that accepts a precomputed kernel matrix. It is
            cloned on every ``fit``.
        gamma_factor (float): Factor that multiplies the default bandwidth.
        C (float): Regularisation parameter of the classifier.
        embedding (str): ``"Hamiltonian"`` or ``"IQP"``.
        t (float): Evolution time per feature of the Hamiltonian embedding (the
            total time is ``t * n_features``; Huang et al. use ``t = 1/3``).
        trotter_steps (int): Number of Trotter steps ``L`` of the Hamiltonian
            embedding.
        jit (bool): Not used. The circuits are always JIT-compiled. Kept for
            backward compatibility.
        max_vmap (int or None): Not used. Kept for backward compatibility.
        scaling (float): Factor by which to scale the input data.
        dev_type (str): PennyLane device used to simulate the circuits.
        qnode_kwargs (dict or None): Not used. Kept for backward compatibility.
        random_state (int): Seed for the Haar-random initial states and for the
            classifier.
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
        classifier=None,
        gamma_factor=1.0,
        C=1.0,
        embedding="Hamiltonian",
        t=1.0 / 3,
        trotter_steps=5,
        jit=True,
        max_vmap=None,
        scaling=1.0,
        dev_type="default.qubit",
        qnode_kwargs=None,
        random_state=42,
        rescale=True,
        backend=None,
    ):
        self.classifier = classifier
        self.gamma_factor = gamma_factor
        self.C = C
        self.embedding = embedding
        self.t = t
        self.trotter_steps = trotter_steps
        self.jit = jit
        self.max_vmap = max_vmap
        self.scaling = scaling
        self.dev_type = dev_type
        self.qnode_kwargs = qnode_kwargs
        self.random_state = random_state
        self.rescale = rescale
        self.backend = backend

    def _features(self, X):
        return np.asarray(
            projected_quantum_features(
                X,
                embedding=self.embedding,
                t=self.t,
                trotter_steps=self.trotter_steps,
                seed=self.seed_,
                dev_type=self.dev_type,
                backend=self.backend,
            )
        )

    def _rbf(self, F1, F2):
        """``exp(-gamma_ * ||F1[i] - F2[j]||^2)`` for feature matrices."""
        sq_dist = (
            np.sum(F1**2, axis=1)[:, None]
            + np.sum(F2**2, axis=1)[None, :]
            - 2.0 * F1 @ F2.T
        )
        return np.exp(-self.gamma_ * np.maximum(sq_dist, 0.0))

    def _kernel_from_features(self, F):
        """Gaussian kernel between features ``F`` and the training features."""
        return self._rbf(F, self.features_train_)

    def precompute_kernel(self, X1, X2):
        """Kernel matrix between two (already transformed) data sets.

        Uses the bandwidth ``gamma_`` learned in ``fit``.

        Args:
            X1 (np.ndarray): First data set, shape ``(n1, n_features)``.
            X2 (np.ndarray): Second data set, shape ``(n2, n_features)``.

        Returns:
            np.ndarray: Kernel matrix of shape ``(n1, n2)``.
        """
        return self._rbf(self._features(X1), self._features(X2))

    def _fit(self, X, y):
        """Fit the classifier on data ``X`` and labels ``y`` in ``{-1, 1}``.

        Args:
            X (np.ndarray): Data of shape ``(n_samples, n_features)``.
            y (np.ndarray): Labels of shape ``(n_samples,)``.

        Returns:
            self
        """
        X = np.asarray(X)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2 or set(self.classes_) != {-1, 1}:
            raise ValueError(
                f"{type(self).__name__} supports binary labels -1 and 1, "
                f"got {list(self.classes_)}."
            )
        if self.embedding not in ("Hamiltonian", "IQP"):
            raise ValueError(
                f"Unknown embedding {self.embedding!r}. Expected 'Hamiltonian' or 'IQP'."
            )

        rng = np.random.default_rng(self.random_state)
        self.seed_ = (
            int(self.random_state)
            if self.random_state is not None
            else int(rng.integers(2**31))
        )
        self.n_features_ = X.shape[1]
        self.n_qubits_ = self.n_features_ + (self.embedding == "Hamiltonian")

        self.scaler_ = input_scaler(self.rescale).fit(X)
        X = self.transform(X)

        self.features_train_ = self._features(X)
        self.gamma_ = self.gamma_factor * default_projected_gamma(
            self.features_train_, self.n_features_
        )

        self.classifier_ = make_kernel_classifier(
            self.classifier, C=self.C, random_state=int(rng.integers(100_000))
        )
        start = time.time()
        kernel_matrix = self._kernel_from_features(self.features_train_)
        _warn_if_concentrated(kernel_matrix)
        self.classifier_.fit(kernel_matrix, y)
        self.training_time_ = time.time() - start
        return self

    def _test_kernel(self, X):
        if not hasattr(self, "features_train_"):
            raise ValueError("Model cannot predict without fitting to data first.")
        return self._kernel_from_features(self._features(self.transform(X)))

    def _predict(self, X):
        """Predict labels for data ``X``.

        Args:
            X (np.ndarray): Data of shape ``(n_samples, n_features)``.

        Returns:
            np.ndarray: Predicted labels of shape ``(n_samples,)``.
        """
        return self.classifier_.predict(self._test_kernel(X))

    def _predict_proba(self, X):
        """Predict label probabilities for data ``X``.

        This may be inconsistent with ``predict``; see the scikit-learn
        documentation of ``SVC`` for details.

        Args:
            X (np.ndarray): Data of shape ``(n_samples, n_features)``.

        Returns:
            np.ndarray: Probabilities of shape ``(n_samples, 2)``.
        """
        return self.classifier_.predict_proba(self._test_kernel(X))

    def transform(self, X):
        """Scale ``X`` to ``[-pi/2, pi/2]`` with the scaler fitted in ``fit``.

        With ``rescale=False`` only the factor ``scaling`` is applied.

        Args:
            X (np.ndarray): Data of shape ``(n_samples, n_features)``.

        Returns:
            np.ndarray: The scaled data multiplied by ``scaling``.
        """
        return self.scaler_.transform(np.asarray(X)) * self.scaling
