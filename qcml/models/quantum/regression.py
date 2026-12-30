# Copyright 2026 Albert Nieto
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Quantum regression: predict numbers instead of classes.

Three quantum versions of the kernel regressors (the kernel is computed by a
quantum circuit, the fit by ordinary linear algebra) and a quantum neural
network (the angles of a circuit are trained with gradients).

All of them scale the input to angles in ``[-pi/2, pi/2]``, times ``scaling``,
with the range of the training data.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pennylane as qml
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils import check_array, check_X_y
from sklearn.utils.validation import check_is_fitted

from qcml.backends.base import circuit_backend
from qcml.backends.pennylane_device import make_device, qnode_settings
from qcml.backends.recorded import model_qnode
from qcml.kernels import quantum_kernels
from qcml.models.classical.kernel_models import (
    GaussianProcessCustom,
    KernelRidgeCustom,
    SVRCustom,
)
from qcml.utils.kernel import compute_gram_matrix
from qcml.utils.model import chunk_vmapped_fn, train

__all__ = [
    "QuantumGaussianProcess",
    "QuantumKernelRidge",
    "QuantumNeuralNetworkRegressor",
    "QuantumSVR",
]

jax.config.update("jax_enable_x64", True)


def _angle_scaler(X) -> MinMaxScaler:
    return MinMaxScaler(feature_range=(-np.pi / 2, np.pi / 2)).fit(X)


class _QuantumKernel:
    """Replaces the kernel handling of the regressors in ``kernel_models``."""

    def _prepare_kernel(self, X):
        kernel = self.kernel
        if isinstance(kernel, str):
            kernel = getattr(quantum_kernels, kernel, None)
        if not hasattr(kernel, "gram_matrix"):
            raise ValueError(
                f"kernel must be a quantum kernel or its name in "
                f"qcml.kernels.quantum_kernels, got {self.kernel!r}."
            )
        self.kernel_func_ = kernel
        self.kernel_args_ = dict(self.kernel_params or {})
        if self.backend is not None:
            self.kernel_args_["backend"] = self.backend
        self.scaler_ = _angle_scaler(X)
        self.X_fit_ = X
        self.n_features_in_ = X.shape[1]

    def _gram(self, A, B):
        A, B = (self.scaler_.transform(np.asarray(Z)) * self.scaling for Z in (A, B))
        return np.asarray(
            compute_gram_matrix(A, B, self.kernel_func_, **self.kernel_args_)
        )


class QuantumKernelRidge(_QuantumKernel, KernelRidgeCustom):
    """Kernel ridge regression with a quantum kernel.

    See :class:`~qcml.models.classical.kernel_models.KernelRidgeCustom`.

    Args:
        kernel: A kernel of :mod:`qcml.kernels.quantum_kernels`, or its name.
        alpha (float): Regularisation: larger gives a smoother function.
        scaling (float): Multiplies the angles; larger makes the kernel narrower.
        kernel_params: Settings of the kernel, such as ``{"repeats": 1}``.
        backend: Where to run the circuits (a qcml backend or its name).
        fit_intercept (bool): Fit around the mean of ``y``.

    Example:
        >>> import numpy as np
        >>> X = np.linspace(-2, 2, 30).reshape(-1, 1)
        >>> model = QuantumKernelRidge(alpha=1e-4).fit(X, np.sin(X[:, 0]))
        >>> bool(model.score(X, np.sin(X[:, 0])) > 0.98)  # 1 is perfect
        True
    """

    def __init__(
        self,
        kernel="iqp_embedding_kernel",
        alpha=0.01,
        scaling=1.0,
        kernel_params=None,
        backend=None,
        fit_intercept=True,
    ):
        self.kernel = kernel
        self.alpha = alpha
        self.scaling = scaling
        self.kernel_params = kernel_params
        self.backend = backend
        self.fit_intercept = fit_intercept


class QuantumSVR(_QuantumKernel, SVRCustom):
    """Support vector regression with a quantum kernel.

    Args:
        C (float): Larger means less regularisation.
        epsilon (float): Errors smaller than this are ignored.
        kernel, scaling, kernel_params, backend: As for
            :class:`QuantumKernelRidge`.
        tol, max_iter: As in :class:`sklearn.svm.SVR`.

    Example:
        >>> import numpy as np
        >>> X = np.linspace(-2, 2, 30).reshape(-1, 1)
        >>> model = QuantumSVR(C=100, epsilon=0.01).fit(X, np.sin(X[:, 0]))
        >>> bool(model.score(X, np.sin(X[:, 0])) > 0.98)
        True
    """

    def __init__(
        self,
        C=1.0,
        epsilon=0.1,
        kernel="iqp_embedding_kernel",
        scaling=1.0,
        kernel_params=None,
        backend=None,
        tol=0.001,
        max_iter=-1,
    ):
        self.C = C
        self.epsilon = epsilon
        self.kernel = kernel
        self.scaling = scaling
        self.kernel_params = kernel_params
        self.backend = backend
        self.tol = tol
        self.max_iter = max_iter


class QuantumGaussianProcess(_QuantumKernel, GaussianProcessCustom):
    """Gaussian process regression with a quantum kernel: predictions with error
    bars.

    See :class:`~qcml.models.classical.kernel_models.GaussianProcessCustom`.

    Args:
        noise (float): Variance of the noise on ``y``, above 0.
        signal_variance (float): How far the function moves from its mean.
        kernel, scaling, kernel_params, backend: As for
            :class:`QuantumKernelRidge`.
        fit_intercept (bool): Use the mean of ``y`` as the prior mean.

    Example:
        >>> import numpy as np
        >>> X = np.linspace(-1, 1, 20).reshape(-1, 1)
        >>> model = QuantumGaussianProcess(noise=1e-4).fit(X, X[:, 0] ** 2)
        >>> mean, std = model.predict([[0.0]], return_std=True)
        >>> bool(abs(mean[0]) < 0.05 and std[0] < 0.1)
        True
    """

    def __init__(
        self,
        kernel="iqp_embedding_kernel",
        noise=0.01,
        signal_variance=1.0,
        scaling=1.0,
        kernel_params=None,
        backend=None,
        fit_intercept=True,
    ):
        self.kernel = kernel
        self.noise = noise
        self.signal_variance = signal_variance
        self.scaling = scaling
        self.kernel_params = kernel_params
        self.backend = backend
        self.fit_intercept = fit_intercept


class QuantumNeuralNetworkRegressor(RegressorMixin, BaseEstimator):
    r"""A trained circuit that predicts a number.

    Each layer writes the input into the qubits (by default ``RX`` angles, one
    qubit per feature; "data re-uploading", Pérez-Salinas et al., 2020) and then
    applies trainable rotations and ``CNOT`` gates. The prediction is
    :math:`\bar y + s\,(a\,\langle Z\rangle + b)`, where :math:`\langle Z\rangle`
    is the average of ``Z`` over the qubits, :math:`\bar y` and :math:`s` are
    the mean and spread of the training targets, and ``a``, ``b`` are trained
    too. The loss is the mean squared error.

    Args:
        n_layers (int): Number of layers. More layers fit wigglier functions.
        scaling (float): Multiplies the input angles.
        learning_rate (float): Adam step size.
        batch_size (int): Data points per training step.
        max_steps (int): Most training steps.
        convergence_interval (int): Stop when the loss is flat over this many
            steps; ``None`` runs ``max_steps`` steps.
        max_vmap (int): Largest group of points simulated at once (default:
            ``batch_size``).
        jit (bool): Compile with JAX (not used with a ``backend``).
        backend: Where to run the circuits (a qcml backend or its name).
        dev_type (str): PennyLane device, used without ``backend``.
        random_state (int): Seed of the start angles and the batches.
        encoding: A :class:`~qcml.encoding.Encoding` that writes the input,
            instead of ``RX``. The input is then given to it as it is, times
            ``scaling``, without being turned into angles first.

    Example:
        >>> import numpy as np
        >>> X = np.linspace(-2, 2, 30).reshape(-1, 1)
        >>> model = QuantumNeuralNetworkRegressor(
        ...     n_layers=2, max_steps=200, convergence_interval=None
        ... ).fit(X, np.sin(X[:, 0]))
        >>> bool(model.score(X, np.sin(X[:, 0])) > 0.95)
        True
    """

    def __init__(
        self,
        n_layers=3,
        scaling=1.0,
        learning_rate=0.05,
        batch_size=32,
        max_steps=2000,
        convergence_interval=200,
        max_vmap=None,
        jit=True,
        backend=None,
        dev_type="default.qubit",
        random_state=42,
        encoding=None,
    ):
        self.n_layers = n_layers
        self.scaling = scaling
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_steps = max_steps
        self.convergence_interval = convergence_interval
        self.max_vmap = max_vmap
        self.jit = jit
        self.backend = backend
        self.dev_type = dev_type
        self.random_state = random_state
        self.encoding = encoding

    def _n_qubits(self) -> int:
        if self.encoding is None:
            return self.n_features_in_
        return self.encoding.n_qubits(self.n_features_in_)

    def _build(self):
        n = self._n_qubits()
        dev = make_device(self.dev_type, wires=n, backend=circuit_backend(self.backend))

        @model_qnode(
            dev, **qnode_settings({"interface": "jax"}, circuit_backend(self.backend))
        )
        def circuit(weights, x):
            for layer in range(self.n_layers):
                if self.encoding is None:
                    for q in range(n):
                        qml.RX(x[q], wires=q)
                else:
                    self.encoding.apply(x, range(n))
                qml.StronglyEntanglingLayers(weights[layer : layer + 1], wires=range(n))
            return qml.expval(qml.sum(*[qml.PauliZ(q) for q in range(n)]))

        if self.jit and circuit_backend(self.backend) is None:
            circuit = jax.jit(circuit)
        forward = jax.vmap(circuit, in_axes=(None, 0))

        def predict(params, X):
            z = forward(params["weights"], X) / n
            return params["a"] * z + params["b"]

        size = self.max_vmap or self.batch_size
        return predict, chunk_vmapped_fn(predict, 1, size)

    def _angles(self, X):
        if self.encoding is not None:  # it decides what its input means
            return jnp.asarray(X * self.scaling)
        return jnp.asarray(self.scaler_.transform(X) * self.scaling)

    def fit(self, X, y):
        """Train the angles on ``(X, y)``."""
        X, y = check_X_y(X, y, dtype=float, y_numeric=True)
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be at least 1, got {self.n_layers}.")
        self.n_features_in_ = X.shape[1]
        self.y_mean_ = float(y.mean())
        self.y_scale_ = float(y.std()) or 1.0
        self.scaler_ = _angle_scaler(X)
        rng = np.random.default_rng(self.random_state)
        self.params_ = {
            "weights": jnp.asarray(
                rng.uniform(0, 2 * np.pi, (self.n_layers, self._n_qubits(), 3))
            ),
            "a": jnp.asarray(1.0),
            "b": jnp.asarray(0.0),
        }
        self._forward_, self._chunked_ = self._build()
        predict = self._forward_

        def loss_fn(params, X, y):
            return jnp.mean((predict(params, X) - y) ** 2)

        if self.jit and circuit_backend(self.backend) is None:
            loss_fn = jax.jit(loss_fn)
        self.params_ = train(
            self,
            loss_fn,
            optax.adam,
            self._angles(X),
            jnp.asarray((y - self.y_mean_) / self.y_scale_),
            lambda: jax.random.PRNGKey(int(rng.integers(1_000_000))),
            convergence_interval=self.convergence_interval,
        )
        return self

    def predict(self, X):
        """Predicted values."""
        check_is_fitted(self, "params_")
        X = check_array(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, the model was fitted with "
                f"{self.n_features_in_}."
            )
        out = np.asarray(self._chunked_(self.params_, self._angles(X)))
        return self.y_mean_ + self.y_scale_ * out.reshape(-1)

    # the compiled circuit cannot be pickled: it is rebuilt when a model is loaded
    def __getstate__(self):
        state = super().__getstate__()
        return {k: v for k, v in state.items() if k not in ("_forward_", "_chunked_")}

    def __setstate__(self, state):
        super().__setstate__(state)
        if "params_" in state:
            self._forward_, self._chunked_ = self._build()
