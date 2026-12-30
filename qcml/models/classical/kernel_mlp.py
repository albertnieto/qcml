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

import logging
import time
from collections.abc import Callable

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training import train_state
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.utils import check_array, check_X_y
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted

from qcml._validation import check_parameters
from qcml.kernels.classical import rbf_kernel

logger = logging.getLogger(__name__)


class CenterKernelLayer(nn.Module):
    """``k(x, c)`` for each input ``x``; the centre ``c`` starts at a training input."""

    kernel_func: Callable
    kernel_params: dict

    @nn.compact
    def __call__(self, x):
        center = self.param(
            "center",
            lambda key: jnp.asarray(x)[jax.random.randint(key, (), 0, x.shape[0])],
        )
        return _kernel_column(self.kernel_func, self.kernel_params, x, center)


class KernelMappingLayer(nn.Module):
    """``k(x, w)`` for each input ``x``, with a trainable vector ``w``."""

    kernel_func: Callable
    kernel_params: dict

    @nn.compact
    def __call__(self, x):
        w = self.param("w", jax.nn.initializers.lecun_normal(), (1, x.shape[-1]))
        return _kernel_column(self.kernel_func, self.kernel_params, x, w[0])


def _kernel_column(kernel_func, kernel_params, x, center):
    """``k(x_i, center)`` for every row ``x_i``, as a column of shape ``(n, 1)``."""
    kernel = rbf_kernel if kernel_func is None else kernel_func
    params = dict(kernel_params)
    module = getattr(kernel, "__module__", "")
    if module.startswith("qcml.kernels.classical"):
        params.setdefault("backend", "jax")
    return jax.vmap(lambda x_i: kernel(x_i, center, **params))(x)[:, None]


class KernelMLPClassifierModule(nn.Module):
    hidden_layer_sizes: list[int | str]
    num_classes: int
    kernel_func: Callable
    kernel_params: dict

    def setup(self):
        layers = []

        for layer_spec in self.hidden_layer_sizes:
            if isinstance(layer_spec, int):
                layers.append(nn.Dense(features=layer_spec))
            elif isinstance(layer_spec, str):
                if layer_spec == "k":
                    layers.append(
                        KernelMappingLayer(
                            kernel_func=self.kernel_func,
                            kernel_params=self.kernel_params,
                        )
                    )
                elif layer_spec.endswith("k"):
                    layers.append(
                        CenterKernelLayer(
                            kernel_func=self.kernel_func,
                            kernel_params=self.kernel_params,
                        )
                    )
                else:
                    raise ValueError(f"Unknown layer specification {layer_spec}")
            else:
                raise ValueError(f"Unknown layer specification {layer_spec}")

        self.layers = layers
        self.output_layer = nn.Dense(features=self.num_classes)

    def __call__(self, x):
        for layer in self.layers:
            if isinstance(layer, (CenterKernelLayer, KernelMappingLayer)):
                x = layer(x)
            else:
                x = layer(x)
                x = nn.relu(x)

        return self.output_layer(x)


class KernelMLPClassifier(ClassifierMixin, BaseEstimator):
    """Multi-layer perceptron (Flax) whose layers can include kernel layers.

    ``hidden_layer_sizes`` lists the layers in order. Each entry is:

    - an ``int`` ``n``: a dense layer with ``n`` units and ReLU activation;
    - ``"k"``: a kernel layer that maps each input ``x`` to ``k(x, w)``, with a
      trainable vector ``w`` and ``k = kernel_func(..., **kernel_params)``;
      it has one output per input;
    - a string ending in ``"k"`` (e.g. ``"ck"``): the same, but the vector starts
      at a randomly chosen training input (a "centre") and is then trained.

    The output is a dense layer with ``num_classes`` logits, trained with Adam
    on the softmax cross entropy. 10 % of the training data
    (``validation_fraction``) is held out for early stopping.

    Labels can be any values (for example ``-1`` and ``1``); they are stored in
    ``classes_`` and :meth:`predict` returns them.

    Args:
        hidden_layer_sizes: Layer specification, see above.
        learning_rate_init: Adam learning rate.
        num_classes: Number of output logits; at least the number of classes.
            ``None`` (default) takes the number of classes in ``y``.
        kernel_func: Kernel used by kernel layers, from :mod:`qcml.kernels` or
            written with JAX. ``None``: :func:`~qcml.kernels.rbf_kernel`.
        kernel_params: Keyword arguments for ``kernel_func``.
        max_iter: Maximum number of epochs.
        batch_size: Mini-batch size.
        one_hot_encode: Train on one-hot targets (keep ``True``).
        early_stopping_rounds: Stop after this many epochs without a lower
            validation loss.
        validation_fraction: Fraction of the training data used for early
            stopping.
    """

    def __init__(
        self,
        hidden_layer_sizes: list[int | str] = (100,),
        learning_rate_init: float = 0.001,
        num_classes: int | None = None,
        kernel_func: Callable | None = None,
        kernel_params: dict | None = None,
        max_iter: int = 3000,
        batch_size: int = 32,
        one_hot_encode: bool = True,
        early_stopping_rounds: int = 10,
        validation_fraction: float = 0.1,
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.learning_rate_init = learning_rate_init
        self.num_classes = num_classes
        self.kernel_func = kernel_func
        self.kernel_params = kernel_params
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.one_hot_encode = one_hot_encode
        self.early_stopping_rounds = early_stopping_rounds
        self.validation_fraction = validation_fraction

    def create_train_state(self, rng, sample):
        model = KernelMLPClassifierModule(
            hidden_layer_sizes=self.hidden_layer_sizes,
            num_classes=self.n_outputs_,
            kernel_func=self.kernel_func,
            kernel_params=self.kernel_params or {},
        )
        params = model.init(rng, sample)["params"]
        tx = optax.adam(self.learning_rate_init)
        return (
            train_state.TrainState.create(apply_fn=model.apply, params=params, tx=tx),
            model,
        )

    @staticmethod
    @jax.jit
    def train_step(state, batch):
        def loss_fn(params):
            logits = state.apply_fn({"params": params}, batch["x"])
            loss = jnp.mean(
                optax.softmax_cross_entropy(logits=logits, labels=batch["y"])
            )
            return loss

        loss_value, grads = jax.value_and_grad(loss_fn)(state.params)
        state = state.apply_gradients(grads=grads)
        return state, loss_value

    @staticmethod
    @jax.jit
    def eval_step(state, batch):
        logits = state.apply_fn({"params": state.params}, batch["x"])
        loss = jnp.mean(optax.softmax_cross_entropy(logits=logits, labels=batch["y"]))
        return loss

    def fit(self, X, y):
        # Train on class indices 0..k-1, whatever the labels are (e.g. -1 and 1).
        check_parameters(self)
        vars(self).pop("state_", None)
        X_train, y_train = check_X_y(X, y, dtype=[np.float64, np.float32])
        check_classification_targets(y_train)
        self.classes_ = np.unique(y_train)
        if len(self.classes_) < 2:
            raise ValueError(
                f"KernelMLPClassifier needs at least two classes, got "
                f"{self.classes_.tolist()} in n_samples={len(y_train)}."
            )
        self.n_outputs_ = (
            len(self.classes_) if self.num_classes is None else self.num_classes
        )
        if len(self.classes_) > self.n_outputs_:
            raise ValueError(
                f"Found {len(self.classes_)} classes but num_classes={self.num_classes}."
            )
        self.n_features_in_ = X_train.shape[1]
        y_train = np.searchsorted(self.classes_, y_train)
        if self.one_hot_encode:
            y_train = jax.nn.one_hot(y_train, num_classes=self.n_outputs_)

        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=self.validation_fraction, random_state=42
        )

        rng = jax.random.PRNGKey(0)
        state, model = self.create_train_state(rng, X_train[: self.batch_size])

        best_loss = float("inf")
        best_state = None
        no_improvement_epochs = 0

        for epoch in range(1, self.max_iter + 1):
            start_time = time.time()
            epoch_loss = 0

            perm = jax.random.permutation(rng, len(X_train))
            X_train_shuffled = X_train[perm]
            y_train_shuffled = y_train[perm]

            for i in range(0, len(X_train), self.batch_size):
                batch_X = X_train_shuffled[i : i + self.batch_size]
                batch_y = y_train_shuffled[i : i + self.batch_size]

                if batch_X.shape[0] < self.batch_size:
                    padding_size = self.batch_size - batch_X.shape[0]
                    batch_X = jnp.pad(
                        batch_X, ((0, padding_size), (0, 0)), mode="constant"
                    )
                    if self.one_hot_encode:
                        batch_y = jnp.pad(
                            batch_y, ((0, padding_size), (0, 0)), mode="constant"
                        )
                    else:
                        batch_y = jnp.pad(
                            batch_y, ((0, padding_size),), mode="constant"
                        )

                batch = {"x": batch_X, "y": batch_y}
                rng, _ = jax.random.split(rng)  # a new order next epoch
                state, loss_value = self.train_step(state, batch)
                epoch_loss += loss_value

            epoch_loss /= len(X_train) // self.batch_size
            epoch_time = time.time() - start_time

            val_loss = self.evaluate(state, model, X_val, y_val)
            logger.debug(
                f"Epoch {epoch}: Train Loss = {epoch_loss:.4f}, Val Loss = {val_loss:.4f}, Time = {epoch_time:.2f}s"
            )

            if val_loss < best_loss:
                best_loss = val_loss
                best_state = state
                no_improvement_epochs = 0
            else:
                no_improvement_epochs += 1
                if no_improvement_epochs >= self.early_stopping_rounds:
                    logger.debug(f"Early stopping at epoch {epoch}")
                    state = best_state
                    break

        self.n_iter_ = epoch
        self.state_ = state
        self.model_ = model
        return self

    def evaluate(self, state, model, X, y):
        total_loss = 0
        num_batches = 0

        for i in range(0, len(X), self.batch_size):
            batch_X = X[i : i + self.batch_size]
            batch_y = y[i : i + self.batch_size]

            if batch_X.shape[0] < self.batch_size:
                padding_size = self.batch_size - batch_X.shape[0]
                batch_X = jnp.pad(batch_X, ((0, padding_size), (0, 0)), mode="constant")
                if self.one_hot_encode:
                    batch_y = jnp.pad(
                        batch_y, ((0, padding_size), (0, 0)), mode="constant"
                    )
                else:
                    batch_y = jnp.pad(batch_y, ((0, padding_size),), mode="constant")

            batch = {"x": batch_X, "y": batch_y}
            loss = self.eval_step(state, batch)
            total_loss += loss
            num_batches += 1

        average_loss = total_loss / num_batches
        return average_loss

    def _logits(self, X):
        check_is_fitted(self)
        X = check_array(X, dtype=[np.float64, np.float32])
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but {type(self).__name__} is "
                f"expecting {self.n_features_in_} features as input."
            )
        num_samples = X.shape[0]
        logits_list = []

        logger.debug(f"Number of samples: {num_samples}")
        logger.debug(f"Batch size: {self.batch_size}")

        for i in range(0, num_samples, self.batch_size):
            batch_X = X[i : i + self.batch_size]
            actual_batch_size = batch_X.shape[0]

            logger.debug(
                f"Processing batch from {i} to {i + actual_batch_size} (actual batch size: {actual_batch_size})"
            )

            if actual_batch_size < self.batch_size:
                # Pad the batch to the expected size if it's smaller than the batch size
                padding_size = self.batch_size - actual_batch_size
                batch_X = jnp.pad(batch_X, ((0, padding_size), (0, 0)), mode="constant")
                logger.debug(f"Padded batch size to {batch_X.shape}")

            # Predict logits for the batch
            batch_logits = self.model_.apply({"params": self.state_.params}, batch_X)

            logger.debug(f"batch_logits shape: {batch_logits.shape}")

            # Only keep the logits corresponding to the actual batch size (ignore padded parts)
            logits_list.extend(batch_logits[:actual_batch_size])

        # Concatenate all logits into a single array
        logits = jnp.array(
            logits_list
        )  # Use jnp.array to convert the list of arrays into a single array
        logger.debug(f"Total logits shape after concatenation: {logits.shape}")

        # Ensure we have the correct number of predictions
        if logits.shape[0] != num_samples:
            raise ValueError(
                f"Expected {num_samples} predictions, but got {logits.shape[0]}"
            )

        # Outputs beyond the classes seen in ``fit`` have no label.
        return logits[:, : len(self.classes_)]

    def predict(self, X):
        """Predicted labels, taken from ``classes_``."""
        logits = self._logits(X)
        return self.classes_[np.asarray(jnp.argmax(logits, axis=1))]

    def predict_proba(self, X):
        """Probability of every class, one column per entry of ``classes_``."""
        return np.asarray(jax.nn.softmax(self._logits(X), axis=1))

    def __sklearn_is_fitted__(self):
        return "state_" in vars(self)

    def __getstate__(self):
        # The training state and the module hold functions that cannot be saved;
        # the trained weights are enough to build them again.
        state = dict(super().__getstate__())
        if "state_" in state:
            state["state_"] = state["state_"].params
            state.pop("model_", None)
        return state

    def __setstate__(self, state):
        params = state.pop("state_", None)
        super().__setstate__(state)
        if params is not None:
            self.state_, self.model_ = self.create_train_state(
                jax.random.PRNGKey(0),
                jnp.ones((self.batch_size, self.n_features_in_)),
            )
            self.state_ = self.state_.replace(params=params)


class MLPClassifierCustom(KernelMLPClassifier):
    """Flax MLP with an optional kernel layer, using scikit-learn style arguments.

    Args:
        hidden_layer_sizes: Number of units of each dense hidden layer.
        kernel_layer: If not ``None``, a kernel layer with random centres
            (``"ck"`` in :class:`KernelMLPClassifier` notation) is placed before
            the dense layers.
        kernel_func: Kernel function used by the kernel layer.
        kernel_params: Keyword arguments for ``kernel_func``.
        learning_rate: Adam learning rate.
        num_classes: Number of output classes.
        max_iter: Maximum number of training epochs.
        batch_size: Mini-batch size.
        one_hot_encode: Whether to one-hot encode the labels.
    """

    def __init__(
        self,
        hidden_layer_sizes=(100, 100),
        kernel_layer=None,
        kernel_func=None,
        kernel_params=None,
        learning_rate=0.001,
        num_classes=10,
        max_iter=3000,
        batch_size=32,
        one_hot_encode=True,
    ):
        layer_spec = (["ck"] if kernel_layer is not None else []) + list(
            hidden_layer_sizes
        )
        super().__init__(
            hidden_layer_sizes=layer_spec,
            learning_rate_init=learning_rate,
            num_classes=num_classes,
            kernel_func=kernel_func,
            kernel_params=kernel_params,
            max_iter=max_iter,
            batch_size=batch_size,
            one_hot_encode=one_hot_encode,
        )
        # Keep the user-facing values so get_params() round-trips.
        self._user_hidden_layer_sizes = hidden_layer_sizes
        self.kernel_layer = kernel_layer
        self.learning_rate = learning_rate

    def get_params(self, deep=True):
        return {
            "hidden_layer_sizes": self._user_hidden_layer_sizes,
            "kernel_layer": self.kernel_layer,
            "kernel_func": self.kernel_func,
            "kernel_params": self.kernel_params,
            "learning_rate": self.learning_rate,
            "num_classes": self.num_classes,
            "max_iter": self.max_iter,
            "batch_size": self.batch_size,
            "one_hot_encode": self.one_hot_encode,
        }

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self
