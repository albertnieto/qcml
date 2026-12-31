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

"""Utility functions shared by models.

Source: adapted from XanaduAI/qml-benchmarks, commit 95e5a07e8e9e75ba7e24e67fb32b030112a1309a,
``src/qml_benchmarks/model_utils.py``: ``train``, ``get_batch``, ``get_from_dict``,
``set_in_dict``, ``get_nested_keys`` and the ``chunk_*`` functions. ``get_from_dict`` and
``set_in_dict`` are the same; losses take no random key, and ``train`` has its own batch
size and batch choice and needs JAX only when called. Everything else here is own design.
"""

import logging
import operator
import time
import warnings
from functools import reduce

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler
from sklearn.svm import SVC
from sklearn.utils import gen_batches

from qcml.utils import random

logger = logging.getLogger(__name__)


def train(
    model,
    loss_fn,
    optimizer,
    X,
    y,
    random_key_generator,
    convergence_interval=200,
    batch_size=None,
    batch_fn=None,
):
    """
    Trains a model using an optimizer and a loss function via gradient descent. We assume that the loss function
    is of the form `loss(params, X, y)` and that the trainable parameters are stored in model.params_ as a dictionary
    of jnp.arrays. The optimizer should be an Optax optimizer (e.g. optax.adam). `model` must have an attribute
    `learning_rate` to set the initial learning rate for the gradient descent.

    The model is trained until a convergence criterion is met that corresponds to the loss curve being flat over
    a number of optimization steps given by `convergence_inteval` (see plots for details).

    To reduce precompilation time and memory cost, the loss function and gradient functions are evaluated in
    chunks of size model.max_vmap.

    Args:
        model (class): Classifier class object to train. Trainable parameters must be stored in model.params_.
        loss_fn (Callable): Loss function to be minimised. Must be of the form loss_fn(params, X, y).
        optimizer (optax optimizer): Optax optimizer (e.g. optax.adam).
        X (array): Input data array of shape (n_samples, n_features)
        y (array): Array of shape (n_samples) containing the labels.
        random_key_generator (jax.random.PRNGKey): JAX key generator object for pseudo-randomness generation.
        convergence_interval (int, optional): Number of optimization steps over which to decide convergence. Larger
            values give a higher confidence that the model has converged but may increase training time.
            ``None`` runs exactly ``model.max_steps`` steps without a warning.
        batch_size (int, optional): Batch size. Defaults to ``model.batch_size``.
        batch_fn (Callable, optional): ``batch_fn(X, y, key, batch_size)`` returning
            ``(X_batch, y_batch)``. Defaults to :func:`get_batch`, which draws the
            same random rows from ``X`` and ``y``. Models whose ``X`` and ``y`` are
            not row-aligned (such as two classes of data) pass their own.

    Returns:
        params (dict): The new parameters after training has completed.

    Warns:
        ConvergenceWarning: If the loss has not converged after ``model.max_steps``
            steps, or became NaN. The latest parameters are still returned, the same
            behaviour as scikit-learn estimators.
    """
    import jax
    import optax

    warn_if_slow(model, stacklevel=4)
    batch_size, max_vmap = _batch_size(model, batch_size)
    batch_fn = get_batch if batch_fn is None else batch_fn

    params = model.params_
    opt = optimizer(learning_rate=model.learning_rate)
    opt_state = opt.init(params)
    grad_fn = jax.grad(loss_fn)

    # jitting through the chunked_grad function can take a long time,
    # so we jit here and chunk after
    # Circuits on a qcml backend are calls out of JAX: compiling gains nothing
    # there, and can take very long.
    if model.jit and getattr(model, "backend", None) is None:
        grad_fn = jax.jit(grad_fn)

    # note: assumes that the loss function is a sample mean of
    # some function over the input data set
    chunked_grad_fn = chunk_grad(grad_fn, max_vmap)
    chunked_loss_fn = chunk_loss(loss_fn, max_vmap)

    def update(params, opt_state, x, y):
        grads = chunked_grad_fn(params, x, y)
        loss_val = chunked_loss_fn(params, x, y)
        updates, opt_state = opt.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss_val

    def step(params, opt_state):
        key = random_key_generator()
        X_batch, y_batch = batch_fn(X, y, key, batch_size=batch_size)
        return update(params, opt_state, X_batch, y_batch)

    return _steps(model, step, params, opt_state, convergence_interval)


def _steps(model, do_step, params, state, convergence_interval):
    """Repeat ``do_step(params, state)`` until the loss is flat; see :func:`train`."""
    loss_history = []
    converged = False
    start = time.time()
    for step in range(model.max_steps):
        params, state, loss_val = do_step(params, state)
        loss_history.append(loss_val)
        logger.debug("%s - loss: %s", step, loss_val)

        if np.isnan(loss_val):
            logger.warning("NaN loss encountered at step %s. Training aborted.", step)
            break

        # decide convergence
        if convergence_interval is not None and step > 2 * convergence_interval:
            # get means of last two intervals and standard deviation of last interval

            average1 = np.mean(loss_history[-convergence_interval:])
            average2 = np.mean(
                loss_history[-2 * convergence_interval : -convergence_interval]
            )
            std1 = np.std(loss_history[-convergence_interval:])
            # if the difference in averages is small compared to the statistical fluctuations, stop training.
            if np.abs(average2 - average1) <= std1 / np.sqrt(convergence_interval) / 2:
                logger.info(
                    "Model %s converged after %s steps.", model.__class__.__name__, step
                )
                converged = True
                break

    end = time.time()
    loss_history = np.array(loss_history)
    scale = np.max(np.abs(loss_history))
    model.loss_history_ = loss_history / (scale if scale > 0 else 1.0)
    model.training_time_ = end - start

    if not converged and convergence_interval is not None:
        logger.debug("Loss history of the non-converged run: %s", loss_history)
        warnings.warn(
            f"Model {model.__class__.__name__} has not converged after "
            f"{len(loss_history)} of at most {model.max_steps} steps.",
            ConvergenceWarning,
            stacklevel=3,
        )

    return params


def _batch_size(model, batch_size=None) -> tuple[int, int]:
    """How many samples in a step, and how many of them at once."""
    batch_size = model.batch_size if batch_size is None else batch_size
    max_vmap = model.max_vmap or batch_size  # None: the whole batch at once
    if batch_size % max_vmap != 0:
        raise ValueError(
            f"Batch size ({batch_size}) must be a multiple of max_vmap ({max_vmap})."
        )
    return batch_size, max_vmap


def descend(
    model,
    value_and_grad,
    X,
    y,
    new_key,
    convergence_interval=200,
    batch_fn=None,
    step_of=None,
) -> dict:
    """:func:`train` without JAX: the same batches and the same steps (Adam).

    Args:
        model: As for :func:`train`; ``model.params_`` is a dictionary of NumPy arrays.
        value_and_grad (Callable): ``value_and_grad(params, X_batch, y_batch)`` returns
            the mean loss of the batch and a dictionary with the slopes for each
            parameter.
        X (np.ndarray): Inputs with one row per sample.
        y (np.ndarray): Labels.
        new_key (Callable): Returns a new key for :mod:`qcml.utils.random`.
        convergence_interval (int, optional): As for :func:`train`.
        batch_fn (Callable, optional): As for :func:`train`.
        step_of (Callable, optional): Replaces the step that is made here from
            ``value_and_grad``: ``step_of(params, state)`` returns the new parameters,
            the state and the loss.

    Returns:
        The trained parameters.
    """
    batch_size, at_once = _batch_size(model)
    adam = Adam(model.learning_rate)

    def step(params, state):
        key = new_key()
        if batch_fn is None:
            rows = random.randint(key, (batch_size,), 0, len(X))
            batch = X[rows], y[rows]
        else:
            batch = batch_fn(X, y, key, batch_size=batch_size)
        pieces = [
            value_and_grad(params, *(part[i : i + at_once] for part in batch))
            for i in range(0, batch_size, at_once)
        ]
        loss = np.mean([loss for loss, _ in pieces])
        slopes = {k: np.mean([s[k] for _, s in pieces], axis=0) for k in params}
        params, state = adam.step(params, slopes, state)
        return params, state, loss

    params = {name: np.asarray(p, dtype=float) for name, p in model.params_.items()}
    start = adam.start(params)
    return _steps(model, step_of or step, params, start, convergence_interval)


class Adam:
    """The update rule of Kingma and Ba (arXiv:1412.6980), as ``optax.adam``."""

    def __init__(self, learning_rate, mean_decay=0.9, square_decay=0.999, eps=1e-8):
        self.learning_rate = learning_rate
        self.decays = (mean_decay, square_decay)
        self.eps = eps

    def start(self, params: dict) -> tuple:
        """The state before the first step."""
        zeros = {name: np.zeros_like(p) for name, p in params.items()}
        return 0, zeros, zeros

    def step(self, params: dict, slopes: dict, state: tuple) -> tuple[dict, tuple]:
        """The new parameters and the new state. The old ones do not change."""
        count, mean, square = state
        count += 1
        b, c = self.decays
        mean = {k: b * m + (1 - b) * slopes[k] for k, m in mean.items()}
        square = {k: c * v + (1 - c) * slopes[k] ** 2 for k, v in square.items()}
        new = {
            k: p
            - self.learning_rate
            * (mean[k] / (1 - b**count))
            / (np.sqrt(square[k] / (1 - c**count)) + self.eps)
            for k, p in params.items()
        }
        return new, (count, mean, square)


def warn_if_slow(model, stacklevel: int) -> None:
    """Warn if ``model.backend`` needs extra circuit runs for every gradient."""
    backend = getattr(model, "backend", None)
    if backend is not None:
        from qcml.backends import get_backend
        from qcml.backends.base import circuit_backend

        added = circuit_backend(backend)
        if isinstance(added, str):
            added = get_backend(added)
        # a backend with its own gradients needs no extra runs
        if added is not None and not added._own_gradients:
            warnings.warn(
                f"Training on backend={backend!r} is much slower than without it "
                "(often 10 times or more): every gradient needs two more circuit "
                "runs per parameter. Train without backend=, then "
                "set it to predict, if you only need the result.",
                UserWarning,
                stacklevel=stacklevel,
            )


def get_batch(X, y, rnd_key, batch_size=32):
    """
    A generator to get random batches of the data (X, y)

    Args:
        X (array[float]): Input data with shape (n_samples, n_features).
        y (array[float]): Target labels with shape (n_samples,)
        rnd_key: A jax random key object
        batch_size (int): Number of elements in batch

    Returns:
        array[float]: A batch of input data shape (batch_size, n_features)
        array[float]: A batch of target labels shaped (batch_size,)
    """
    import jax
    import jax.numpy as jnp

    all_indices = jnp.array(range(len(X)))
    rnd_indices = jax.random.choice(
        key=rnd_key, a=all_indices, shape=(batch_size,), replace=True
    )
    return X[rnd_indices], y[rnd_indices]


def get_from_dict(dict, key_list):
    """
    Access a value from a nested dictionary.
    Inspired by https://stackoverflow.com/questions/14692690/access-nested-dictionary-items-via-a-list-of-keys

    Args:
        dict (dict): nested dictionary
        key_list (list): list of keys to be accessed

    Returns:
         the requested value
    """
    return reduce(operator.getitem, key_list, dict)


def set_in_dict(dict, keys, value):
    """
    Set a value in a nested dictionary.

    Args:
        dict (dict): nested dictionary
        keys (list): list of keys in nested dictionary
        value (Any): value to be set

    Returns:
        nested dictionary with new value
    """
    for key in keys[:-1]:
        dict = dict.setdefault(key, {})
    dict[keys[-1]] = value


def get_nested_keys(d, parent_keys=()):
    """
    Returns the nested keys of a nested dictionary.

    Args:
        d (dict): nested dictionary

    Returns:
        list where each element is a list of nested keys
    """
    keys_list = []
    for key, value in d.items():
        current_keys = [*parent_keys, key]
        if isinstance(value, dict):
            keys_list.extend(get_nested_keys(value, current_keys))
        else:
            keys_list.append(current_keys)
    return keys_list


def chunk_vmapped_fn(vmapped_fn, start, max_vmap):
    """
    Convert a vmapped function to an equivalent function that evaluates in chunks of size
    max_vmap. The behaviour of chunked_fn should be the same as vmapped_fn, but with a
    lower memory cost.

    The input vmapped_fn should have in_axes = (None, None, ..., 0,0,...,0)

    Args:
        vmapped (func): vmapped function with in_axes = (None, None, ..., 0,0,...,0)
        start (int): The index where the first 0 appears in in_axes
        max_vmap (int) The max chunk size with which to evaluate the function

    Returns:
        chunked version of the function
    """
    import jax.numpy as jnp

    def chunked_fn(*args):
        batch_len = len(args[start])
        batch_slices = list(gen_batches(batch_len, max_vmap))
        res = [
            vmapped_fn(*args[:start], *[arg[slice] for arg in args[start:]])
            for slice in batch_slices
        ]
        # jnp.concatenate needs to act on arrays with the same shape, so pad the last array if necessary
        if batch_len / max_vmap % 1 != 0.0:
            diff = max_vmap - len(res[-1])
            res[-1] = jnp.pad(
                res[-1], [(0, diff), *[(0, 0)] * (len(res[-1].shape) - 1)]
            )
            return jnp.concatenate(res)[:-diff]
        else:
            return jnp.concatenate(res)

    return chunked_fn


def chunk_grad(grad_fn, max_vmap):
    """
    Convert a `jax.grad` function to an equivalent version that evaluated in chunks of size max_vmap.

    `grad_fn` should be of the form `jax.grad(fn(params, X, y), argnums=0)`, where `params` is a
    dictionary of `jnp.arrays`, `X, y` are `jnp.arrays` with the same-size leading axis, and `grad_fn`
    is a function that is vectorised along these axes (i.e. `in_axes = (None,0,0)`).

    The returned function evaluates the original function by splitting the batch evaluation into smaller chunks
    of size `max_vmap`, and has a lower memory footprint.

    Args:
        model (func): gradient function with the functional form jax.grad(loss(params, X,y), argnums=0)
        max_vmap (int): the size of the chunks

    Returns:
        chunked version of the function
    """
    import jax.numpy as jnp

    def chunked_grad(params, X, y):
        batch_slices = list(gen_batches(len(X), max_vmap))
        grads = [grad_fn(params, X[slice], y[slice]) for slice in batch_slices]
        grad_dict = {}
        for key_list in get_nested_keys(params):
            set_in_dict(
                grad_dict,
                key_list,
                jnp.mean(
                    jnp.array([get_from_dict(grad, key_list) for grad in grads]), axis=0
                ),
            )
        return grad_dict

    return chunked_grad


def chunk_loss(loss_fn, max_vmap):
    """
    Converts a loss function of the form `loss_fn(params, array1, array2)` to an equivalent version that
    evaluates `loss_fn` in chunks of size max_vmap. `loss_fn` should batch evaluate along the leading
    axis of `array1, array2` (i.e. `in_axes = (None,0,0)`).

    Args:
        loss_fn (func): function of form loss_fn(params, array1, array2)
        max_vmap (int): maximum chunk size

    Returns:
        chunked version of the function
    """
    import jax.numpy as jnp

    def chunked_loss(params, X, y):
        batch_slices = list(gen_batches(len(X), max_vmap))
        res = jnp.array(
            [loss_fn(params, *[X[slice], y[slice]]) for slice in batch_slices]
        )
        return jnp.mean(res)

    return chunked_loss


class _PrecomputedProbabilitySVC(ClassifierMixin, BaseEstimator):
    r"""SVC on a precomputed kernel, with probabilities that agree with it.

    ``predict`` is the SVC's own decision. The probabilities are
    :math:`\mathrm{softmax}(a\,d(x))` of its decision scores :math:`d` (for two
    classes, the sigmoid of :math:`a f(x)`), where one slope :math:`a > 0` is
    fitted to the scores of held-out samples (cross-validation). As :math:`a` is
    positive and there is no offset, the most probable class is always the
    predicted one. scikit-learn's calibration also fits an offset and may fit a
    negative slope; on small data ``predict`` then returned the wrong labels.
    """

    def __init__(self, C=1.0, random_state=None):
        self.C = C
        self.random_state = random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.pairwise = True  # cross-validation splits rows and columns
        return tags

    def _svc(self) -> SVC:
        return SVC(
            kernel="precomputed",
            C=self.C,
            break_ties=True,  # more than two classes: predict the highest score
            random_state=self.random_state,
        )

    def fit(self, K, y):
        """Fit the SVC on the kernel matrix ``K``, then the slope."""
        self.svc_ = self._svc().fit(K, y)
        self.classes_ = self.svc_.classes_
        self.n_features_in_ = self.svc_.n_features_in_
        _, index, counts = np.unique(y, return_inverse=True, return_counts=True)
        folds = min(5, int(counts.min()))
        if folds >= 2:
            held_out = cross_val_predict(
                self._svc(), K, y, cv=folds, method="decision_function"
            )
        else:  # a class with one sample cannot be held out
            held_out = self.svc_.decision_function(K)
        scores = _class_scores(held_out)

        def loss(log_slope):
            log_p = log_softmax(np.exp(log_slope) * scores, axis=1)
            return -log_p[np.arange(len(index)), index].mean()

        best = minimize_scalar(loss, bounds=(np.log(1e-2), np.log(1e2)))
        self.slope_ = float(np.exp(best.x))
        return self

    def decision_function(self, K):
        """The SVC's decision scores."""
        return self.svc_.decision_function(K)

    def predict(self, K):
        """The SVC's predicted classes."""
        return self.svc_.predict(K)

    def predict_proba(self, K):
        """Probability of every class, one column per entry of ``classes_``."""
        return softmax(self.slope_ * _class_scores(self.decision_function(K)), axis=1)


def _class_scores(decision: np.ndarray) -> np.ndarray:
    """One score per class; two classes have one value ``f``: ``(-f/2, f/2)``."""
    if decision.ndim == 1:
        return np.column_stack([-decision / 2, decision / 2])
    return decision


def input_scaler(rescale: bool):
    """The first preprocessing step of the quantum kernel classifiers.

    Args:
        rescale: ``True`` maps every feature to ``[-pi/2, pi/2]``; ``False`` leaves
            the data unchanged.

    Returns:
        An unfitted scikit-learn transformer.
    """
    if rescale:
        return MinMaxScaler(feature_range=(-np.pi / 2, np.pi / 2))
    return FunctionTransformer()


def make_kernel_classifier(classifier=None, C=1.0, random_state=None):
    """Build a fresh classifier that works on a precomputed kernel matrix.

    Used by the quantum kernel models (for example
    :class:`qcml.models.IQPKernelClassifier`) so that each call to ``fit``
    trains its own estimator and never shares state with another model.

    Args:
        classifier: ``None`` or ``"svc"`` for a precomputed-kernel SVC that
            supports ``predict_proba``,
            ``"perceptron"`` for :class:`qcml.models.KernelPerceptron`, or any
            scikit-learn estimator instance (it is cloned).
        C (float): Regularisation strength, applied when the estimator has a
            ``C`` parameter.
        random_state (int | None): Seed, applied when the estimator has a
            ``random_state`` parameter.

    Returns:
        An unfitted scikit-learn compatible estimator.
    """
    from sklearn.base import clone

    if classifier is None or classifier == "svc":
        return _PrecomputedProbabilitySVC(C=C, random_state=random_state)
    if classifier == "perceptron":
        from qcml.models.classical.kernel_perceptron import KernelPerceptron

        estimator = KernelPerceptron(kernel="precomputed")
    elif isinstance(classifier, str):
        raise ValueError(
            f"Unknown classifier {classifier!r}. Use None, 'svc', 'perceptron' or "
            "a scikit-learn estimator instance."
        )
    else:
        estimator = clone(classifier)

    params = estimator.get_params()
    updates = {}
    if "C" in params:
        updates["C"] = C
    if "random_state" in params and random_state is not None:
        updates["random_state"] = random_state
    return estimator.set_params(**updates)
