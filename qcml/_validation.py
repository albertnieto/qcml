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
"""Input checks shared by kernels, models, data generators and noise."""

from __future__ import annotations

import contextlib
import functools
import inspect
import numbers
from contextvars import ContextVar

import numpy as np


def _values(value) -> np.ndarray | None:
    """``value`` as a NumPy array, or ``None`` if JAX is only tracing it."""
    if type(value).__module__.split(".")[0] == "torch":
        value = value.detach().cpu()
    try:
        return np.asarray(value)
    except Exception as error:
        if type(error).__name__ != "TracerArrayConversionError":
            raise
        return None


def check_finite(name: str, value) -> None:
    """Raise ``ValueError`` if ``value`` holds NaN or infinity."""
    values = _values(value)
    numeric = values is not None and values.dtype.kind in "fc"
    if numeric and not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite, it holds NaN or infinity")


#: True while qcml itself calls a kernel on stacked arrays to build a whole table.
_BATCHES: ContextVar[bool] = ContextVar("qcml_batches", default=False)


@contextlib.contextmanager
def allow_batches():
    """Let kernels take stacked arrays, as ``k(X1[:, None, :], X2[None])``."""
    token = _BATCHES.set(True)
    try:
        yield
    finally:
        _BATCHES.reset(token)


def check_kernel_inputs(x1, x2) -> None:
    """Both inputs of a kernel: not empty, finite, same number of features."""
    ndim = max(np.ndim(x1), np.ndim(x2))
    if ndim > 2 and not _BATCHES.get():
        raise ValueError(
            "a kernel takes vectors (n_features,) or matrices "
            f"(n_samples, n_features), not an array of {ndim} dimensions"
        )
    for name, x in (("x1", x1), ("x2", x2)):
        values = _values(x)
        if values is None:
            continue
        if values.size == 0:
            raise ValueError(f"{name} is empty, its shape is {values.shape}")
        check_finite(name, values)
    n1, n2 = (np.shape(x)[-1] if np.ndim(x) else 1 for x in (x1, x2))
    if n1 != n2:
        raise ValueError(
            f"The two inputs have different numbers of features: {n1} and {n2}."
        )


def check_count(name: str, value, smallest: int = 1) -> None:
    """A whole number of at least ``smallest``."""
    whole = isinstance(value, numbers.Integral) and not isinstance(value, bool)
    if not whole or value < smallest:
        raise ValueError(
            f"{name} must be a whole number of at least {smallest}, got {value!r}"
        )


def check_number(name: str, value, *, zero: bool = False) -> None:
    """A finite number above 0, or from 0 with ``zero=True``."""
    bound = "0 or more" if zero else "above 0"
    if not isinstance(value, numbers.Real) or not (
        np.isfinite(value) and (value > 0 or (zero and value == 0))
    ):
        raise ValueError(f"{name} must be a finite number {bound}, got {value!r}")


# Model settings by name. A text (such as "auto") or None is left to the model.
_COUNTS = (
    "batch_size",
    "convergence_interval",
    "embedding_layers",
    "encoding_layers",
    "kernel_shape",
    "max_steps",
    "max_vmap",
    "n_episodes",
    "n_examples_predict",
    "n_input_copies",
    "n_iter",
    "n_layers",
    "n_qchannels",
    "n_qfeatures",
    "qkernel_shape",
    "rand_depth",
    "rand_rot",
    "repeats",
    "trotter_steps",
    "variational_layers",
)
_POSITIVE = (
    "C",
    "gamma_factor",
    "learning_rate",
    "learning_rate_init",
    "scaling",
    "t",
    "temperature",
    "var",
)


def check_parameters(estimator) -> None:
    """Check the settings of a model before it is trained.

    Raises:
        ValueError: Names the setting and what it may be.
    """
    values = estimator.get_params(deep=False)
    choices = getattr(estimator, "_choices", {})
    for name, value in values.items():
        if name in choices:
            if value not in choices[name]:
                raise ValueError(
                    f"{name} must be one of {list(choices[name])}, got {value!r}"
                )
        elif value is None or isinstance(value, str):
            continue
        elif name in _COUNTS:
            check_count(name, value)
        elif name in _POSITIVE:
            check_number(name, value)
        elif name == "convergence_threshold":
            check_number(name, value, zero=True)
        elif name == "max_iter" and value != -1:  # -1: scikit-learn's "no limit"
            check_count(name, value)


# Arguments of the data generators, by name.
_GENERATOR_COUNTS = {
    "n_samples": 1,
    "n_features": 1,
    "n_spins": 1,
    "n_qubits": 1,
    "manifold_dimension": 1,
    "height": 1,
    "width": 1,
    "shots": 1,
    "n_nodes": 1,
    "n_bits": 1,
    "n_functions": 1,
    "rows": 1,
    "columns": 1,
}
_GENERATOR_NUMBERS = (
    "noise",
    "noise_std",
    "margin",
    "disorder",
    "max_ratio",
    "tolerance",
    "edge_probability",
)

_MAX_TRIES = 100_000


def tries(give_up: str):
    """Attempts of a draw-until-it-fits loop; ``ValueError`` if none fits.

    Use as ``for _ in tries(...):`` with a ``break`` when the draw is accepted.
    """
    yield from range(_MAX_TRIES)
    raise ValueError(f"no draw out of {_MAX_TRIES} fitted; {give_up}")


def check_generator(generate):
    """Make a data generator reject counts and noise levels that make no sense."""
    signature = inspect.signature(generate)

    @functools.wraps(generate)
    def checked(*args, **kwargs):
        given = signature.bind_partial(*args, **kwargs).arguments
        for name, value in given.items():
            if name in _GENERATOR_COUNTS and value is not None:
                check_count(name, value, _GENERATOR_COUNTS[name])
            elif name in _GENERATOR_NUMBERS and value is not None:
                check_number(name, value, zero=True)
        return generate(*args, **kwargs)

    return checked
