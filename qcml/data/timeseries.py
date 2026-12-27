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
r"""Time series: predict the next value of a system from its past.

Each sample is a moment in time: the features are what is known then, and the
target is a later value. The samples are **in time order**, so they must not be
split at random: a model would learn from the future. ``run_benchmark`` keeps
the order for the datasets here (and with ``ordered=True`` for your own): it
trains on the earlier part and tests on the later part.

The three systems are the usual tests of reservoir computing and forecasting.

Example:
    >>> from qcml.data.timeseries import generate_mackey_glass
    >>> X, y = generate_mackey_glass(100, random_state=0)
    >>> X.shape, y.shape
    ((100, 4), (100,))
"""

from __future__ import annotations

import numpy as np
from sklearn.utils import check_random_state

__all__ = ["generate_lorenz", "generate_mackey_glass", "generate_narma", "windows"]


from qcml.data._checks import check_n_samples


def windows(series, n_lags: int, spacing: int = 1, horizon: int = 1):
    r"""Turn a series into samples ``(past values, later value)``.

    Sample ``t`` has the features
    :math:`x_t, x_{t - s}, \dots, x_{t - (L-1)s}` and the target
    :math:`x_{t + h}`, for ``n_lags`` :math:`L`, ``spacing`` :math:`s` and
    ``horizon`` :math:`h`. The samples are returned in time order.

    Args:
        series: One value per time step.
        n_lags: Past values per sample.
        spacing: Time steps between them.
        horizon: How far ahead the target is.

    Returns:
        ``(X, y)`` with ``len(series) - (n_lags - 1) * spacing - horizon`` rows.

    Raises:
        ValueError: If a number is below 1 or the series is too short.

    Example:
        >>> X, y = windows([0, 1, 2, 3, 4], n_lags=2)
        >>> X.tolist(), y.tolist()
        ([[1.0, 0.0], [2.0, 1.0], [3.0, 2.0]], [2.0, 3.0, 4.0])
    """
    series = np.asarray(series, dtype=float)
    if min(n_lags, spacing, horizon) < 1:
        raise ValueError("n_lags, spacing and horizon must be at least 1")
    first = (n_lags - 1) * spacing
    count = len(series) - first - horizon
    if series.ndim != 1 or count < 1:
        raise ValueError("the series is too short or not one-dimensional")
    now = first + np.arange(count)
    X = np.stack([series[now - lag * spacing] for lag in range(n_lags)], axis=1)
    return X, series[now + horizon]


@check_n_samples
def generate_narma(n_samples, order=10, random_state=None):
    r"""The NARMA task (Atiya and Parlos, 2000).

    Random inputs :math:`u_t \in [0, 0.5]` drive

    .. math::
        y_{t+1} = 0.3 y_t + 0.05 y_t \sum_{i=0}^{m-1} y_{t-i}
                  + 1.5 u_{t-m+1} u_t + 0.1

    with memory length ``order`` :math:`m`. The features are the last ``order``
    inputs, the target is :math:`y_{t+1}`: a model must remember and combine
    them.

    Args:
        n_samples (int): Number of time steps.
        order (int): Memory length, 2 to 10 (10 is the usual "NARMA10").
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(n_samples, order)`` and ``y``.

    Raises:
        ValueError: If ``order`` is out of range (above 10 the sum diverges).
    """
    if not 2 <= order <= 10:
        raise ValueError("order must be between 2 and 10")
    rng = check_random_state(random_state)
    washout = 100
    total = washout + n_samples + order
    u = rng.uniform(0, 0.5, total)
    y = np.zeros(total + 1)
    for t in range(order - 1, total):
        y[t + 1] = (
            0.3 * y[t]
            + 0.05 * y[t] * y[t - order + 1 : t + 1].sum()
            + 1.5 * u[t - order + 1] * u[t]
            + 0.1
        )
    now = washout + np.arange(n_samples)
    X = np.stack([u[now - lag] for lag in range(order)], axis=1)
    return X, y[now + 1]


def _rk4(rate, state, step: float):
    k1 = rate(state)
    k2 = rate(state + step / 2 * k1)
    k3 = rate(state + step / 2 * k2)
    k4 = rate(state + step * k3)
    return state + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


@check_n_samples
def generate_mackey_glass(
    n_samples, n_lags=4, spacing=6, horizon=6, delay=17, random_state=None
):
    r"""The Mackey-Glass series (Mackey and Glass, 1977).

    A blood cell model with a delay :math:`\tau`, chaotic for
    :math:`\tau = 17`:

    .. math::
        \dot x = \frac{0.2 x(t - \tau)}{1 + x(t - \tau)^{10}} - 0.1 x(t) .

    One sample per time unit. By default the features are
    :math:`x_t, x_{t-6}, x_{t-12}, x_{t-18}` and the target :math:`x_{t+6}`.
    The seed changes the start.

    Args:
        n_samples (int): Number of samples.
        n_lags (int): Past values per sample.
        spacing (int): Time units between them.
        horizon (int): How far ahead the target is.
        delay (int): The delay :math:`\tau`.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(n_samples, n_lags)`` and ``y``.

    Raises:
        ValueError: If a size is below 1.
    """
    if min(n_samples, delay) < 1:
        raise ValueError("n_samples and delay must be at least 1")
    rng = check_random_state(random_state)
    per_unit, washout = 10, 500
    step = 1 / per_unit
    need = washout + n_samples + (n_lags - 1) * spacing + horizon
    lag = delay * per_unit
    x = np.empty(need * per_unit + lag + 1)
    x[: lag + 1] = 1.2 + rng.uniform(-0.1, 0.1)
    for i in range(lag, len(x) - 1):
        past = x[i - lag]
        drive = 0.2 * past / (1 + past**10)
        x[i + 1] = _rk4(lambda v, d=drive: d - 0.1 * v, x[i], step)
    series = x[lag::per_unit][washout:need]
    return windows(series, n_lags, spacing, horizon)


@check_n_samples
def generate_lorenz(n_samples, step=0.1, random_state=None):
    r"""The Lorenz system (Lorenz, 1963): predict the next point of :math:`x`.

    .. math::
        \dot x = 10 (y - x), \quad \dot y = x (28 - z) - y, \quad
        \dot z = x y - \tfrac83 z .

    The features are :math:`(x, y, z)` now, divided by 20, 20 and 30 to be of
    order one; the target is :math:`x / 20` one ``step`` later. The seed changes
    the start.

    Args:
        n_samples (int): Number of samples.
        step (float): Time between samples.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(n_samples, 3)`` and ``y``.

    Raises:
        ValueError: If ``n_samples`` or ``step`` is not positive.
    """
    if n_samples < 1 or step <= 0:
        raise ValueError("n_samples and step must be positive")
    rng = check_random_state(random_state)

    def rate(v):
        x, y, z = v
        return np.array([10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z])

    inner = max(1, int(np.ceil(step / 0.01)))
    state = np.array([1.0, 1.0, 20.0]) + rng.uniform(-1, 1, 3)
    points = []
    washout = 200
    for _ in range(washout + n_samples + 1):
        for _ in range(inner):
            state = _rk4(rate, state, step / inner)
        points.append(state)
    scaled = np.array(points[washout:]) / [20, 20, 30]
    return scaled[:-1], scaled[1:, 0]
