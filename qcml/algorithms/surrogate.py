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

r"""Classical copies ("surrogates") of quantum models.

A circuit that receives its inputs as rotation angles computes a short Fourier
series of them, ``f(x) = sum_w a_w cos(w x) + b_w sin(w x)``. That makes it
possible to copy a trained model exactly (Schreiber, Eisert and Meyer,
arXiv:2206.11740), or to train a classical model on the same frequencies, also
a random part of them (Landman et al., arXiv:2210.13200). If the classical model
does as well, the quantum one gives no advantage on that task.

Versions read: arXiv:2206.11740v1 and arXiv:2210.13200v1.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from qcml.algorithms.common import as_backend
from qcml.backends import Backend
from qcml.circuits import Circuit, Parameter

_MAX_FREQUENCIES = 200_000
_ROTATIONS = frozenset({"rx", "ry", "rz", "p", "rxx", "ryy", "rzz"})


def circuit_frequencies(circuit: Circuit) -> tuple[int, ...]:
    """Highest frequency of each input of a circuit.

    The parameters of the circuit are the inputs. It is the number of rotation
    gates that receive the input (counted ``|scale|`` times).

    Raises:
        ValueError: If an input is used in another kind of gate, with a scale
            that is not a whole number, or not at all.
    """
    if circuit.n_params == 0:
        raise ValueError("the circuit has no parameter to use as an input")
    highest = [0] * circuit.n_params
    for gate in circuit.gates:
        for value in gate[2:]:
            if not isinstance(value, Parameter):
                continue
            if gate[0] not in _ROTATIONS:
                raise ValueError(f"inputs must enter a rotation, not {gate[0]!r}")
            if not float(value.scale).is_integer():
                raise ValueError(
                    f"input {value.index} has scale {value.scale}: it must be a "
                    "whole number"
                )
            highest[value.index] += int(abs(value.scale))
    if 0 in highest:
        raise ValueError(f"input {highest.index(0)} is not used by the circuit")
    return tuple(highest)


def _half_spectrum(highest: Sequence[int]) -> np.ndarray:
    """All whole frequency vectors, one of each pair ``w``, ``-w``, zero first."""
    size = np.prod([2.0 * h + 1 for h in highest])
    if size > _MAX_FREQUENCIES:
        raise ValueError(
            f"{size:.0f} frequencies are too many; use RandomFourierSurrogate"
        )
    axes = [np.arange(-h, h + 1) for h in highest]
    every = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    every = every.reshape(-1, len(highest))
    # The list runs from the most negative to the most positive: the middle is 0.
    return every[len(every) // 2 :]


def _check_highest(highest) -> tuple[int, ...]:
    highest = tuple(highest)
    if not highest or any(h < 0 or int(h) != h for h in highest):
        raise ValueError(f"frequencies must be whole numbers of 0 or more: {highest}")
    return tuple(int(h) for h in highest)


def _check_inputs(X, n_features: int) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != n_features:
        raise ValueError(f"X must have shape (n, {n_features} features): {X.shape}")
    return X


class _Series(RegressorMixin, BaseEstimator):
    """A ridge fit on ``cos(w x)`` and ``sin(w x)`` (Eq. 19 of Landman et al.)."""

    def _design(self, X: np.ndarray) -> np.ndarray:
        angles = X @ self.frequencies_.T
        return np.hstack([np.cos(angles), np.sin(angles)])

    def _solve(self, X: np.ndarray, y) -> None:
        design = self._design(X)
        y = np.asarray(y, dtype=float)
        if self.ridge < 0:
            raise ValueError(f"ridge must not be negative, got {self.ridge}")
        rows, columns = design.shape
        # Both give the w that minimises |Aw - y|^2 + ridge |w|^2; the matrix to
        # solve has the smaller of the two sides.
        if self.ridge and columns > rows:
            kernel = design @ design.T + self.ridge * np.eye(rows)
            weights = design.T @ np.linalg.solve(kernel, y)
        elif self.ridge:
            stacked = np.vstack([design, np.sqrt(self.ridge) * np.eye(columns)])
            target = np.concatenate([y, np.zeros(columns)])
            weights = np.linalg.lstsq(stacked, target, rcond=None)[0]
        else:
            weights = np.linalg.lstsq(design, y, rcond=None)[0]
        self.coef_cos_, self.coef_sin_ = np.split(weights, 2)

    def predict(self, X) -> np.ndarray:
        """The values of the series at the rows of ``X``."""
        check_is_fitted(self, "coef_cos_")
        X = _check_inputs(X, self.n_features_in_)
        return self._design(X) @ np.concatenate([self.coef_cos_, self.coef_sin_])


class FourierSurrogate(_Series):
    """A classical model with all frequencies up to the given ones.

    Args:
        max_frequencies: Highest frequency of each feature.
        ridge: Penalty on large coefficients.

    Attributes:
        frequencies_: One row per frequency, one of each pair ``w``, ``-w``.
        coef_cos_: Coefficient of ``cos(w x)``.
        coef_sin_: Coefficient of ``sin(w x)``.
    """

    def __init__(
        self, max_frequencies: Sequence[int] = (1,), ridge: float = 1e-8
    ) -> None:
        self.max_frequencies = max_frequencies
        self.ridge = ridge

    def fit(self, X, y) -> FourierSurrogate:
        """Fit the coefficients to data."""
        highest = _check_highest(self.max_frequencies)
        X = _check_inputs(X, len(highest))
        self.n_features_in_ = len(highest)
        self.frequencies_ = _half_spectrum(highest)
        self._solve(X, y)
        return self


def fourier_surrogate(
    circuit: Circuit,
    observable: Sequence[tuple[str, float]],
    shots: int | None = None,
    seed: int = 0,
    backend: str | Backend = "qcml",
) -> FourierSurrogate:
    """Copy a trained quantum model into a classical one (Eqs. 5 to 8).

    The model is ``x -> <observable>`` after ``circuit``, whose parameters are
    the inputs ``x`` (bind the trained weights first). It is run on an even grid
    of ``2 w_max + 1`` points per input, which fixes every coefficient.

    Args:
        circuit: The circuit, see :func:`circuit_frequencies`.
        observable: ``(word, coefficient)`` pairs.
        shots: Estimate each grid value from this many runs.
        seed: Seed of the runs.
        backend: Name or :class:`~qcml.backends.Backend`.

    Returns:
        A fitted :class:`FourierSurrogate`.

    Examples:
        >>> from qcml.algorithms import fourier_surrogate
        >>> from qcml.circuits import Circuit, Parameter
        >>> circuit = Circuit(1, [("rx", (0,), Parameter(0))])
        >>> copy = fourier_surrogate(circuit, [("Z", 1.0)])
        >>> round(float(copy.predict([[1.0]])[0]), 6)  # cos(1)
        0.540302
    """
    highest = circuit_frequencies(circuit)
    _half_spectrum(highest)  # refuse sizes that are too large before running
    axes = [2 * np.pi * np.arange(2 * h + 1) / (2 * h + 1) for h in highest]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    grid = grid.reshape(-1, len(highest))
    values = as_backend(backend).expectation(
        circuit, observable, grid, shots=shots, seed=seed
    )
    return FourierSurrogate(highest, ridge=0).fit(grid, np.asarray(values))


class RandomFourierSurrogate(_Series):
    """Random Fourier features on the frequencies of a quantum circuit.

    Algorithms 1 to 3 of Landman et al.: draw frequencies, then fit a linear
    ridge regression on their cosines and sines.

    Args:
        max_frequencies: Highest frequency of each feature.
        n_frequencies: ``D``, the number drawn.
        sampling: ``"distinct"``: different frequencies, all equally likely.
            ``"tree"``: as often as the circuit's gates produce them.
            ``"grid"``: from a regular grid with step ``grid_step``.
        grid_step: Step of the grid.
        ridge: Penalty on large coefficients.
        random_state: Seed.

    Attributes:
        frequencies_: The frequencies used, one per row.
        coef_cos_: Coefficient of ``cos(w x)``.
        coef_sin_: Coefficient of ``sin(w x)``.
    """

    def __init__(
        self,
        max_frequencies: Sequence[int] = (1,),
        n_frequencies: int = 100,
        sampling: str = "distinct",
        grid_step: float = 1.0,
        ridge: float = 1e-8,
        random_state: int | None = 0,
    ) -> None:
        self.max_frequencies = max_frequencies
        self.n_frequencies = n_frequencies
        self.sampling = sampling
        self.grid_step = grid_step
        self.ridge = ridge
        self.random_state = random_state

    def _draw(self, highest: tuple[int, ...]) -> np.ndarray:
        rng = np.random.default_rng(self.random_state)
        count = self.n_frequencies
        if self.sampling == "distinct":
            every = _half_spectrum(highest)
            keep = rng.choice(len(every), size=min(count, len(every)), replace=False)
            return every[np.sort(keep)]
        if self.sampling == "tree":
            # One path per gate: the difference of two of its eigenvalues +-1/2.
            return np.stack(
                [
                    rng.binomial(h, 0.5, count) - rng.binomial(h, 0.5, count)
                    for h in highest
                ],
                axis=1,
            )
        if self.grid_step <= 0:
            raise ValueError(f"grid_step must be positive, got {self.grid_step}")
        # The first feature needs no negative values: w and -w are the same.
        axes = [
            np.arange(0 if i == 0 else -h, h + self.grid_step / 2, self.grid_step)
            for i, h in enumerate(highest)
        ]
        sizes = [len(a) for a in axes]
        return np.stack(
            [a[rng.integers(s, size=count)] for a, s in zip(axes, sizes, strict=True)],
            axis=1,
        )

    def fit(self, X, y) -> RandomFourierSurrogate:
        """Draw the frequencies and fit their coefficients."""
        highest = _check_highest(self.max_frequencies)
        X = _check_inputs(X, len(highest))
        if self.sampling not in ("distinct", "tree", "grid"):
            raise ValueError(
                f"sampling must be distinct, tree or grid: {self.sampling}"
            )
        if self.n_frequencies < 1:
            raise ValueError(f"n_frequencies must be at least 1: {self.n_frequencies}")
        self.n_features_in_ = len(highest)
        self.frequencies_ = self._draw(highest)
        self._solve(X, y)
        return self
