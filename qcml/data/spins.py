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

"""Data made of spins (bits): "spin blobs" and Ising samples.

Source: adapted from XanaduAI/qml-benchmarks, commit 95e5a07e8e9e75ba7e24e67fb32b030112a1309a,
``src/qml_benchmarks/data/spin_blobs.py`` and ``data/ising.py``. Differs: spin blobs flip
every bit on its own (upstream draws how many to flip from the binomial distribution,
which is the same law); Ising samples come from Gibbs sampling, not Metropolis steps.
Values are returned as bits ``0, 1``.
"""

from __future__ import annotations

import numpy as np
from sklearn.utils import check_random_state

__all__ = ["generate_spin_blobs", "generate_8blobs", "generate_ising"]


from qcml._validation import check_generator


@check_generator
def generate_spin_blobs(
    n_samples,
    n_spins,
    n_blobs,
    p=0.01,
    peak_spins=None,
    peak_probabilities=None,
    random_state=None,
):
    """Bit strings close to a few chosen "peak" strings.

    Each sample picks a peak and flips every one of its bits with probability
    ``p``. The class of a sample is the peak it came from. It is the version of
    Gaussian blobs for bits.

    Args:
        n_samples (int): Number of samples.
        n_spins (int): Number of bits.
        n_blobs (int): Number of peaks and of classes.
        p (float): Probability that a bit is flipped.
        peak_spins (array or None): The peaks, shape ``(n_blobs, n_spins)`` with
            values ``-1`` and ``1``. ``None``: distinct random strings.
        peak_probabilities (array or None): How likely each peak is. ``None``:
            all equally.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(n_samples, n_spins)`` with
        values ``0`` and ``1``, and ``y`` (``-1, 1`` for two blobs, else
        ``0, 1, ...``).

    Raises:
        ValueError: For more blobs than there are bit strings, or peaks of the
            wrong shape.

    Example:
        >>> X, y = generate_spin_blobs(6, n_spins=4, n_blobs=3, random_state=0)
        >>> X.shape
        (6, 4)
    """
    rng = check_random_state(random_state)
    if peak_spins is None:
        if n_blobs > 2**n_spins:
            raise ValueError(f"{n_spins} spins cannot give {n_blobs} different peaks.")
        peaks: list[tuple] = []
        while len(peaks) < n_blobs:
            peak = tuple(rng.choice([-1, 1], size=n_spins))
            if peak not in peaks:
                peaks.append(peak)
        peak_spins = peaks
    peaks_array = np.asarray(peak_spins)
    if peaks_array.shape != (n_blobs, n_spins):
        raise ValueError(
            f"peak_spins must have shape {(n_blobs, n_spins)}, got {peaks_array.shape}."
        )
    labels = rng.choice(n_blobs, size=n_samples, p=peak_probabilities)
    flips = np.where(rng.rand(n_samples, n_spins) < p, -1, 1)
    X = ((peaks_array[labels] * flips + 1) // 2).astype(int)
    y = np.where(labels == 0, -1, 1) if n_blobs == 2 else labels
    return X, y


def _eight_peaks() -> np.ndarray:
    """The eight 4 x 4 pictures of qml-benchmarks, as rows of -1 and 1."""
    pictures = [
        "##.. ##.. .... ....",
        "..## ..## .... ....",
        ".... .... ##.. ##..",
        ".... .... ..## ..##",
        ".... .##. .##. ....",
        "#... .#.. ..#. ...#",
        "...# ..#. .#.. #...",
        "#..# .... .... #..#",
    ]
    return np.array(
        [[1 if c == "#" else -1 for c in pic if c != " "] for pic in pictures]
    )


@check_generator
def generate_8blobs(n_samples, p=0.01, random_state=None):
    """:func:`generate_spin_blobs` with eight fixed 4 x 4 pictures as peaks.

    Args:
        n_samples (int): Number of samples.
        p (float): Probability that a pixel is flipped.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(n_samples, 16)`` and ``y`` in
        ``0, ..., 7``.
    """
    return generate_spin_blobs(
        n_samples, 16, 8, p=p, peak_spins=_eight_peaks(), random_state=random_state
    )


@check_generator
def generate_ising(
    n_samples, J, b, T, n_warmup=1000, thinning=1, random_state=None
) -> tuple[np.ndarray, None]:
    """Samples of an Ising model, ``p(s)`` proportional to ``exp(-H(s) / T)``.

    ``H(s) = -1/2 sum_ij J_ij s_i s_j - sum_i b_i s_i`` with spins ``s_i`` in
    ``{-1, 1}``. The diagonal of ``J`` only adds a constant and is ignored.

    The samples come from Gibbs sampling: spins are redrawn one at a time from
    their probability given all the others. (qml-benchmarks uses Metropolis
    steps with the same target; at high temperature those can get stuck in an
    even/odd pattern, so qcml does not.) Low temperatures mix slowly: increase
    ``n_warmup`` and ``thinning`` there.

    This data has **no labels**. It is for generative models, not for the
    classification benchmark.

    Args:
        n_samples (int): Number of samples.
        J (array): Couplings, shape ``(n_spins, n_spins)``.
        b (array): Fields, shape ``(n_spins,)``.
        T (float): Temperature, above 0.
        n_warmup (int): Sweeps thrown away at the start. One sweep redraws
            ``n_spins`` spins.
        thinning (int): Sweeps between two samples.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, None]: ``X`` of shape ``(n_samples, n_spins)`` with values
        ``0`` (spin -1) and ``1`` (spin 1), and ``None``.

    Raises:
        ValueError: If ``T`` is not positive or the shapes do not match.
    """
    rng = check_random_state(random_state)
    b = np.asarray(b, dtype=float)
    J = np.asarray(J, dtype=float)
    n_spins = b.size
    if T <= 0:
        raise ValueError(f"T must be positive, got {T}.")
    if b.ndim != 1 or J.shape != (n_spins, n_spins):
        raise ValueError("J must be (n, n) and b must be (n,).")
    couplings = (J + J.T) / 2
    np.fill_diagonal(couplings, 0.0)
    spins = rng.choice([-1.0, 1.0], size=n_spins)

    def sweep() -> None:
        for i, u in zip(
            rng.randint(n_spins, size=n_spins), rng.rand(n_spins), strict=True
        ):
            field = couplings[i] @ spins + b[i]
            # P(s_i = 1 | others) = 1 / (1 + exp(-2 field / T))
            spins[i] = 1.0 if u < 0.5 * (1.0 + np.tanh(field / T)) else -1.0

    for _ in range(n_warmup):
        sweep()
    X = np.empty((n_samples, n_spins), dtype=int)
    for k in range(n_samples):
        for _ in range(thinning):
            sweep()
        X[k] = spins > 0
    return X, None
