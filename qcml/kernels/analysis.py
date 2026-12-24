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

"""Tools to compare kernels: alignment, model complexity and geometric difference.

These work on Gram matrices (NumPy arrays), so they accept any kernel, classical
or quantum. The model complexity, the geometric difference and the effective
dimension are from Huang et al., "Power of data in quantum machine learning",
Nature Communications 12, 2631 (2021), arXiv:2011.01938. They help to answer
the question "can a quantum kernel have an advantage over a classical one on
this data?" before any model is trained:

* a small geometric difference ``g(K_classical || K_quantum)`` (close to 1)
  means the classical kernel is at least about as good on any labels;
* a large one means there are labels where the quantum kernel generalises
  better (this is necessary, not sufficient: it says nothing about your labels).

Example:
    >>> import numpy as np
    >>> y = np.array([1.0, 1.0, -1.0, -1.0])
    >>> K = np.outer(y, y)
    >>> round(kernel_target_alignment(K, y), 6)
    1.0
"""

from __future__ import annotations

import warnings

import numpy as np

__all__ = [
    "normalize_trace",
    "kernel_target_alignment",
    "model_complexity",
    "geometric_difference",
    "effective_dimension",
    "check_gram",
    "nearest_psd",
    "center_gram",
    "kernel_concentration",
    "KernelConcentrationWarning",
    "sample_kernel",
    "depolarize_kernel",
    "classical_shadows",
    "shadow_gram",
]

_TOL = 1e-12


def _as_gram(K, name: str = "K") -> np.ndarray:
    K = np.asarray(K, dtype=float)
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError(f"{name} must be a square matrix, got shape {K.shape}.")
    if not np.allclose(K, K.T, atol=1e-8 * max(1.0, np.abs(K).max())):
        raise ValueError(f"{name} must be symmetric.")
    return (K + K.T) / 2


def _eigh(K: np.ndarray):
    """Eigen-decomposition of a symmetric PSD matrix; tiny negatives set to 0."""
    w, U = np.linalg.eigh(K)
    scale = max(w.max(), 0.0)
    if w.min() < -1e-8 * max(scale, 1.0):
        raise ValueError("The matrix is not positive semi-definite.")
    return np.clip(w, 0.0, None), U


def _check_invertible(w: np.ndarray, regularization: float, name: str) -> None:
    if regularization < 0:
        raise ValueError("regularization must be >= 0.")
    if regularization == 0 and w.min() <= _TOL * max(w.max(), 1.0):
        raise ValueError(
            f"{name} is singular (smallest eigenvalue {w.min():.2e}), so its inverse "
            "does not exist. Use regularization > 0."
        )


def normalize_trace(K) -> np.ndarray:
    """Scale a Gram matrix so that ``trace(K) == N`` (``N`` = number of samples).

    This is the normalisation assumed by the bounds of Huang et al. A fidelity
    kernel already has ``K(x, x) = 1`` and is unchanged.
    """
    K = _as_gram(K)
    trace = np.trace(K)
    if trace <= 0:
        raise ValueError("The trace of K must be positive.")
    return K * (len(K) / trace)


def kernel_target_alignment(K, y, centered: bool = False) -> float:
    r"""Alignment between a kernel and the labels (Cristianini et al., 2001).

    .. math::
        A(K, y) = \frac{\langle K, y y^\top\rangle_F}{\lVert K\rVert_F\,
        \lVert y y^\top\rVert_F}
        = \frac{y^\top K y}{\lVert K\rVert_F\,\lVert y\rVert^2}.

    It is 1 when ``K = y yᵀ`` (the kernel puts equal labels together and
    different labels apart) and is used to train quantum kernels
    (Hubregtsen et al., 2022). With ``centered=True`` the kernel and the
    labels are centred first, which removes the effect of unbalanced classes.

    Args:
        K: Gram matrix of the training data, shape ``(N, N)``.
        y: Labels with shape ``(N,)``, for example ``-1`` and ``1``.
        centered: Use the centred alignment.

    Returns:
        A number in ``[-1, 1]``.

    Raises:
        ValueError: If the shapes do not match or ``K`` or ``y`` is constant
            and zero after centring.
    """
    K = _as_gram(K)
    y = np.asarray(y, dtype=float).ravel()
    if len(y) != len(K):
        raise ValueError(f"y has {len(y)} entries but K is {len(K)} x {len(K)}.")
    if centered:
        H = np.eye(len(K)) - 1.0 / len(K)
        K = H @ K @ H
        y = H @ y
    denominator = np.linalg.norm(K) * (y @ y)
    if denominator == 0:
        raise ValueError("The alignment is undefined for a zero kernel or zero labels.")
    return float(y @ K @ y / denominator)


def model_complexity(
    K, y, regularization: float = 0.0, normalize: bool = True
) -> float:
    r"""Model complexity ``s_K`` of Huang et al. (2021, Eq. 4 and Eq. F1).

    .. math::
        s_K = y^\top (K + \lambda I)^{-1} K (K + \lambda I)^{-1} y .

    For ``regularization = 0`` this is ``yᵀ K⁻¹ y``. It equals the squared norm
    ``‖w‖²`` of the weights of the trained model, and the prediction error is
    bounded by about ``sqrt(s_K / N)``: **a smaller value means the kernel
    fits these labels with fewer training points**.

    Args:
        K: Gram matrix, shape ``(N, N)``.
        y: Target values, shape ``(N,)``.
        regularization: The ridge parameter ``λ >= 0``.
        normalize: Rescale ``K`` to ``trace(K) = N`` first, as the paper does.
            Needed to compare different kernels.

    Returns:
        The model complexity (a non-negative number).

    Raises:
        ValueError: If ``K`` is singular and ``regularization`` is 0, or it is
            not symmetric positive semi-definite.
    """
    K = normalize_trace(K) if normalize else _as_gram(K)
    y = np.asarray(y, dtype=float).ravel()
    if len(y) != len(K):
        raise ValueError(f"y has {len(y)} entries but K is {len(K)} x {len(K)}.")
    w, U = _eigh(K)
    _check_invertible(w, regularization, "K")
    coefficients = U.T @ y
    return float(np.sum(w / (w + regularization) ** 2 * coefficients**2))


def geometric_difference(
    K1, K2, regularization: float = 0.0, normalize: bool = True
) -> float:
    r"""Geometric difference ``g(K1 || K2)`` of Huang et al. (2021, Eq. 5).

    .. math::
        g(K_1 \Vert K_2) = \sqrt{\big\lVert \sqrt{K_2}\,
        K_1^{-1}\sqrt{K_2} \big\rVert_\infty}

    With ``regularization = λ > 0``, ``K1⁻¹`` is replaced by ``K1 (K1 + λI)⁻²``
    (Appendix G, Eq. G4, where ``K1`` is the classical kernel; Appendix F
    writes the same thing with the subscripts swapped).

    It does not depend on the labels, and for any labels
    ``s(K1) <= g² · s(K2)``. So with ``K1`` a classical kernel and ``K2`` a
    quantum kernel, ``g`` close to 1 means that the classical kernel is
    competitive on every labelling, and a large ``g`` means that some
    labelling is much easier for the quantum kernel.

    Args:
        K1: Gram matrix of the first (for example classical) kernel.
        K2: Gram matrix of the second (for example quantum) kernel, on the same
            points.
        regularization: The ridge parameter ``λ >= 0``.
        normalize: Rescale both kernels to ``trace = N`` first, as the paper does.

    Returns:
        ``g >= 0``. ``g(K, K) = 1`` for an invertible ``K`` without regularization.

    Raises:
        ValueError: If the shapes differ, a matrix is not symmetric positive
            semi-definite, or ``K1`` is singular with ``regularization = 0``.
    """
    K1 = normalize_trace(K1) if normalize else _as_gram(K1, "K1")
    K2 = normalize_trace(K2) if normalize else _as_gram(K2, "K2")
    if K1.shape != K2.shape:
        raise ValueError(f"K1 {K1.shape} and K2 {K2.shape} must have the same shape.")
    w1, U1 = _eigh(K1)
    _check_invertible(w1, regularization, "K1")
    f1 = (U1 * (w1 / (w1 + regularization) ** 2)) @ U1.T
    w2, U2 = _eigh(K2)
    root2 = (U2 * np.sqrt(w2)) @ U2.T
    middle = root2 @ f1 @ root2
    return float(np.sqrt(max(np.linalg.eigvalsh((middle + middle.T) / 2).max(), 0.0)))


def effective_dimension(K, normalize: bool = True) -> float:
    r"""Effective dimension ``d`` of the data in the feature space of a kernel.

    With the eigenvalues ``t_1 >= ... >= t_N`` of the Gram matrix
    (``sum t = N``), Huang et al. (2021, Eq. F12) use

    .. math::
        d = \sum_{k=1}^{N} \frac{1}{N - k + 1}\sum_{l=k}^{N} t_l .

    It is 1 when all points have the same feature vector (``t_1 = N``) and
    ``N`` when they are all orthogonal (``K = I``). The paper prints the
    factor as ``1/(N-k)``; ``1/(N-k+1)`` is the one that gives these two limits.

    Args:
        K: Gram matrix, shape ``(N, N)``.
        normalize: Rescale ``K`` to ``trace(K) = N`` first.

    Returns:
        A number between 1 and ``N``.
    """
    K = normalize_trace(K) if normalize else _as_gram(K)
    t = np.sort(_eigh(K)[0])[::-1]
    tail_sums = np.cumsum(t[::-1])[::-1]  # sum_{l >= k} t_l
    counts = np.arange(len(t), 0, -1)  # N - k + 1
    return float(np.sum(tail_sums / counts))


def check_gram(K, tol: float = 1e-8) -> dict:
    """Is ``K`` a valid training kernel matrix?

    A valid one is symmetric and **positive semi-definite** (no negative
    eigenvalue). Measured or approximate kernels often fail this a little.

    Args:
        K: Square matrix.
        tol: Allowed error, relative to the largest entry or eigenvalue.

    Returns:
        dict: ``symmetric`` (bool), ``asymmetry`` (largest ``|K - K.T|``),
        ``min_eigenvalue``, ``max_eigenvalue`` (of the symmetric part),
        ``positive_semidefinite`` (bool) and ``unit_diagonal`` (bool).

    Raises:
        ValueError: If ``K`` is not a finite square matrix.

    Example:
        >>> report = check_gram([[1.0, 2.0], [2.0, 1.0]])
        >>> report["positive_semidefinite"], round(report["min_eigenvalue"], 6)
        (False, -1.0)
    """
    K = _square(K)
    asymmetry = float(np.abs(K - K.T).max())
    w = np.linalg.eigvalsh((K + K.T) / 2)
    return {
        "symmetric": asymmetry <= tol * max(1.0, np.abs(K).max()),
        "asymmetry": asymmetry,
        "min_eigenvalue": float(w[0]),
        "max_eigenvalue": float(w[-1]),
        "positive_semidefinite": bool(w[0] >= -tol * max(1.0, w[-1])),
        "unit_diagonal": bool(np.allclose(np.diag(K), 1.0, rtol=0, atol=tol)),
    }


def _square(K) -> np.ndarray:
    K = np.asarray(K, dtype=float)
    if K.ndim != 2 or K.shape[0] != K.shape[1] or not np.isfinite(K).all():
        raise ValueError(f"K must be a finite square matrix, got shape {K.shape}.")
    return K


def nearest_psd(K, method: str = "clip", unit_diagonal: bool = False) -> np.ndarray:
    """Repair a kernel matrix that has negative eigenvalues.

    - ``"clip"``: set negative eigenvalues to 0. This gives the closest positive
      semi-definite matrix (Frobenius norm).
    - ``"flip"``: replace them by their absolute value.
    - ``"shift"``: add the same amount to the diagonal until none is negative.

    (Hubregtsen et al., 2022, compare these for noisy quantum kernels.) The
    matrix is made symmetric first. Repair the **training** matrix: changing it
    does not change the kernel values of new points.

    Args:
        K: Square matrix.
        method: ``"clip"``, ``"flip"`` or ``"shift"``.
        unit_diagonal: Afterwards rescale so that the diagonal is 1 again (the
            result stays positive semi-definite, but is no longer the closest).

    Returns:
        ndarray: The repaired matrix.

    Raises:
        ValueError: For an unknown method, or ``unit_diagonal`` with a zero on
            the diagonal.

    Example:
        >>> nearest_psd([[1.0, 2.0], [2.0, 1.0]]).round(2).tolist()
        [[1.5, 1.5], [1.5, 1.5]]
    """
    if method not in ("clip", "flip", "shift"):
        raise ValueError(f"method must be 'clip', 'flip' or 'shift', got {method!r}.")
    K = _square(K)
    K = (K + K.T) / 2
    w, U = np.linalg.eigh(K)
    if method == "shift":
        repaired = K + max(-w[0], 0.0) * np.eye(len(K))
    else:
        w = np.clip(w, 0.0, None) if method == "clip" else np.abs(w)
        repaired = (U * w) @ U.T
        repaired = (repaired + repaired.T) / 2
    if unit_diagonal:
        d = np.sqrt(np.clip(np.diag(repaired), 0.0, None))
        if d.min() <= 0:
            raise ValueError("Cannot rescale: a diagonal entry is 0.")
        repaired = repaired / np.outer(d, d)
    return repaired


def center_gram(K, K_train=None) -> np.ndarray:
    """Centre a kernel matrix: move the mean of the training data to the origin
    of the feature space.

    Args:
        K: The training matrix, or with ``K_train`` the matrix between new points
            (rows) and the training points (columns).
        K_train: The **uncentred** training matrix, needed for new points so that
            they are moved by the same amount.

    Returns:
        ndarray: The centred matrix, as
        :class:`sklearn.preprocessing.KernelCenterer` computes it.

    Example:
        >>> K = center_gram([[2.0, 0.0], [0.0, 2.0]])
        >>> K.tolist()
        [[1.0, -1.0], [-1.0, 1.0]]
    """
    from sklearn.preprocessing import KernelCenterer

    train = _square(K if K_train is None else K_train)
    return KernelCenterer().fit(train).transform(np.asarray(K, dtype=float))


class KernelConcentrationWarning(UserWarning):
    """The kernel gives almost the same value for every pair of points."""


def kernel_concentration(K, tol: float = 0.01) -> dict:
    r"""How much do the kernel values differ between pairs of points?

    A kernel whose values are all nearly equal cannot tell points apart. Many
    quantum kernels drift there as the number of qubits or layers grows
    (*exponential concentration*, Thanasilp et al., 2024): the values then
    differ by less than the measurement noise of a real device.

    The statistics use the values **between different points** of the
    normalised matrix :math:`K_{ij}/\sqrt{K_{ii}K_{jj}}` (the matrix as it is,
    if a diagonal entry is not positive).

    Args:
        K: Training kernel matrix, at least 3 x 3.
        tol: ``concentrated`` is True if the standard deviation is below this.

    Returns:
        dict: ``mean``, ``std``, ``min``, ``max`` and ``concentrated``.

    Raises:
        ValueError: If ``K`` is not a finite square matrix of size 3 or more.

    Example:
        >>> import numpy as np
        >>> kernel_concentration(np.eye(4))["concentrated"]  # all points unalike
        True
        >>> x = np.arange(4.0)
        >>> kernel_concentration(np.exp(-((x[:, None] - x) ** 2)))["concentrated"]
        False
    """
    K = _square(K)
    if len(K) < 3:
        raise ValueError("K must be at least 3 x 3.")
    diagonal = np.diag(K)
    if diagonal.min() > 0:
        K = K / np.sqrt(np.outer(diagonal, diagonal))
    values = K[~np.eye(len(K), dtype=bool)]
    std = float(values.std())
    return {
        "mean": float(values.mean()),
        "std": std,
        "min": float(values.min()),
        "max": float(values.max()),
        "concentrated": std < tol,
    }


def _warn_if_concentrated(K) -> None:
    """Warn about a useless training matrix; used by the kernel models."""
    K = np.asarray(K)
    if len(K) < 3 or not np.isfinite(K).all():
        return
    if kernel_concentration(K)["concentrated"]:
        warnings.warn(
            "The kernel values are almost equal for all pairs of points, so the "
            "model can learn little. Tune the data scale or gamma, or use a "
            "simpler kernel (see qcml.kernels.kernel_concentration).",
            KernelConcentrationWarning,
            stacklevel=3,
        )


def _probabilities(K) -> np.ndarray:
    K = np.asarray(K, dtype=float)
    if K.ndim != 2 or not np.isfinite(K).all():
        raise ValueError(f"K must be a finite matrix, got shape {K.shape}.")
    if K.min() < -1e-8 or K.max() > 1 + 1e-8:
        raise ValueError(
            "K must hold probabilities (values in [0, 1]), as a fidelity kernel does."
        )
    return np.clip(K, 0.0, 1.0)


def sample_kernel(K, shots: int, seed: int = 0, symmetric=None) -> np.ndarray:
    r"""What a **fidelity** kernel looks like when estimated with ``shots`` runs.

    A quantum computer cannot read a kernel value. It runs the overlap circuit
    ``shots`` times and counts how often all qubits give 0, so the estimate is
    :math:`\mathrm{Binomial}(\text{shots}, K_{ij}) / \text{shots}`. The result
    may have negative eigenvalues; see :func:`nearest_psd`.

    This does not apply to the projected kernel or to kernels that are not
    probabilities.

    Args:
        K: Exact kernel matrix with values in ``[0, 1]``.
        shots: Number of circuit runs per entry.
        seed: Seed of the random counts.
        symmetric: Treat ``K`` as a training matrix: estimate each pair once, so
            the result is symmetric. ``None``: True if ``K`` is symmetric.

    Returns:
        ndarray: The estimated matrix.

    Raises:
        ValueError: If ``shots`` is below 1 or ``K`` is not probabilities.

    Example:
        >>> K = sample_kernel([[1.0, 0.5], [0.5, 1.0]], shots=1000)
        >>> bool(K[0, 0] == 1 and K[0, 1] == K[1, 0] and abs(K[0, 1] - 0.5) < 0.1)
        True
    """
    K = _probabilities(K)
    if int(shots) != shots or shots < 1:
        raise ValueError(f"shots must be a positive integer, got {shots!r}.")
    if symmetric is None:
        symmetric = K.shape[0] == K.shape[1] and np.allclose(K, K.T, atol=1e-8)
    estimate = np.random.default_rng(seed).binomial(int(shots), K) / shots
    if symmetric:
        estimate = np.triu(estimate) + np.triu(estimate, 1).T
    return estimate


def depolarize_kernel(K, noise: float, n_qubits: int) -> np.ndarray:
    r"""A **fidelity** kernel under global depolarising noise.

    The simplest model of a noisy quantum computer: with probability ``noise``
    the state is replaced by a completely random one, so

    .. math:: K' = (1 - \lambda) K + \lambda / 2^n .

    Every value moves towards :math:`1/2^n`, including the diagonal
    (Hubregtsen et al., 2022). For noise on each gate use
    :func:`~qcml.kernels.custom.noisy_fidelity_kernel`.

    Args:
        K: Exact kernel matrix with values in ``[0, 1]``.
        noise: :math:`\lambda`, between 0 and 1.
        n_qubits: Number of qubits of the circuit.

    Returns:
        ndarray: The noisy matrix.

    Raises:
        ValueError: If an argument is out of range.

    Example:
        >>> depolarize_kernel([[1.0, 0.0]], noise=0.2, n_qubits=1).tolist()
        [[0.9, 0.1]]
    """
    K = _probabilities(K)
    if not 0 <= noise <= 1:
        raise ValueError(f"noise must be between 0 and 1, got {noise!r}.")
    if n_qubits < 1:
        raise ValueError("n_qubits must be at least 1.")
    return (1 - noise) * K + noise / 2**n_qubits


# --------------------------------------------------------------------------- #
# Classical shadows
# --------------------------------------------------------------------------- #

# Snapshot codes 0..5: basis (X, Y, Z) times 2 plus the outcome bit.
# tr(sigma sigma') with sigma = 3|s><s| - 1: 5 for equal states, -4 for the two
# opposite states of one basis, 1/2 for states of different bases.
_SHADOW_TRACES = np.full((6, 6), 0.5)
for _basis in range(3):
    _SHADOW_TRACES[2 * _basis : 2 * _basis + 2, 2 * _basis : 2 * _basis + 2] = [
        [5.0, -4.0],
        [-4.0, 5.0],
    ]
# rotations that turn a measurement of X, Y or Z into a computational one
_BASIS_CHANGES = np.array(
    [
        np.array([[1, 1], [1, -1]]) / np.sqrt(2),
        np.array([[1, -1j], [1, 1j]]) / np.sqrt(2),
        np.eye(2),
    ]
)


def classical_shadows(states, shots: int, seed=0) -> np.ndarray:
    """Simulate random Pauli measurements of quantum states (Huang et al., 2020).

    For every shot each qubit is measured in a random basis (X, Y or Z). The
    record of bases and results is a *classical shadow*: a small description of
    the state from which many of its properties can be estimated.

    Args:
        states: State vectors, shape ``(n_states, 2**n_qubits)``, qubit 0 the
            most significant bit.
        shots: Number of measurements of each state.
        seed: Seed, or a list with one seed per state.

    Returns:
        ndarray: Integers of shape ``(n_states, shots, n_qubits)``. The value is
        ``2 * basis + result`` with basis 0, 1, 2 for X, Y, Z and result 0 for
        the eigenvalue +1, 1 for -1. These are also the states
        ``|+>, |->, |i>, |-i>, |0>, |1>`` the qubit is left in. Measurements
        from a real device in this form work with :func:`shadow_gram`.

    Raises:
        ValueError: If the states are not normalised vectors of length ``2**n``.
    """
    states = np.atleast_2d(np.asarray(states, dtype=complex))
    n_qubits = states.shape[1].bit_length() - 1
    if states.shape[1] != 2**n_qubits or n_qubits < 1:
        raise ValueError("Each state needs length 2**n_qubits.")
    if not np.allclose(np.linalg.norm(states, axis=1), 1.0, atol=1e-6):
        raise ValueError("The states must have norm 1.")
    if int(shots) != shots or shots < 1:
        raise ValueError(f"shots must be a positive integer, got {shots!r}.")
    shots = int(shots)
    seeds = seed if isinstance(seed, list) else [(seed, i) for i in range(len(states))]
    if len(seeds) != len(states):
        raise ValueError("Pass one seed per state.")
    out = np.empty((len(states), shots, n_qubits), dtype=np.int8)
    index = np.arange(2**n_qubits)
    for row, (state, one_seed) in enumerate(zip(states, seeds, strict=True)):
        rng = np.random.default_rng(one_seed)
        bases = rng.integers(3, size=(shots, n_qubits))
        psi = np.broadcast_to(state, (shots, len(state)))
        for q in range(n_qubits):
            gates = _BASIS_CHANGES[bases[:, q]]
            psi = np.einsum("tab,tibj->tiaj", gates, psi.reshape(shots, 2**q, 2, -1))
            psi = psi.reshape(shots, -1)
        cumulative = np.cumsum(np.abs(psi) ** 2, axis=1)
        draw = rng.random(shots) * cumulative[:, -1]
        outcome = (cumulative <= draw[:, None]).sum(axis=1)
        bits = (index[outcome, None] >> np.arange(n_qubits - 1, -1, -1)) & 1
        out[row] = 2 * bases + bits
    return out


def _shadow_encodings(S):
    """Two matrices whose products give the summed traces of shot pairs.

    ``left1[t] @ right2[u]`` is ``sum_i tr(sigma_i^(t) sigma_i^(u))``; a matrix
    product is much faster than looking up every pair of snapshots.
    """
    one_hot = np.eye(6, dtype=np.float32)[S]  # (shots, n_qubits, 6)
    right = one_hot @ _SHADOW_TRACES.astype(np.float32)
    return one_hot.reshape(len(S), -1), right.reshape(len(S), -1)


def _shadow_log(first, second, n_qubits, gamma, tau, skip_diagonal=False) -> float:
    """``log k`` of two encoded shadows."""
    traces = (first[0] @ second[1].T).astype(float) / n_qubits
    values = np.exp(gamma * traces)
    if skip_diagonal:
        t = len(values)
        return tau * (values.sum() - np.trace(values)) / (t * (t - 1))
    return tau * values.mean()


def shadow_gram(
    shadows1,
    shadows2,
    gamma: float = 1.0,
    tau: float = 1.0,
    exclude_self_pairs: bool = False,
) -> np.ndarray:
    r"""The shadow kernel between measured quantum states (Huang et al., 2022).

    With :math:`\sigma^{(t)}_i = 3|s^{(t)}_i\rangle\langle s^{(t)}_i| - I`, the
    state left by shot ``t`` on qubit ``i``, and ``T`` shots,

    .. math::
        k(S, \tilde S) = \exp\Big(\frac{\tau}{T^2}\sum_{t,t'=1}^{T}
        \exp\Big(\frac{\gamma}{n}\sum_{i=1}^{n}
        \mathrm{tr}\big(\sigma^{(t)}_i \tilde\sigma^{(t')}_i\big)\Big)\Big),

    then normalised to :math:`k(S,S) = 1` (Eq. D17). It compares all reduced
    states and their powers at once, and its cost grows only linearly with the
    number of qubits.

    Args:
        shadows1: ``(n1, shots, n_qubits)`` from :func:`classical_shadows` or
            from a device.
        shadows2: ``(n2, shots, n_qubits)``.
        gamma: Weight of the number of qubits compared together.
        tau: Weight of higher powers.
        exclude_self_pairs: For a state compared with itself, leave out the
            pairs ``t = t'`` (Eq. D16), as in the paper's experiments. They can
            dominate when there are few shots. The result is then no longer
            exactly a kernel: values can exceed 1.

    Returns:
        ndarray: Shape ``(n1, n2)``.

    Raises:
        ValueError: For mismatched shapes or codes outside 0..5.

    Example:
        >>> import numpy as np
        >>> zero, one = [1.0, 0.0], [0.0, 1.0]
        >>> S = classical_shadows(np.array([zero, one]), shots=200)
        >>> K = shadow_gram(S, S)
        >>> bool(np.isclose(K[0, 0], 1) and K[0, 1] < 0.8)
        True
    """
    S1, S2 = np.asarray(shadows1), np.asarray(shadows2)
    if S1.ndim != 3 or S2.ndim != 3 or S1.shape[1:] != S2.shape[1:]:
        raise ValueError("Both need shape (n_states, shots, n_qubits), same shots.")
    for S in (S1, S2):
        if not np.issubdtype(S.dtype, np.integer) or S.min() < 0 or S.max() > 5:
            raise ValueError("Snapshots are integers from 0 to 5.")
    if exclude_self_pairs and S1.shape[1] < 2:
        raise ValueError("exclude_self_pairs needs at least 2 shots.")

    n = S1.shape[2]
    E1 = [_shadow_encodings(s) for s in S1]
    E2 = [_shadow_encodings(s) for s in S2]

    def norms(E):
        return np.array(
            [_shadow_log(e, e, n, gamma, tau, exclude_self_pairs) for e in E]
        )

    n1, n2 = norms(E1), norms(E2)
    symmetric = S1.shape == S2.shape and np.array_equal(S1, S2)
    K = np.empty((len(S1), len(S2)))
    for i, a in enumerate(S1):
        for j, b in enumerate(S2):
            if symmetric and j < i:
                K[i, j] = K[j, i]
                continue
            same = exclude_self_pairs and np.array_equal(a, b)
            value = n1[i] if same else _shadow_log(E1[i], E2[j], n, gamma, tau)
            K[i, j] = np.exp(value - (n1[i] + n2[j]) / 2)
    return K
