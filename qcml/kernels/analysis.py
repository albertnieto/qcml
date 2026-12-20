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

import numpy as np

__all__ = [
    "normalize_trace",
    "kernel_target_alignment",
    "model_complexity",
    "geometric_difference",
    "effective_dimension",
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
