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

r"""Datasets from quantum computing papers, simulated on an ordinary computer.

Each was proposed to study when a quantum model can do better than a classical
one. Read the notes of each function: "designed for quantum" does not mean that
a classical model always fails at the sizes that can be simulated.

- :func:`generate_adhoc`: Havlíček et al. (2019), labels from a quantum circuit.
- :func:`generate_discrete_log`: Liu, Arunachalam and Temme (2021), hard for
  classical learners when the prime is very large.
- :func:`engineered_labels` and :func:`generate_engineered`: Huang et al.
  (2021), labels chosen to separate two given kernels as much as possible.
- :func:`generate_ising_phases`: tell two phases of a spin chain apart.

arXiv versions of the works named above: arXiv:2105.03406v2.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.utils import check_random_state

__all__ = [
    "generate_adhoc",
    "generate_discrete_log",
    "discrete_log_kernel",
    "engineered_labels",
    "generate_engineered",
    "generate_ising_phases",
    "generate_labeling_cosets",
]

from qcml._validation import check_generator, tries

_MAX_QUBITS = 10


# --------------------------------------------------------------------------- #
# Havlíček et al.: "ad hoc" data
# --------------------------------------------------------------------------- #


def _z_values(n_qubits: int) -> np.ndarray:
    """``Z`` eigenvalues of each basis state, qubit 0 the most significant."""
    index = np.arange(2**n_qubits)
    bits = (index[:, None] >> np.arange(n_qubits - 1, -1, -1)) & 1
    return 1 - 2 * bits


def _havlicek_states(X: np.ndarray) -> np.ndarray:
    """``U(x) H U(x) H |0>`` for each row, ``U(x)`` as in Havlíček Eq. 26."""
    n_qubits = X.shape[1]
    z = _z_values(n_qubits)
    hadamard = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
    H = hadamard
    for _ in range(n_qubits - 1):
        H = np.kron(H, hadamard)
    phase = X @ z.T
    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            pair = (np.pi - X[:, i]) * (np.pi - X[:, j])
            phase += np.outer(pair, z[:, i] * z[:, j])
    U = np.exp(1j * phase)
    state = U * H[0]  # first layer: H|0> is uniform
    return U * (state @ H)


def _haar_unitary(dim: int, rng) -> np.ndarray:
    """A uniformly random unitary (QR with the phases of R removed)."""
    Z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    Q, R = np.linalg.qr(Z)
    return Q * (np.diagonal(R) / np.abs(np.diagonal(R)))


@check_generator
def generate_adhoc(n_samples, n_features=2, gap=0.3, random_state=None, unitary=None):
    r"""The "ad hoc" data of Havlíček et al. (2019).

    A point ``x`` in ``(0, 2π]^n`` is encoded into ``n`` qubits with the paper's
    feature map, :math:`|\Phi(x)\rangle = U_{\Phi(x)} H^{\otimes n}
    U_{\Phi(x)} H^{\otimes n}|0\rangle`, the same map as
    ``iqp_embedding_kernel(repeats=2, feature_map="havlicek")``. A random
    unitary ``V`` and the parity :math:`f = Z_1 \cdots Z_n` give

    .. math::
        m(x) = \langle\Phi(x)| V^\dagger f V |\Phi(x)\rangle ,

    and the label is ``1`` if ``m(x) >= gap``, ``-1`` if ``m(x) <= -gap``. Other
    points are thrown away, and both classes get half of the samples. The paper
    uses two features and ``gap=0.3``.

    A new seed draws a new ``V``, so it is a new problem. The data is separable
    by the quantum feature map by construction.

    Args:
        n_samples (int): Number of samples.
        n_features (int): Features, one qubit each (at most 10).
        gap (float): Smallest ``|m(x)|`` kept, between 0 and 1.
        random_state (int, RandomState or None): Seed.
        unitary (array or None): ``V``, shape ``(2^n, 2^n)``. ``None``: random.

    Returns:
        tuple[ndarray, ndarray]: ``X`` and ``y`` in ``{-1, 1}``.

    Raises:
        ValueError: For a bad ``n_features`` or ``gap``, or when almost no point
            passes the gap (large gaps with many qubits).

    Example:
        >>> X, y = generate_adhoc(10, random_state=0)
        >>> X.shape, int(y.sum())
        ((10, 2), 0)
    """
    if not 1 <= n_features <= _MAX_QUBITS:
        raise ValueError(f"n_features must be between 1 and {_MAX_QUBITS}.")
    if not 0 <= gap < 1:
        raise ValueError(f"gap must be in [0, 1), got {gap}.")
    rng = check_random_state(random_state)
    V = _haar_unitary(2**n_features, rng) if unitary is None else np.asarray(unitary)
    parity = np.prod(_z_values(n_features), axis=1)
    wanted = {-1: n_samples // 2, 1: n_samples - n_samples // 2}
    points: dict[int, list] = {-1: [], 1: []}
    for _ in range(200):
        if all(len(points[label]) >= wanted[label] for label in wanted):
            break
        X = rng.uniform(0, 2 * np.pi, size=(max(4 * n_samples, 100), n_features))
        amplitudes = _havlicek_states(X) @ V.T
        m = (np.abs(amplitudes) ** 2) @ parity
        for label in wanted:
            points[label].extend(X[(label * m >= gap) & (label * m > 0)])
    else:
        raise ValueError(f"Too few points pass gap={gap}; use a smaller gap.")
    X = np.array(points[-1][: wanted[-1]] + points[1][: wanted[1]])
    y = np.array([-1] * wanted[-1] + [1] * wanted[1])
    order = rng.permutation(n_samples)
    return X[order], y[order]


# --------------------------------------------------------------------------- #
# Liu et al.: discrete logarithm
# --------------------------------------------------------------------------- #


def _check_group(p: int, generator: int) -> None:
    """``p`` must be prime and ``generator`` must produce all of ``1..p-1``."""
    if p < 3 or any(p % d == 0 for d in range(2, int(p**0.5) + 1)):
        raise ValueError(f"p must be an odd prime, got {p}.")
    order, factors, d = p - 1, set(), 2
    while d * d <= order:
        while order % d == 0:
            factors.add(d)
            order //= d
        d += 1
    if order > 1:
        factors.add(order)
    if any(pow(generator, (p - 1) // q, p) == 1 for q in factors):
        raise ValueError(f"{generator} is not a generator for p={p}.")


def _to_bits(values: np.ndarray, width: int) -> np.ndarray:
    return (values[:, None] >> np.arange(width - 1, -1, -1)) & 1


@check_generator
def generate_discrete_log(n_samples, p=8191, generator=17, s=None, random_state=None):
    r"""The discrete logarithm data of Liu, Arunachalam and Temme (2021).

    A point is a number ``x`` in ``1, ..., p-1``, given as its bits. Its label is
    ``1`` if :math:`\log_g x` (the power ``e`` with :math:`g^e = x \bmod p`) lies
    in the half circle ``s, ..., s + (p-3)/2`` (counted modulo ``p-1``), else
    ``-1``. To someone who cannot compute the logarithm the labels look random;
    with the logarithm the problem is trivial, and a quantum computer can
    compute it quickly (Shor's algorithm).

    Points are made without computing any logarithm: draw ``e``, return
    ``g^e mod p``.

    The classical hardness is a statement about **huge** ``p``. For a small
    ``p`` a classical computer can tabulate all logarithms, and a model that has
    seen most numbers can remember their labels.

    Args:
        n_samples (int): Number of samples.
        p (int): An odd prime.
        generator (int): A generator of the multiplication modulo ``p``.
        s (int or None): Start of the positive half. ``None``: random.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(n_samples, bits of p)`` with
        values ``0, 1`` (most significant first), and ``y`` in ``{-1, 1}``.

    Raises:
        ValueError: If ``p`` is not an odd prime or ``generator`` is not a
            generator.
    """
    _check_group(p, generator)
    rng = check_random_state(random_state)
    s = rng.randint(p - 1) if s is None else s
    exponents = rng.randint(p - 1, size=n_samples)
    x = np.array([pow(generator, int(e), p) for e in exponents])
    y = np.where((exponents - s) % (p - 1) <= (p - 3) // 2, 1, -1)
    return _to_bits(x, p.bit_length()), y


def discrete_log_kernel(X1, X2, p=8191, generator=17, k=None):
    r"""The quantum kernel of Liu et al. for :func:`generate_discrete_log`.

    The feature state of ``x`` is the equal superposition of
    ``x, x g, ..., x g^(2^k - 1)``. In logarithms these are intervals, so

    .. math::
        K(x, x') = \Big(\frac{\#\text{common elements}}{2^k}\Big)^2 .

    This **simulates** the quantum kernel by tabulating all logarithms
    classically, which is only possible for small ``p``. It shows how much the
    right feature map helps; it is not evidence of a speed-up.

    Args:
        X1: Bits from :func:`generate_discrete_log`, shape ``(n1, bits)``.
        X2: Shape ``(n2, bits)``.
        p (int): The prime used for the data (at most about ten million).
        generator (int): The generator used for the data.
        k (int or None): Interval length is ``2^k``. ``None``: ``bits - 3``, the
            choice in the paper's proof.

    Returns:
        ndarray: Gram matrix of shape ``(n1, n2)``.

    Raises:
        ValueError: For a ``p`` that is too large, or ``k`` out of range.

    Example:
        >>> X, y = generate_discrete_log(4, p=31, generator=3, random_state=0)
        >>> discrete_log_kernel(X, X, p=31, generator=3).diagonal().tolist()
        [1.0, 1.0, 1.0, 1.0]
    """
    _check_group(p, generator)
    if p > 10_000_019:
        raise ValueError("p is too large to tabulate the logarithms.")
    width = p.bit_length()
    k = max(width - 3, 0) if k is None else k
    if not k >= 0 or 2**k > p - 1:
        raise ValueError(f"2^k must be at most p - 1, got k={k}.")
    log = np.zeros(p, dtype=np.int64)
    value = 1
    for e in range(p - 1):
        log[value] = e
        value = value * generator % p
    weights = 1 << np.arange(width - 1, -1, -1)
    a = log[np.asarray(X1, dtype=np.int64) @ weights]
    b = log[np.asarray(X2, dtype=np.int64) @ weights]
    length, period = 2**k, p - 1
    ahead = (b[None, :] - a[:, None]) % period  # how far interval b starts after a
    common = np.maximum(length - ahead, 0) + np.maximum(length - (period - ahead), 0)
    return (common / length) ** 2


# --------------------------------------------------------------------------- #
# Huang et al.: engineered labels
# --------------------------------------------------------------------------- #


def engineered_labels(K_classical, K_quantum, regularization=0.01):
    r"""Labels that a quantum kernel finds easy and a classical kernel hard.

    Huang et al. (2021), Appendix G: take the eigenvector ``v`` of the largest
    eigenvalue of

    .. math::
        \sqrt{K_Q}\sqrt{K_C}\,(K_C + \lambda I)^{-2}\sqrt{K_C}\sqrt{K_Q}

    and set ``t = sqrt(K_Q) v``; the label is ``1`` where ``t`` is above its
    median, else ``-1``. The eigenvalue is ``g²``, the squared
    :func:`~qcml.kernels.analysis.geometric_difference`. Both kernels are first
    scaled to ``trace = N``.

    Several classical kernels can be given; the one with the smallest ``g`` (the
    best classical competitor) is used, as in the paper.

    Args:
        K_classical: A Gram matrix, or a list of them, shape ``(N, N)``.
        K_quantum: Gram matrix of the quantum kernel on the same points.
        regularization (float): ``λ >= 0``.

    Returns:
        tuple[ndarray, dict]: Labels of shape ``(N,)``, and a dict with ``g``,
        ``kernel`` (index of the classical kernel used) and ``targets`` (``t``,
        before the median split).

    Raises:
        ValueError: If a matrix is not a valid Gram matrix, or is singular with
            ``regularization=0``.
    """
    from qcml.kernels.analysis import geometric_difference, normalize_trace

    classical = K_classical if isinstance(K_classical, (list, tuple)) else [K_classical]
    g_values = [
        geometric_difference(K, K_quantum, regularization=regularization)
        for K in classical
    ]
    best = int(np.argmin(g_values))
    K_C = normalize_trace(classical[best])
    w_q, U_q = np.linalg.eigh(normalize_trace(K_quantum))
    root_q = (U_q * np.sqrt(np.clip(w_q, 0, None))) @ U_q.T
    w_c, U_c = np.linalg.eigh(K_C)
    w_c = np.clip(w_c, 0, None)
    inner = (U_c * (w_c / (w_c + regularization) ** 2)) @ U_c.T
    middle = root_q @ inner @ root_q
    v = np.linalg.eigh((middle + middle.T) / 2)[1][:, -1]
    v *= np.sign(v[np.argmax(np.abs(v))])  # the sign of an eigenvector is arbitrary
    targets = root_q @ v
    y = np.where(targets > np.median(targets), 1, -1)
    return y, {"g": g_values[best], "kernel": best, "targets": targets}


@check_generator
def generate_engineered(
    n_samples,
    n_features=4,
    quantum_kernel=None,
    classical_gammas: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
    regularization=0.01,
    label_noise=0.0,
    random_state=None,
):
    """Uniform points labelled with :func:`engineered_labels`.

    The default quantum kernel is the projected quantum kernel
    (:func:`~qcml.kernels.quantum_kernels.projected_quantum_kernel`; needs JAX
    and PennyLane). The classical competitors are the linear kernel and Gaussian
    kernels with ``gamma = c / (n_features * variance)`` for each ``c`` in
    ``classical_gammas``, as in the paper.

    The labels depend on **all** points together, so make the whole data set at
    once and split it afterwards (the benchmark does this). The gap it shows is
    only against these classical kernels: another model may do well.

    Args:
        n_samples (int): Number of samples.
        n_features (int): Dimension of the points, uniform in ``[-1, 1]``.
        quantum_kernel (callable or None): ``quantum_kernel(X1, X2)`` returns the
            Gram matrix.
        classical_gammas: Scale factors of the Gaussian kernels.
        regularization (float): ``λ`` of :func:`engineered_labels`.
        label_noise (float): Share of labels replaced by a random one (the paper
            uses 0.1).
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` and ``y`` in ``{-1, 1}``.
    """
    rng = check_random_state(random_state)
    X = rng.uniform(-1, 1, size=(n_samples, n_features))
    if quantum_kernel is None:
        from qcml.kernels.quantum_kernels import projected_quantum_kernel

        quantum_kernel = projected_quantum_kernel.gram_matrix
    squared = ((X[:, None] - X[None]) ** 2).sum(-1)
    scale = n_features * X.var()
    classical = [X @ X.T] + [np.exp(-c / scale * squared) for c in classical_gammas]
    K_quantum = np.asarray(quantum_kernel(X, X), dtype=float)
    y, _ = engineered_labels(classical, K_quantum, regularization)
    noisy = rng.rand(n_samples) < label_noise
    y[noisy] = rng.choice([-1, 1], size=int(noisy.sum()))
    return X, y


# --------------------------------------------------------------------------- #
# Phases of a spin chain
# --------------------------------------------------------------------------- #


@check_generator
def generate_ising_phases(
    n_samples, n_spins=6, disorder=0.3, margin=0.2, random_state=None
):
    r"""Which phase is a chain of quantum spins in?

    The transverse-field Ising model on a ring,

    .. math::
        H = -\sum_i J_i Z_i Z_{i+1} - \sum_i h_i X_i ,

    with random couplings ``J_i`` and fields ``h_i``. For a long chain there is
    an exact rule (Pfeuty, 1979): the spins line up (ordered) when the product
    of the ``J_i`` is larger than that of the ``h_i``. The label is ``-1`` for
    ordered and ``1`` for disordered:

    .. math::
        \delta = \frac1n \sum_i (\ln h_i - \ln J_i), \qquad y = \mathrm{sign}\,\delta .

    The features are **measurements of the ground state**, not the couplings:
    ``<X_i>`` for each spin, then ``<Z_i Z_{i+1}>`` for each neighbouring pair.
    The ground state is computed exactly, so this is data a quantum experiment
    would give, and simulating it is no quantum advantage. A short chain changes
    phase gradually; ``margin`` removes the unclear points near the boundary.

    Args:
        n_samples (int): Number of samples.
        n_spins (int): Spins in the ring, 3 to 10.
        disorder (float): Spread of ``ln J_i`` and ``ln h_i``.
        margin (float): Smallest ``|δ|``.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(n_samples, 2 * n_spins)`` and
        ``y`` in ``{-1, 1}``.

    Raises:
        ValueError: If ``n_spins`` is out of range.

    Example:
        >>> X, y = generate_ising_phases(4, n_spins=4, random_state=0)
        >>> X.shape
        (4, 8)
    """
    if not 3 <= n_spins <= _MAX_QUBITS:
        raise ValueError(f"n_spins must be between 3 and {_MAX_QUBITS}.")
    rng = check_random_state(random_state)
    z = _z_values(n_spins)
    zz = z * np.roll(z, -1, axis=1)  # Z_i Z_{i+1} of each basis state
    index = np.arange(2**n_spins)
    flipped = [index ^ (1 << (n_spins - 1 - i)) for i in range(n_spins)]  # X_i
    X = np.empty((n_samples, 2 * n_spins))
    y = np.empty(n_samples, dtype=int)
    for k in range(n_samples):
        for _ in tries("choose a smaller margin or a larger disorder"):
            log_J = disorder * rng.normal(size=n_spins)
            log_h = disorder * rng.normal(size=n_spins) + rng.uniform(-1.5, 1.5)
            delta = float(np.mean(log_h - log_J))
            if abs(delta) > margin:
                break
        H = np.diag(-(zz @ np.exp(log_J)))
        for i, h in enumerate(np.exp(log_h)):
            H[index, flipped[i]] -= h
        ground = np.linalg.eigh(H)[1][:, 0]
        x_mean = [ground @ ground[flipped[i]] for i in range(n_spins)]
        X[k] = np.concatenate([x_mean, (ground**2) @ zz])
        y[k] = 1 if delta > 0 else -1
    return X, y


_PAULIS = (
    np.eye(2),
    np.array([[0, 1], [1, 0]]),
    np.array([[0, -1j], [1j, 0]]),
    np.diag([1, -1]),
)


@check_generator
def generate_entanglement(n_samples, random_state=None):
    r"""Is a state of two qubits entangled?

    Each sample is a random mixed state :math:`\rho` of two qubits, and the
    label is ``1`` if it is entangled and ``-1`` if not. For two qubits there is
    an exact test (Peres, 1996; Horodecki et al., 1996): the state is entangled
    exactly when transposing one qubit gives a negative eigenvalue. The features
    are the 15 expectation values :math:`\mathrm{tr}(\rho\, P_a \otimes P_b)`,
    all Pauli pairs but ``II``, which determine the state. Half of the samples
    are of each class.

    Args:
        n_samples (int): Number of samples.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(n_samples, 15)`` and ``y`` in
        ``{-1, 1}``.

    Example:
        >>> X, y = generate_entanglement(6, random_state=0)
        >>> X.shape, int(y.sum())
        ((6, 15), 0)
    """
    rng = check_random_state(random_state)
    words = [np.kron(a, b) for a in _PAULIS for b in _PAULIS][1:]
    wanted = {1: (n_samples + 1) // 2, -1: n_samples // 2}
    found: dict[int, list] = {1: [], -1: []}
    while any(len(found[c]) < wanted[c] for c in wanted):
        rank = rng.randint(1, 5)
        g = rng.normal(size=(4, rank)) + 1j * rng.normal(size=(4, rank))
        rho = g @ g.conj().T
        weight = rng.uniform(0.3, 1.0)  # some noise, so both classes are common
        rho = weight * rho / np.trace(rho).real + (1 - weight) * np.eye(4) / 4
        swapped = rho.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
        smallest = np.linalg.eigvalsh(swapped)[0]
        label = 1 if smallest < -1e-9 else -1
        if len(found[label]) < wanted[label]:
            found[label].append([np.trace(rho @ w).real for w in words])
    X = np.array(found[1] + found[-1])
    y = np.array([1] * len(found[1]) + [-1] * len(found[-1]))
    order = rng.permutation(n_samples)
    return X[order], y[order]


@check_generator
def generate_ising_energy(n_samples, n_spins=6, random_state=None):
    r"""The ground state energy of a spin chain (a regression task).

    The transverse-field Ising model on a ring with a different field on each
    spin,

    .. math::
        H = -\sum_i Z_i Z_{i+1} - \sum_i h_i X_i ,

    with :math:`h_i` uniform in ``[0, 2]``. The features are the fields, the
    target is the lowest energy of :math:`H` divided by the number of spins,
    computed exactly.

    Args:
        n_samples (int): Number of samples.
        n_spins (int): Spins in the ring, 3 to 10.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(n_samples, n_spins)`` and ``y``.

    Raises:
        ValueError: If ``n_spins`` is out of range.

    Example:
        >>> X, y = generate_ising_energy(3, n_spins=4, random_state=0)
        >>> X.shape, bool((y < -1).all())
        ((3, 4), True)
    """
    if not 3 <= n_spins <= _MAX_QUBITS:
        raise ValueError(f"n_spins must be between 3 and {_MAX_QUBITS}.")
    rng = check_random_state(random_state)
    z = _z_values(n_spins)
    bonds = -(z * np.roll(z, -1, axis=1)).sum(axis=1)
    index = np.arange(2**n_spins)
    X = rng.uniform(0, 2, (n_samples, n_spins))
    y = np.empty(n_samples)
    for k, fields in enumerate(X):
        H = np.diag(bonds.astype(float))
        for i, h in enumerate(fields):
            H[index, index ^ (1 << (n_spins - 1 - i))] -= h
        y[k] = np.linalg.eigvalsh(H)[0] / n_spins
    return X, y


@check_generator
def generate_labeling_cosets(
    n_samples, n_features=4, noise=0.1, edges=None, random_state=None
):
    r"""Glick et al.'s "labeling cosets with error" problem.

    A data point is a rotation of every qubit, written as two angles per qubit
    (:math:`R_X(x_{2q}) R_Z(x_{2q+1})`). Two random rotations ``c+`` and ``c-``
    are drawn. A sample of class ±1 is ``c±`` followed by a random element of the
    **graph-stabiliser group** (products of :math:`X_q \prod_{k \sim q} Z_k`),
    plus a little Gaussian noise on the angles. Those elements do not change the
    graph state, so :func:`~qcml.kernels.quantum_kernels.covariant_kernel` sees
    all points of a class as (almost) one, while the raw angles look scattered.

    Args:
        n_samples (int): Number of samples.
        n_features (int): Twice the number of qubits.
        noise (float): Standard deviation of the noise on each angle (the paper
            uses a variance of 0.01, i.e. 0.1).
        edges: Edges of the graph. Default: a chain, as in ``covariant_kernel``.
        random_state: Seed or ``RandomState``.

    Returns:
        ``(X, y)`` with labels -1 and 1.

    Raises:
        ValueError: If ``n_features`` is odd.

    Reference:
        arXiv:2105.03406, Appendix C.
    """
    if n_features < 2 or n_features % 2:
        raise ValueError("n_features must be even: two angles per qubit.")
    rng = check_random_state(random_state)
    n_qubits = n_features // 2
    if edges is None:
        edges = [(q, q + 1) for q in range(n_qubits - 1)]
    adjacency = np.zeros((n_qubits, n_qubits), dtype=int)
    for a, b in edges:
        adjacency[a, b] = adjacency[b, a] = 1
    representatives = rng.uniform(-np.pi / 2, np.pi / 2, size=(2, n_features))
    y = rng.permutation(np.arange(n_samples) % 2)
    X = representatives[y]
    # a random product of generators: X on qubit q, Z on its neighbours
    x_part = rng.randint(2, size=(n_samples, n_qubits))
    z_part = (x_part @ adjacency) % 2
    # RX(a) RZ(b) X^x Z^z = RX(a + pi x) RZ((-1)^x b + pi z), up to a phase
    X[:, 0::2] += np.pi * x_part
    X[:, 1::2] = X[:, 1::2] * (1 - 2 * x_part) + np.pi * z_part
    X += noise * rng.normal(size=X.shape)
    return X, 2 * y - 1
