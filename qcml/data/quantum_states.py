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


"""More datasets from quantum papers: phases of matter, entanglement, graphs.

Each generator follows the paper named in its docstring and says where it
differs. Everything is computed exactly on an ordinary computer, so none of these
shows a quantum advantage by itself.

arXiv versions of the works named above: arXiv:1810.03787v2, 2106.12627v4, 2109.03400v2,
2207.05865v2 and 2210.09974v3.
"""

import numbers
from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from sklearn.utils import check_random_state

from qcml._validation import check_generator, tries
from qcml.data.quantum import _MAX_QUBITS, _z_values

__all__ = [
    "concentratable_entanglement",
    "generate_cluster_phases",
    "generate_forrelation",
    "generate_graph_connectivity",
    "generate_heisenberg_correlation",
    "generate_ntangled",
    "generate_xxz_phases",
]


def _measured(averages, shots, rng) -> np.ndarray:
    """Averages of +1/-1 measurements, each estimated from its own ``shots``."""
    averages = np.clip(averages, -1, 1)
    if shots is None:
        return averages
    if shots < 1:
        raise ValueError("shots must be at least 1")
    return 2 * rng.binomial(shots, (1 + averages) / 2) / shots - 1


def _flips(n_qubits: int) -> np.ndarray:
    """``out[q]`` lists each basis state with qubit ``q`` flipped."""
    index = np.arange(2**n_qubits)
    return np.stack([index ^ (1 << (n_qubits - 1 - q)) for q in range(n_qubits)])


def _balanced(n_samples: int, rng) -> np.ndarray:
    """Labels -1 and 1 in random order, as many of each as possible."""
    return 2 * rng.permutation(np.arange(n_samples) % 2) - 1


@check_generator
def generate_cluster_phases(
    n_samples, n_spins=8, disorder=0.3, margin=0.2, shots=None, random_state=None
):
    r"""Is a chain of spins in a hidden-order phase?

    The chain with open ends used to test the quantum convolutional network
    (Cong, Choi and Lukin, 2019), on the line :math:`h_2 = 0` where its training
    data lie:

    .. math::
        H = -\sum_{i=2}^{n-1} J_i Z_{i-1} X_i Z_{i+1} - \sum_{i=1}^{n} h_i X_i .

    With weak fields the lowest state is in a *symmetry-protected topological*
    phase: its order shows only in products over long strings of spins, not in
    single spins. With strong fields each spin just follows its field. Label
    ``1`` is the first (topological) and ``-1`` the second.

    In the paper all ``J_i = 1`` and all ``h_i = h``, with ``h`` uniform in
    ``[0, 2]`` and the change at ``h = 1``; ``disorder=0`` gives this. Then a
    sample depends on one number only, so by default this function also varies
    each ``J_i`` and ``h_i`` (**our addition**). The model splits into two
    separate Ising chains: the fields on the even spins compete with the
    couplings centred on the odd ones, and the other way round. Each has the exact
    rule of :func:`~qcml.data.generate_ising_phases`,

    .. math::
        \delta_s = \mathrm{mean}(\ln J)_{\text{other parity}}
                 - \mathrm{mean}(\ln h)_{\text{parity } s} ,

    and both must agree in sign, or the sample is drawn again. The rule is for
    long chains; ``margin`` removes unclear points.

    The features are ``<X_i>`` for each spin, then ``<Z_{i-1} X_i Z_{i+1}>`` for
    each inner spin, measured in the lowest state.

    Args:
        n_samples (int): Number of samples.
        n_spins (int): Spins in the chain, 4 to 10.
        disorder (float): Spread of ``ln J_i`` and ``ln h_i``.
        margin (float): Smallest ``|δ|`` of both chains.
        shots (int or None): Estimate each feature from this many measurements;
            ``None`` gives exact averages.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(n_samples, 2 * n_spins - 2)``
        and ``y`` in ``{-1, 1}``.

    Raises:
        ValueError: If ``n_spins`` is out of range.

    Reference:
        arXiv:1810.03787, Eq. 2 and Fig. 4.

    Example:
        >>> X, y = generate_cluster_phases(4, n_spins=6, random_state=0)
        >>> X.shape
        (4, 10)
    """
    if not 4 <= n_spins <= _MAX_QUBITS:
        raise ValueError(f"n_spins must be between 4 and {_MAX_QUBITS}.")
    rng = check_random_state(random_state)
    flips = _flips(n_spins)
    z = _z_values(n_spins)
    index = np.arange(2**n_spins)
    zz = z[:, :-2] * z[:, 2:]  # Z_{i-1} Z_{i+1} around each inner spin
    X = np.empty((n_samples, 2 * n_spins - 2))
    y = np.empty(n_samples, dtype=int)
    for k in range(n_samples):
        for _ in tries("choose a smaller margin or a larger disorder"):
            log_J = disorder * rng.normal(size=n_spins)
            log_h = disorder * rng.normal(size=n_spins)
            log_h += np.log(2 * (1 - rng.uniform()))  # h uniform in (0, 2]
            inner = np.arange(1, n_spins - 1)
            delta = [
                np.mean(log_J[inner[inner % 2 != s]]) - np.mean(log_h[s::2])
                for s in (0, 1)
            ]
            if min(delta) > margin or max(delta) < -margin:
                break
        J, h = np.exp(log_J), np.exp(log_h)
        H = np.zeros((len(index), len(index)))
        for i in range(n_spins):
            H[flips[i], index] -= h[i]
            if 0 < i < n_spins - 1:
                H[flips[i], index] -= J[i] * zz[:, i - 1]
        ground = np.linalg.eigh(H)[1][:, 0]
        moved = ground[flips]  # X_i |ground>
        single = moved @ ground
        triple = [(moved[i] * zz[:, i - 1]) @ ground for i in range(1, n_spins - 1)]
        X[k] = _measured(np.concatenate([single, triple]), shots, rng)
        y[k] = 1 if delta[0] > 0 else -1
    return X, y


def _exchange(n_spins: int, bonds):
    """For each bond: basis states with both spins flipped, and where they differ."""
    flips, z = _flips(n_spins), _z_values(n_spins)
    both = np.stack([flips[a][flips[b]] for a, b in bonds])
    zz = np.stack([z[:, a] * z[:, b] for a, b in bonds])
    return both, zz


def _heisenberg_ground_state(couplings, anisotropy, both, zz) -> np.ndarray:
    """Lowest state of ``sum_b J_b (XX + YY + anisotropy ZZ)``."""
    size = both.shape[1]
    index = np.arange(size)
    H = np.diag(anisotropy * (couplings @ zz))
    for J, other, sign in zip(couplings, both, zz, strict=True):
        H[other, index] += J * (1 - sign)  # XX + YY swaps opposite spins
    return np.linalg.eigh(H)[1][:, 0]


@check_generator
def generate_xxz_phases(
    n_samples, n_spins=8, max_ratio=3.0, margin=0.1, shots=None, random_state=None
):
    r"""Which way do the spins of a chain pair up?

    The bond-alternating XXZ chain with open ends (Huang et al., 2022):

    .. math::
        H = \sum_{i\ \mathrm{odd}} J (X_i X_{i+1} + Y_i Y_{i+1}
            + \delta Z_i Z_{i+1})
          + \sum_{i\ \mathrm{even}} J' (X_i X_{i+1} + Y_i Y_{i+1}
            + \delta Z_i Z_{i+1}) .

    If ``J`` is larger, all spins pair up with a neighbour: the trivial phase,
    label ``-1``. If ``J'`` is larger, the two spins at the ends are left without
    a partner: the *topological* phase, label ``1``. For ``0 <= delta <= 1`` the
    change is exactly at ``J' = J``, because moving a long chain by one spin
    exchanges the two. The paper also covers larger ``delta``, where a third phase
    appears whose border has no exact formula; it is left out here.

    Each sample has ``ln(J'/J)`` uniform up to ``ln(max_ratio)`` on both sides and
    ``delta`` uniform in ``[0, 1]``. The features are ``<X_i X_{i+1}>`` of every
    neighbouring pair, then ``<Z_i Z_{i+1}>``. The rule is for long chains.
    A short one changes gradually and a little later: with 8 spins, the quantity
    that tells the phases apart in the paper (Eq. D12) changes sign between
    ``J'/J = 1.25`` and ``2``. ``margin`` removes the least clear points.

    Args:
        n_samples (int): Number of samples.
        n_spins (int): Spins in the chain, even, 4 to 10.
        max_ratio (float): Largest ``J'/J`` and ``J/J'``.
        margin (float): Smallest ``|ln(J'/J)|``.
        shots (int or None): Estimate each feature from this many measurements;
            ``None`` gives exact averages.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(n_samples, 2 * (n_spins - 1))``
        and ``y`` in ``{-1, 1}``.

    Raises:
        ValueError: If ``n_spins`` is odd or out of range, or ``max_ratio`` leaves
            no room for the margin.

    Reference:
        arXiv:2106.12627, Eq. D11 and Fig. 4.

    Example:
        >>> X, y = generate_xxz_phases(4, n_spins=6, random_state=0)
        >>> X.shape
        (4, 10)
    """
    if n_spins % 2 or not 4 <= n_spins <= _MAX_QUBITS:
        raise ValueError(f"n_spins must be even, between 4 and {_MAX_QUBITS}.")
    if max_ratio <= 1 or not 0 <= margin < np.log(max_ratio):
        raise ValueError("need max_ratio > 1 and 0 <= margin < ln(max_ratio).")
    rng = check_random_state(random_state)
    both, zz = _exchange(n_spins, [(i, i + 1) for i in range(n_spins - 1)])
    X = np.empty((n_samples, 2 * (n_spins - 1)))
    y = np.where(rng.uniform(size=n_samples) < 0.5, -1, 1)
    for k in range(n_samples):
        log_ratio = y[k] * rng.uniform(margin, np.log(max_ratio))
        couplings = np.ones(n_spins - 1)
        couplings[1::2] = np.exp(log_ratio)
        ground = _heisenberg_ground_state(couplings, rng.uniform(), both, zz)
        averages = np.concatenate([ground[both] @ ground, zz @ ground**2])
        X[k] = _measured(averages, shots, rng)
    return X, y


@check_generator
def generate_heisenberg_correlation(
    n_samples, rows=2, columns=3, pair=None, shots=None, random_state=None
):
    r"""How strongly are two spins of a small magnet linked? (regression)

    Spins on a grid with a random coupling on every pair of neighbours (Huang et
    al., 2022):

    .. math::
        H = \sum_{\langle ij \rangle} J_{ij} (X_i X_j + Y_i Y_j + Z_i Z_j) ,
        \qquad J_{ij} \sim \mathrm{uniform}[0, 2] .

    The features are the couplings and the target is the correlation of one pair
    of spins in the lowest state,

    .. math::
        C_{ij} = \tfrac13 \langle X_i X_j + Y_i Y_j + Z_i Z_j \rangle .

    It is -1 for a perfect pair (a singlet) and between -1 and 1/3 in general. The
    paper uses grids of up to 45 spins and predicts every pair from measurements.

    Args:
        n_samples (int): Number of samples.
        rows (int): Rows of the grid.
        columns (int): Columns of the grid; an even number of spins up to 10.
        pair (tuple[int, int] or None): The two spins, numbered row by row.
            Default: the first two.
        shots (int or None): Estimate each of the three averages from this many
            measurements; ``None`` gives exact values.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` with one column per pair of neighbours
        (first the pairs within rows, then those within columns) and ``y``.

    Raises:
        ValueError: For an odd number of spins, too many, or a wrong pair.

    Reference:
        arXiv:2106.12627, Section V.A and Fig. 3.

    Example:
        >>> X, y = generate_heisenberg_correlation(4, random_state=0)
        >>> X.shape, bool((y < 0).all())
        ((4, 7), True)
    """
    n_spins = rows * columns
    if min(rows, columns) < 1 or n_spins % 2 or not 2 <= n_spins <= _MAX_QUBITS:
        raise ValueError(f"rows * columns must be even, between 2 and {_MAX_QUBITS}.")
    pair = (0, 1) if pair is None else pair
    if (
        np.shape(pair) != (2,)
        or not all(isinstance(q, numbers.Integral) for q in pair)
        or len(set(pair)) != 2
        or not all(0 <= q < n_spins for q in pair)
    ):
        raise ValueError(f"pair must be two different spins below {n_spins}.")
    rng = check_random_state(random_state)
    grid = np.arange(n_spins).reshape(rows, columns)
    bonds = [
        *zip(grid[:, :-1].ravel(), grid[:, 1:].ravel(), strict=True),
        *zip(grid[:-1].ravel(), grid[1:].ravel(), strict=True),
    ]
    both, zz = _exchange(n_spins, bonds)
    (pair_both,), (pair_zz,) = _exchange(n_spins, [pair])
    X = rng.uniform(0, 2, size=(n_samples, len(bonds)))
    y = np.empty(n_samples)
    for k in range(n_samples):
        ground = _heisenberg_ground_state(X[k], 1.0, both, zz)
        xx = ground[pair_both] @ ground
        yy = -(ground[pair_both] * pair_zz) @ ground
        y[k] = _measured(np.array([xx, yy, pair_zz @ ground**2]), shots, rng).mean()
    return X, y


def _is_connected(adjacency: np.ndarray) -> bool:
    reached = np.zeros(len(adjacency), dtype=bool)
    reached[0] = True
    for _ in range(len(adjacency) - 1):
        reached |= adjacency[reached].any(axis=0)
    return bool(reached.all())


@check_generator
def generate_graph_connectivity(
    n_samples, n_nodes=5, edge_probability=0.4, random_state=None
):
    r"""Is a graph in one piece?

    A graph is a set of points (nodes), some of them joined by lines (edges).
    Each possible edge is there with probability 0.4 (Schatzki et al., 2024). The
    label is ``1`` if every node can be reached from every other, else ``-1``, with
    as many of each.

    The features are the possible edges, 0 or 1, in the order ``(0, 1), (0, 2),
    ..., (1, 2), ...``. The paper gives the quantum model the *graph state*: all
    qubits in ``|+>``, then a CZ gate on every edge. An ordinary computer solves
    this task easily; it tests whether a model can use that renumbering the nodes
    changes nothing.

    Args:
        n_samples (int): Number of samples.
        n_nodes (int): Nodes of each graph, at least 3.
        edge_probability (float): Chance of each edge, between 0 and 1.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape
        ``(n_samples, n_nodes * (n_nodes - 1) / 2)`` and ``y`` in ``{-1, 1}``.

    Raises:
        ValueError: For fewer than 3 nodes, or a probability of 0 or 1.

    Reference:
        arXiv:2210.09974, "Numerical results".

    Example:
        >>> X, y = generate_graph_connectivity(4, random_state=0)
        >>> X.shape, int(y.sum())
        ((4, 10), 0)
    """
    if n_nodes < 3:
        raise ValueError("n_nodes must be at least 3.")
    if not 0 < edge_probability < 1:
        raise ValueError("edge_probability must be between 0 and 1.")
    rng = check_random_state(random_state)
    upper = np.triu_indices(n_nodes, 1)
    y = _balanced(n_samples, rng)
    X = np.empty((n_samples, len(upper[0])))
    for k in range(n_samples):
        for _ in tries("choose an edge_probability further from 0 and 1"):
            edges = rng.uniform(size=len(upper[0])) < edge_probability
            adjacency = np.zeros((n_nodes, n_nodes), dtype=bool)
            adjacency[upper] = edges
            if _is_connected(adjacency | adjacency.T) == (y[k] == 1):
                break
        X[k] = edges
    return X, y


def _forrelation(functions: np.ndarray) -> float:
    """``<0| H U_k H ... U_1 H |0>``, one row of included bits per function."""
    n = functions.shape[1]
    bits = _z_values(n) < 0
    amplitudes = np.zeros(2**n)
    amplitudes[0] = 1
    for row in [*functions, None]:
        state = amplitudes.reshape((2,) * n)
        for q in range(n):
            zero, one = np.moveaxis(state, q, 0)
            state = np.stack([zero + one, zero - one], axis=q) / np.sqrt(2)
        amplitudes = state.reshape(-1)
        if row is not None and row.any():
            amplitudes = np.where(bits[:, row == 1].all(axis=1), -1, 1) * amplitudes
    return float(amplitudes[0])


@check_generator
def generate_forrelation(n_samples, n_bits=4, n_functions=3, random_state=None):
    r"""Do several yes/no functions fit together?

    Each sample is a list of ``k`` functions of ``n`` bits with values 1 and -1,
    and the question is how large

    .. math::
        \Phi = \frac{1}{2^{(k+1)n/2}} \sum_{x_1 \dots x_k} f_1(x_1)
            (-1)^{x_1 \cdot x_2} f_2(x_2) \cdots (-1)^{x_{k-1} \cdot x_k} f_k(x_k)

    is: label ``1`` if ``Φ >= 3/5`` and ``-1`` if ``|Φ| <= 1/100``. Other lists are
    drawn again, and there are as many of each label. For many bits and functions
    this problem is as hard as anything a quantum computer can solve quickly
    (Aaronson and Ambainis, 2018), and Jäger and Krems (2023) turned it into a
    dataset. At the sizes used here an ordinary computer solves it at once.

    Each function is ``-1`` if all of up to three chosen bits are 1, else ``1``.
    The features say which bits are chosen: ``n`` zeros or ones per function (all
    zeros is the function that is always 1). At least one function uses three
    bits. The paper does not say how to draw the functions; here every choice of
    up to three bits is equally likely.

    Args:
        n_samples (int): Number of samples.
        n_bits (int): ``n``, 3 to 10.
        n_functions (int): ``k``, at least 2; the paper uses odd numbers from 3.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(n_samples, n_bits *
        n_functions)`` with values 0 and 1, and ``y`` in ``{-1, 1}``.

    Raises:
        ValueError: If ``n_bits`` or ``n_functions`` is out of range.

    Reference:
        arXiv:2207.05865, Eq. 1 and Definition 1.

    Example:
        >>> X, y = generate_forrelation(4, random_state=0)
        >>> X.shape, int(y.sum())
        ((4, 12), 0)
    """
    if not 3 <= n_bits <= _MAX_QUBITS:
        raise ValueError(f"n_bits must be between 3 and {_MAX_QUBITS}.")
    if n_functions < 2:
        raise ValueError("n_functions must be at least 2.")
    rng = check_random_state(random_state)
    subsets = [c for size in range(4) for c in combinations(range(n_bits), size)]
    choices = np.array([[q in c for q in range(n_bits)] for c in subsets], dtype=int)
    y = _balanced(n_samples, rng)
    X = np.empty((n_samples, n_bits * n_functions))
    for k in range(n_samples):
        for _ in tries("choose a smaller n_functions or n_bits"):
            functions = choices[rng.randint(len(choices), size=n_functions)]
            if functions.sum(axis=1).max() < 3:
                continue
            phi = _forrelation(functions)
            if (phi >= 3 / 5 - 1e-12) if y[k] == 1 else (abs(phi) <= 1 / 100):
                break
        X[k] = functions.ravel()
    return X, y


def concentratable_entanglement(states) -> np.ndarray:
    r"""How entangled a pure state of several qubits is.

    .. math::
        C = 1 - \frac{1}{2^n} \sum_{\alpha} \mathrm{Tr}[\rho_\alpha^2] ,

    where the sum runs over all groups ``α`` of qubits (the empty one counts 1) and
    ``ρ_α`` is the state of that group alone. It is 0 if no qubits are entangled
    and ``1/2 - 1/2^n`` for a GHZ state (arXiv:2109.03400, Eq. 6).

    Args:
        states: Amplitudes, shape ``(2^n,)`` or ``(m, 2^n)``.

    Returns:
        ndarray: One value per state (a scalar array for one state).

    Example:
        >>> bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
        >>> round(float(concentratable_entanglement(bell)), 3)
        0.25
    """
    states = np.asarray(states)
    n = int(np.log2(states.shape[-1]))
    if states.shape[-1] != 2**n or n < 1:
        raise ValueError("a state needs 2^n amplitudes.")
    tensor = states.reshape(-1, *(2,) * n)
    total = np.zeros(len(tensor))
    for size in range(n + 1):
        for group in combinations(range(1, n + 1), size):
            rest = [q for q in range(1, n + 1) if q not in group]
            matrix = tensor.transpose(0, *group, *rest)
            matrix = matrix.reshape(len(tensor), 2**size, -1)
            # The smaller side gives the same number.
            if 2 * size > n:
                matrix = matrix.transpose(0, 2, 1)
            rho = matrix @ matrix.conj().transpose(0, 2, 1)
            total += (np.abs(rho) ** 2).sum(axis=(1, 2))
    return (1 - total / 2**n).reshape(states.shape[:-1])


def _rotations(angles: np.ndarray) -> np.ndarray:
    """``RZ(c) RY(b) RZ(a)`` for angles of shape ``(..., 3)``."""
    a, b, c = np.moveaxis(angles, -1, 0)
    cos, sin = np.cos(b / 2), np.sin(b / 2)
    plus, minus = np.exp(-0.5j * (a + c)), np.exp(0.5j * (a - c))
    rows = [[plus * cos, -minus * sin], [minus.conj() * sin, plus.conj() * cos]]
    return np.moveaxis(np.array(rows), (0, 1), (-2, -1))


def _product_states(n_states: int, n_qubits: int, rng) -> np.ndarray:
    """Uniformly random one-qubit states side by side."""
    parts = rng.normal(size=(n_qubits, n_states, 2, 2)) @ [1, 1j]
    parts /= np.linalg.norm(parts, axis=-1, keepdims=True)
    out = parts[0]
    for part in parts[1:]:
        out = (out[:, :, None] * part[:, None, :]).reshape(n_states, -1)
    return out


def _hardware_efficient(states: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Layers of a rotation on every qubit, then CZ on neighbours (Fig. 3a)."""
    n = angles.shape[1]
    z = _z_values(n)
    cz = np.where((z[:, :-1] < 0) & (z[:, 1:] < 0), -1, 1).prod(axis=1)
    tensor = states.reshape(-1, *(2,) * n)
    for layer in _rotations(angles):
        for q, gate in enumerate(layer, start=1):
            tensor = np.moveaxis(np.tensordot(tensor, gate, axes=(q, 1)), -1, q)
        tensor = (tensor.reshape(-1, 2**n) * cz).reshape(tensor.shape)
    return tensor.reshape(-1, 2**n)


@lru_cache(maxsize=32)
def _entangler(n_qubits: int, target: float, tolerance: float) -> np.ndarray:
    """Angles that turn product states into states with ``C`` near ``target``.

    Trained once per setting, always from the same seed, so that every
    ``random_state`` draws from the same distribution (as in the paper, whose
    dataset is a list of trained angles).
    """
    rng = np.random.RandomState(0)
    train = _product_states(n_qubits**2 + 1, n_qubits, rng)
    check = _product_states(500, n_qubits, rng)
    shape = (2, n_qubits, 3)

    def success(angles):
        values = concentratable_entanglement(_hardware_efficient(check, angles))
        return np.mean(np.abs(values - target) <= tolerance)

    def loss(flat):
        states = _hardware_efficient(train, flat.reshape(shape))
        return np.mean((concentratable_entanglement(states) - target) ** 2)

    best, best_loss = None, np.inf
    for _ in range(6):
        start = rng.uniform(-np.pi, np.pi, size=np.prod(shape))
        found = minimize(loss, start, method="L-BFGS-B", options={"maxiter": 60})
        if found.fun < best_loss:
            best, best_loss = found.x.reshape(shape), found.fun
    if success(best) < 0.2:
        raise ValueError(
            f"could not train a circuit that gives entanglement {target} within "
            f"{tolerance}; choose a larger tolerance or another target."
        )
    return best


@check_generator
def generate_ntangled(
    n_samples,
    n_qubits=3,
    targets=(0.05, 0.25),
    tolerance=0.1,
    shots=None,
    random_state=None,
):
    r"""Is a state weakly or strongly entangled?

    The NTangled dataset (Schatzki et al., 2021). For each label a circuit is
    trained to turn random unentangled states into states whose
    :func:`concentratable_entanglement` is close to a target: 0.05 for label
    ``-1`` and 0.25 for label ``1``, within 0.1. Each layer of the circuit rotates
    every qubit and applies CZ to neighbours; there are two layers. States that
    miss the target by more than the tolerance are drawn again.

    The paper gives the states themselves to the quantum model. Here the features
    are measurements of every single qubit: ``<X_q>, <Y_q>, <Z_q>`` for qubit 0,
    then for qubit 1 and so on. For three qubits they fix the entanglement, as a
    quadratic function; for four they do not, so that task is harder.

    The circuits are trained here, from a fixed seed, and are not the published
    ones. The first call takes a few seconds.

    Args:
        n_samples (int): Number of samples.
        n_qubits (int): 3 or 4, the sizes the paper classifies.
        targets (tuple[float, float]): Entanglement of labels ``-1`` and ``1``.
        tolerance (float): Largest distance from the target.
        shots (int or None): Estimate each feature from this many measurements;
            ``None`` gives exact averages.
        random_state (int, RandomState or None): Seed.

    Returns:
        tuple[ndarray, ndarray]: ``X`` of shape ``(n_samples, 3 * n_qubits)`` and
        ``y`` in ``{-1, 1}``, as many of each as possible.

    Raises:
        ValueError: For another number of qubits, targets closer than twice the
            tolerance, or a target that cannot be reached.

    Reference:
        arXiv:2109.03400, Sections III.B, IV.A and IV.B.

    Example:
        >>> X, y = generate_ntangled(4, random_state=0)
        >>> X.shape, int(y.sum())
        ((4, 9), 0)
    """
    if n_qubits not in (3, 4):
        raise ValueError("n_qubits must be 3 or 4.")
    if np.shape(targets) != (2,) or not np.isfinite(targets).all():
        raise ValueError(f"targets must be two finite numbers, got {targets!r}.")
    low, high = targets
    if high - low < 2 * tolerance - 1e-12 or tolerance <= 0:
        raise ValueError("targets must be at least twice the tolerance apart.")
    rng = check_random_state(random_state)
    y = _balanced(n_samples, rng)
    states = np.empty((n_samples, 2**n_qubits), dtype=complex)
    for label, target in ((-1, low), (1, high)):
        angles = _entangler(n_qubits, float(target), float(tolerance))
        rows = np.flatnonzero(y == label)
        filled = 0
        while filled < len(rows):
            found = _hardware_efficient(
                _product_states(2 * len(rows), n_qubits, rng), angles
            )
            distance = np.abs(concentratable_entanglement(found) - target)
            found = found[distance <= tolerance][: len(rows) - filled]
            states[rows[filled : filled + len(found)]] = found
            filled += len(found)
    flips, z = _flips(n_qubits), _z_values(n_qubits)
    X = np.empty((n_samples, n_qubits, 3))
    for q in range(n_qubits):
        moved = states[:, flips[q]]
        X[:, q, 0] = (states.conj() * moved).sum(axis=1).real
        X[:, q, 1] = (states.conj() * -1j * z[:, q] * moved).sum(axis=1).real
        X[:, q, 2] = np.abs(states) ** 2 @ z[:, q]
    return _measured(X.reshape(n_samples, -1), shots, rng), y
