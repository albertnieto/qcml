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

r"""Quantum kernels, simulated exactly.

The circuits run on qcml's own simulator and the result is a NumPy array. If the data
are JAX arrays (also inside ``jax.jit`` and ``jax.grad``), if ``backend="pennylane"``, or
if ``dev_type`` names another PennyLane device, then JAX and PennyLane do it instead and
the result is a JAX array. The values are the same up to rounding.

Every kernel is available in two forms:

* ``kernel(x1, x2, **params)`` takes two feature vectors of shape
  ``(n_features,)`` and returns a scalar.
* ``kernel.gram_matrix(X1, X2, **params)`` takes two data sets of shape
  ``(n_samples, n_features)`` and returns the matrix ``K[i, j] = kernel(X1[i],
  X2[j])``. It simulates every data point **once** and then combines the
  results, so it needs ``n1 + n2`` simulations instead of ``n1 * n2``, or ``n``
  if both data sets are the same.
  :func:`qcml.utils.kernel.compute_gram_matrix` uses it automatically.

Fidelity kernels
    :func:`separable_kernel`, :func:`iqp_embedding_kernel`,
    :func:`angle_embedding_kernel` and :func:`amplitude_embedding_kernel`
    embed a data point ``x`` in a state :math:`|\phi(x)\rangle = U(x)|0\rangle`
    and return the fidelity

    .. math:: k(x, x') = |\langle \phi(x') | \phi(x) \rangle|^2 .

    This is the quantity a quantum computer estimates as the probability of
    measuring the all-zeros bit string after running ``U(x)`` and then
    ``U(x')^\dagger`` (Havlíček et al., 2019). Here it is computed from the
    exact state vectors, which gives the same number without sampling noise.
    Fidelity kernels are symmetric, positive semi-definite, take values in
    ``[0, 1]`` and satisfy ``k(x, x) = 1``.

    :func:`pauli_feature_map_kernel` (with :func:`z_feature_map_kernel` and
    :func:`zz_feature_map_kernel`), :func:`hardware_efficient_kernel` and
    :func:`covariant_kernel` are further fidelity kernels.

Data scale (bandwidth)
    Kernels that use the data as rotation angles take ``scale``: the data are
    multiplied by it before encoding. A large scale makes all points look
    different from each other, a small one makes them look alike; tune it like
    ``gamma`` of an RBF kernel (Shaydulin and Wild, 2022; Canatar et al.,
    2023). :func:`amplitude_embedding_kernel` has none: it normalises each
    vector, so a common factor changes nothing.

Projected kernel
    :func:`projected_quantum_kernel` measures every qubit in the X, Y and Z
    basis and applies a Gaussian kernel to these expectation values
    (Huang et al., 2021).

References:
    * V. Havlíček et al., "Supervised learning with quantum-enhanced feature
      spaces", Nature 567, 209 (2019). arXiv:1804.11326.
    * H.-Y. Huang et al., "Power of data in quantum machine learning",
      Nature Communications 12, 2631 (2021). arXiv:2011.01938.
    * J. Bowles, S. Ahmed and M. Schuld, "Better than classical? The subtle
      art of benchmarking quantum machine learning models" (2024).
      arXiv:2403.07059.

arXiv versions of the works named above: arXiv:1804.11326v2, 2011.01938v2, 2105.03406v2,
2111.05451v4, 2208.11060v2 and 2403.07059v2.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable

import numpy as np
from scipy.linalg.blas import zherk

from qcml._extras import needed_for
from qcml._validation import check_finite, check_kernel_inputs
from qcml.backends import get_backend
from qcml.backends.base import circuit_backend
from qcml.backends.builtin import word_means
from qcml.circuits import Circuit, Parameter
from qcml.kernels import feature_maps
from qcml.kernels._shapes import pairwise

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_DEVICE",
    "amplitude_embedding_kernel",
    "angle_embedding_kernel",
    "covariant_kernel",
    "default_projected_gamma",
    "hardware_efficient_kernel",
    "iqp_embedding_kernel",
    "pauli_feature_map_kernel",
    "projected_quantum_features",
    "projected_quantum_kernel",
    "separable_kernel",
    "z_feature_map_kernel",
    "zz_feature_map_kernel",
]

DEFAULT_DEVICE = "default.qubit"
"""PennyLane device used when ``dev_type`` is not given."""

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _is_jax(array) -> bool:
    """Whether ``array`` belongs to JAX, also while JAX only traces it."""
    return type(array).__module__.startswith("jax")


def _jax_circuits():
    """The circuits for JAX, which are loaded only when they are needed."""
    with needed_for("this way to calculate a quantum kernel", "pennylane"):
        from qcml.kernels import _quantum_jax

    return _quantum_jax


def _way(X1, X2, backend, dev_type: str = DEFAULT_DEVICE):
    """What runs the circuits: ``None`` for JAX, or a backend."""
    if backend is not None:
        return circuit_backend(backend)
    if _is_jax(X1) or _is_jax(X2) or dev_type != DEFAULT_DEVICE:
        return None
    return "qcml"


def _module(way):
    """The library for the arithmetic: only JAX's own way needs its arrays."""
    if way is not None:
        return np
    _jax_circuits()  # switches JAX to 64-bit numbers
    import jax.numpy as jnp

    return jnp


def _as_matrix(X, module=None):
    """Return ``X`` as a float64 array of shape ``(n_samples, n_features)``."""
    if module is None:
        module = _module(None if _is_jax(X) else "qcml")
    X = module.asarray(X, dtype=module.float64)
    if X.ndim != 2:
        raise ValueError(
            f"Expected a 2D array of shape (n_samples, n_features), got {X.shape}."
        )
    return X


def _scaled(X1, X2, scale: float, way) -> tuple:
    """Both inputs as matrices times ``scale``; the same object if they are the same."""
    module = _module(way)
    first = scale * _as_matrix(X1, module)
    return first, first if X2 is X1 else scale * _as_matrix(X2, module)


def _known(array) -> np.ndarray | None:
    """The numbers of ``array``, or ``None`` while JAX only traces it."""
    try:
        return np.asarray(array)
    except Exception as error:
        if type(error).__name__ != "TracerArrayConversionError":
            raise
        return None


def _same_data(X1, X2) -> bool:
    """Whether both inputs hold the same values, so that one simulation is enough."""
    if X1 is X2:
        return True
    X1, X2 = _known(X1), _known(X2)
    # values unknown while JAX traces: simulate both
    return X1 is not None and X2 is not None and np.array_equal(X1, X2)


def _map_both(fn: Callable, X1, X2) -> tuple:
    """``fn`` applied to every row of both inputs, only once if they are equal."""
    first = fn(X1)
    return first, first if _same_data(X1, X2) else fn(X2)


def _backend_states(backend, circuit_of: Callable, X) -> np.ndarray:
    """The states of ``circuit_of(x)`` for every row, run on ``backend``.

    One circuit runs with a table of angles, so that a backend can do all rows in
    one go.
    """
    if isinstance(backend, str):
        backend = get_backend(backend)
    X = np.asarray(X)
    if circuit_of is feature_maps.amplitude_circuit:  # its values are the states
        states = np.stack([np.asarray(backend.state(circuit_of(x))) for x in X])
    else:
        states = backend.state(*_with_parameters(circuit_of(X.T), len(X)))
    return np.asarray(states, dtype=np.complex128)


def _with_parameters(circuit: Circuit, n_rows: int) -> tuple[Circuit, np.ndarray]:
    """Arrays of angles as parameters, and the table with one row per data point."""
    gates, columns, place = [], [], {}
    done = {}  # a repeated layer holds the same gate objects again
    for gate in circuit.gates:
        if id(gate) in done:
            gates.append(done[id(gate)])
            continue
        name, qubits, *values = gate
        for i, value in enumerate(values):
            if np.ndim(value) == 1:
                key = np.asarray(value).tobytes()
                if key not in place:  # the same feature again
                    place[key] = Parameter(len(columns))
                    columns.append(value)
                values[i] = place[key]
        done[id(gate)] = (name, qubits, *values)
        gates.append(done[id(gate)])
    return Circuit(circuit.n_qubits, gates), np.reshape(columns, (-1, n_rows)).T


def _backend_gram(backend, circuit_of: Callable, X1, X2) -> np.ndarray:
    if isinstance(backend, str):
        backend = get_backend(backend)
    if getattr(backend, "counts_only", False):  # a real device: no states
        circuits1 = [circuit_of(x) for x in np.asarray(X1)]
        circuits2 = [circuit_of(x) for x in np.asarray(X2)]
        return np.asarray(backend.overlaps(circuits1, circuits2))
    states1, states2 = _map_both(
        lambda X: _backend_states(backend, circuit_of, X), X1, X2
    )
    return _fidelity_gram(states1, states2)


def _jax_gram(states_fn: Callable, X1, X2):
    in_jax = _jax_circuits()
    return _fidelity_gram(
        *_map_both(lambda X: in_jax.map_in_chunks(states_fn, X), X1, X2)
    )


def _product_gram(states_of: Callable, X1, X2) -> np.ndarray:
    """Fidelities of product states, qubit by qubit.

    ``states_of(x)`` gives the two amplitudes of a qubit for its feature in every row.
    The overlap of two product states is the product of the overlaps of each qubit, so
    the full ``2**n_qubits`` state vector is never built.
    """
    K = np.ones((len(X1), len(X2)))
    for x1, x2 in zip(X1.T, X2.T, strict=True):
        (a1, b1), (a2, b2) = states_of(x1), states_of(x2)
        overlap = np.multiply.outer(a1, np.conj(a2))
        overlap = overlap + np.multiply.outer(b1, np.conj(b2))
        K *= overlap.real**2 + overlap.imag**2
    return K


def _fidelity_gram(states1, states2):
    """``|<psi2_j|psi1_i>|^2`` for state vectors of shape ``(n, 2**n_qubits)``."""
    if states1 is states2 and isinstance(states1, np.ndarray):
        # The table is symmetric: BLAS computes one half and leaves zeros in the other.
        overlaps = zherk(1.0, states1.T, trans=2, lower=1)
        half = overlaps.real**2 + overlaps.imag**2
        gram = half + half.T
        np.fill_diagonal(gram, half.diagonal())
        return gram
    overlaps = states1 @ states2.conj().T
    return overlaps.real**2 + overlaps.imag**2


def _with_gram_matrix(gram_fn: Callable) -> Callable:
    """Attach ``gram_fn`` to a pairwise kernel as ``kernel.gram_matrix``."""

    @functools.wraps(gram_fn)
    def gram_matrix(X1, X2, *args, **kwargs):
        check_kernel_inputs(X1, X2)
        K = gram_fn(X1, X2, *args, **kwargs)
        check_finite("the kernel value (are the inputs very large?)", K)
        return K

    def decorator(kernel: Callable) -> Callable:
        kernel.gram_matrix = gram_matrix
        return kernel

    return decorator


# --------------------------------------------------------------------------- #
# Separable kernel
# --------------------------------------------------------------------------- #


def _separable_gram(X1, X2, encoding_layers: int = 1, scale: float = 1.0, backend=None):
    way, layers = _way(X1, X2, backend), int(encoding_layers)
    X1, X2 = _scaled(X1, X2, scale, way)
    if way is None:
        in_jax = _jax_circuits()
        states_fn = in_jax.separable_states_fn(layers)
        return in_jax.product_fidelity_gram(
            *_map_both(lambda X: in_jax.map_in_chunks(states_fn, X), X1, X2)
        )
    if backend is not None:
        return _backend_gram(
            way, lambda x: feature_maps.separable_circuit(x, layers), X1, X2
        )

    def states_of(x):
        c, s = np.cos(np.pi / 8), np.sin(np.pi / 8)
        cos, sin = np.cos(x / 2), np.sin(x / 2)
        a, b = np.ones(len(x), dtype=complex), np.zeros(len(x), dtype=complex)
        for _ in range(layers):
            a, b = c * a - 1j * s * b, c * b - 1j * s * a  # RX(pi/4)
            a, b = cos * a - sin * b, sin * a + cos * b  # RY(x)
        return a, b

    return _product_gram(states_of, X1, X2)


@_with_gram_matrix(_separable_gram)
def separable_kernel(
    x1, x2, encoding_layers: int = 1, scale: float = 1.0, backend=None
):
    r"""Fidelity kernel of a product (unentangled) embedding.

    Every feature ``x_i`` is encoded on its own qubit by ``L`` layers of a fixed
    rotation followed by a data rotation:

    .. math::
        |\phi(x)\rangle = \bigotimes_{i} \left[R_Y(x_i) R_X(\pi/4)\right]^L |0\rangle,
        \qquad
        k(x, x') = \prod_i |\langle \phi_i(x'_i) | \phi_i(x_i) \rangle|^2 .

    This is the kernel of :class:`qcml.models.SeparableKernelClassifier`
    (Bowles et al., 2024, Appendix C.18). Because the state has no
    entanglement, the kernel is computed qubit by qubit, so its cost grows
    linearly with the number of features.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        encoding_layers: Number of layers ``L``.
        scale: The data are multiplied by this before encoding.
        backend: Run the circuits of :mod:`qcml.kernels.feature_maps` on this
            backend (a name or a :class:`~qcml.backends.base.Backend`) instead of
            the built-in simulation. The values are the same.

    Returns:
        A scalar in ``[0, 1]``.

    Example:
        >>> import numpy as np
        >>> x = np.array([0.1, 0.2])
        >>> float(separable_kernel(x, x))
        1.0
    """
    return pairwise(
        _separable_gram,
        x1,
        x2,
        encoding_layers=encoding_layers,
        scale=scale,
        backend=backend,
    )


# --------------------------------------------------------------------------- #
# Angle and amplitude embeddings
# --------------------------------------------------------------------------- #

# The state of one qubit after a rotation by x.
_ROTATED = {
    "X": lambda x: (np.cos(x / 2), -1j * np.sin(x / 2)),
    "Y": lambda x: (np.cos(x / 2), np.sin(x / 2)),
    "Z": lambda x: (np.exp(-0.5j * x), np.zeros(len(x))),
}


def _angle_gram(X1, X2, rotation: str = "Y", scale: float = 1.0, backend=None):
    if rotation not in _ROTATED:
        raise ValueError(
            f"Unknown rotation {rotation!r}. Expected one of {sorted(_ROTATED)}."
        )
    way = _way(X1, X2, backend)
    X1, X2 = _scaled(X1, X2, scale, way)
    if way is None:
        in_jax = _jax_circuits()
        states_fn = in_jax.angle_states_fn(rotation)
        return in_jax.product_fidelity_gram(
            *_map_both(lambda X: in_jax.map_in_chunks(states_fn, X), X1, X2)
        )
    if backend is not None:
        return _backend_gram(
            way, lambda x: feature_maps.angle_circuit(x, rotation), X1, X2
        )
    return _product_gram(_ROTATED[rotation], X1, X2)


@_with_gram_matrix(_angle_gram)
def angle_embedding_kernel(
    x1, x2, rotation: str = "Y", scale: float = 1.0, backend=None
):
    r"""Fidelity kernel of angle encoding (one rotation per feature).

    .. math::
        |\phi(x)\rangle = \bigotimes_i R_\sigma(x_i) |0\rangle,
        \qquad
        k(x, x') = \prod_i \cos^2\!\left(\frac{x_i - x'_i}{2}\right)
        \quad\text{for } \sigma \in \{X, Y\}.

    This is the same embedding as PennyLane's ``qml.AngleEmbedding``. A ``Z``
    rotation only adds a phase to ``|0>``, so with ``rotation="Z"`` the kernel
    is always ``1``.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        rotation: Rotation axis, ``"X"``, ``"Y"`` or ``"Z"``.
        scale: The data are multiplied by this before encoding.
        backend: Run the circuits of :mod:`qcml.kernels.feature_maps` on this
            backend (a name or a :class:`~qcml.backends.base.Backend`) instead of
            the built-in simulation. The values are the same.

    Returns:
        A scalar in ``[0, 1]``.

    Example:
        >>> import numpy as np
        >>> round(float(angle_embedding_kernel(np.array([0.0]), np.array([np.pi / 2]))), 6)
        0.5
    """
    return pairwise(
        _angle_gram, x1, x2, rotation=rotation, scale=scale, backend=backend
    )


def _amplitude_states(X, pad_with: float, normalize: bool, module):
    X = _as_matrix(X, module)
    n_features = X.shape[1]
    n_qubits = max(1, int(np.ceil(np.log2(n_features))))
    states = module.pad(
        X, ((0, 0), (0, 2**n_qubits - n_features)), constant_values=pad_with
    )
    norms = module.linalg.norm(states, axis=1, keepdims=True)
    known = _known(norms)  # traced values cannot be checked: trust the caller
    if known is not None and np.any(known == 0):
        raise ValueError(
            "Amplitude embedding needs a vector that is not all zeros: a quantum "
            "state has length 1."
        )
    if normalize:
        return states / norms
    if known is not None and not np.allclose(known, 1.0, atol=1e-7):
        raise ValueError(
            "With normalize=False every (padded) input vector must have norm 1."
        )
    return states


def _amplitude_gram(
    X1, X2, pad_with: float = 0.0, normalize: bool = True, backend=None
):
    way = _way(X1, X2, backend)
    states1 = _amplitude_states(X1, pad_with, normalize, _module(way))
    states2 = _amplitude_states(X2, pad_with, normalize, _module(way))
    if way is not None and backend is not None:
        return _backend_gram(way, feature_maps.amplitude_circuit, states1, states2)
    return (states1 @ states2.T) ** 2


@_with_gram_matrix(_amplitude_gram)
def amplitude_embedding_kernel(
    x1, x2, pad_with: float = 0.0, normalize: bool = True, backend=None
):
    r"""Fidelity kernel of amplitude encoding.

    The feature vector is padded with ``pad_with`` to length
    ``2**ceil(log2(n_features))``, normalised, and used as the amplitudes of
    the state (the same embedding as PennyLane's ``qml.AmplitudeEmbedding``):

    .. math::
        |\phi(x)\rangle = \frac{1}{\lVert x \rVert}\sum_j x_j |j\rangle,
        \qquad
        k(x, x') = \frac{(x \cdot x')^2}{\lVert x \rVert^2 \lVert x' \rVert^2}.

    So this kernel is the squared cosine similarity of the padded vectors.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        pad_with: Value used to pad the vectors to a power of two.
        normalize: Normalise the padded vectors to unit length. If ``False``,
            they must already have norm 1.
        backend: Run the circuits of :mod:`qcml.kernels.feature_maps` on this
            backend (a name or a :class:`~qcml.backends.base.Backend`) instead of
            the built-in simulation. The values are the same.

    Returns:
        A scalar in ``[0, 1]``.

    Raises:
        ValueError: If ``normalize=False`` and a vector does not have norm 1.

    Example:
        >>> import numpy as np
        >>> round(float(amplitude_embedding_kernel(np.array([1.0, 0.0]), np.array([1.0, 1.0]))), 6)
        0.5
    """
    return pairwise(
        _amplitude_gram, x1, x2, pad_with=pad_with, normalize=normalize, backend=backend
    )


# --------------------------------------------------------------------------- #
# IQP embedding
# --------------------------------------------------------------------------- #


_IQP_FEATURE_MAPS = ("pennylane", "havlicek")


def _iqp_gram(
    X1,
    X2,
    repeats: int = 1,
    feature_map: str = "pennylane",
    dev_type: str = DEFAULT_DEVICE,
    scale: float = 1.0,
    backend=None,
):
    if feature_map not in _IQP_FEATURE_MAPS:
        raise ValueError(
            f"Unknown feature_map {feature_map!r}. Expected one of {_IQP_FEATURE_MAPS}."
        )
    way = _way(X1, X2, backend, dev_type)
    X1, X2 = _scaled(X1, X2, scale, way)
    if way is None:
        states_fn = _jax_circuits().iqp_states_fn(
            X1.shape[1], int(repeats), feature_map, dev_type
        )
        return _jax_gram(states_fn, X1, X2)
    return _backend_gram(
        way, lambda x: feature_maps.iqp_circuit(x, int(repeats), feature_map), X1, X2
    )


@_with_gram_matrix(_iqp_gram)
def iqp_embedding_kernel(
    x1,
    x2,
    repeats: int = 1,
    feature_map: str = "pennylane",
    dev_type: str = DEFAULT_DEVICE,
    scale: float = 1.0,
    backend=None,
):
    r"""Fidelity kernel of an IQP-style embedding.

    Two feature maps are available. Both put one feature on each qubit and
    apply ``repeats`` layers of Hadamard gates followed by a diagonal phase
    :math:`U_Z(x)`, so the state is :math:`[U_Z(x) H^{\otimes n}]^{r}|0\rangle`.

    ``feature_map="pennylane"`` (default)
        PennyLane's ``qml.IQPEmbedding``, as used by Bowles et al. (2024,
        Appendix C.9) and by :class:`qcml.models.IQPKernelClassifier`:

        .. math::
            U_Z(x) = \exp\!\Big(-\tfrac{i}{2}\Big[\sum_i x_i Z_i
            + \sum_{i<j} x_i x_j Z_i Z_j\Big]\Big).

    ``feature_map="havlicek"``
        The feature map of Havlíček et al. (2019), Eq. 26 with
        :math:`\phi_i = x_i` and :math:`\phi_{ij} = (\pi - x_i)(\pi - x_j)`,
        with interactions between all pairs of qubits:

        .. math::
            U_Z(x) = \exp\!\Big(i\Big[\sum_i x_i Z_i
            + \sum_{i<j} (\pi - x_i)(\pi - x_j) Z_i Z_j\Big]\Big).

        The paper uses two layers (``repeats=2``) and data in :math:`(0, 2\pi]`.

    The "E2" embedding of Huang et al. (2021) has the same two-layer structure
    with :math:`x_i x_j` products, like the PennyLane map up to the scale of
    the angles.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        repeats: Number of layers ``r``.
        feature_map: ``"pennylane"`` or ``"havlicek"``.
        dev_type: PennyLane device used to simulate the state.
        scale: The data are multiplied by this before encoding.
        backend: Run the circuits of :mod:`qcml.kernels.feature_maps` on this
            backend (a name or a :class:`~qcml.backends.base.Backend`) instead of
            the built-in simulation. The values are the same.

    Returns:
        A scalar in ``[0, 1]``.

    Raises:
        ValueError: If ``feature_map`` is unknown.

    Example:
        >>> import numpy as np
        >>> x = np.array([0.1, 0.2, 0.3])
        >>> round(float(iqp_embedding_kernel(x, x)), 6)
        1.0
    """
    return pairwise(
        _iqp_gram,
        x1,
        x2,
        repeats=repeats,
        feature_map=feature_map,
        dev_type=dev_type,
        scale=scale,
        backend=backend,
    )


# --------------------------------------------------------------------------- #
# Pauli feature maps and the hardware-efficient embedding
# --------------------------------------------------------------------------- #


def _pauli_gram(
    X1,
    X2,
    paulis: tuple = ("Z", "ZZ"),
    repeats: int = 2,
    entanglement: str = "full",
    scale: float = 1.0,
    backend=None,
):
    way = _way(X1, X2, backend)
    X1, X2 = _scaled(X1, X2, scale, way)
    paulis = (paulis,) if isinstance(paulis, str) else tuple(paulis)
    for pauli in paulis:
        if not pauli or set(pauli) - set("XYZ"):
            raise ValueError(f"A Pauli string uses only X, Y and Z, got {pauli!r}.")
    terms = [
        (group, pauli)
        for pauli in paulis
        for group in feature_maps.qubit_groups(X1.shape[1], len(pauli), entanglement)
    ]
    if way is None:
        states_fn = _jax_circuits().pauli_states_fn(
            X1.shape[1], tuple(terms), int(repeats)
        )
        return _jax_gram(states_fn, X1, X2)
    return _backend_gram(
        way, lambda x: feature_maps.pauli_circuit(x, terms, int(repeats)), X1, X2
    )


@_with_gram_matrix(_pauli_gram)
def pauli_feature_map_kernel(
    x1,
    x2,
    paulis: tuple = ("Z", "ZZ"),
    repeats: int = 2,
    entanglement: str = "full",
    scale: float = 1.0,
    backend=None,
):
    r"""Fidelity kernel of a Pauli feature map (as in Qiskit).

    One qubit per feature. Each of the ``repeats`` layers applies a Hadamard
    gate to every qubit and then, for every Pauli string ``P`` in ``paulis``
    and every group of qubits ``S`` of its length, the rotation

    .. math::
        \exp\!\big(-i\, \phi_S(x)\, P_S\big), \qquad
        \phi_{\{i\}}(x) = x_i, \qquad
        \phi_S(x) = \prod_{i \in S} (\pi - x_i).

    This is the circuit of Qiskit's ``pauli_feature_map`` with its default
    data map and ``alpha=2``; the tests compare the two.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        paulis: Pauli strings, such as ``("Z", "ZZ")`` or ``("X", "YY")``. As
            in Qiskit, a string is read from right to left: in ``"XY"`` the
            ``Y`` acts on the first qubit of the group.
        repeats: Number of layers.
        entanglement: Which groups get multi-qubit rotations: ``"full"`` (all),
            ``"linear"`` (neighbours) or ``"circular"`` (neighbours, closing
            the ring).
        scale: The data are multiplied by this before encoding.
        backend: Run the circuits of :mod:`qcml.kernels.feature_maps` on this
            backend (a name or a :class:`~qcml.backends.base.Backend`) instead of
            the built-in simulation. The values are the same.

    Returns:
        A scalar in ``[0, 1]``.

    Raises:
        ValueError: For a bad Pauli string or entanglement, or a string longer
            than the number of features.

    Example:
        >>> import numpy as np
        >>> x = np.array([0.1, 0.2, 0.3])
        >>> round(float(pauli_feature_map_kernel(x, x, paulis=("X", "YZ"))), 6)
        1.0
    """
    return pairwise(
        _pauli_gram,
        x1,
        x2,
        paulis=paulis,
        repeats=repeats,
        entanglement=entanglement,
        scale=scale,
        backend=backend,
    )


def _z_gram(X1, X2, repeats: int = 2, scale: float = 1.0, backend=None):
    return _pauli_gram(
        X1, X2, paulis=("Z",), repeats=repeats, scale=scale, backend=backend
    )


@_with_gram_matrix(_z_gram)
def z_feature_map_kernel(x1, x2, repeats: int = 2, scale: float = 1.0, backend=None):
    r"""Fidelity kernel of the Z feature map: no entanglement.

    :func:`pauli_feature_map_kernel` with ``paulis=("Z",)``. With one layer it
    equals :math:`\prod_i \cos^2(x_i - x'_i)`, which a classical computer
    evaluates directly: use it as a baseline.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        repeats: Number of layers.
        scale: The data are multiplied by this before encoding.
        backend: Run the circuits of :mod:`qcml.kernels.feature_maps` on this
            backend (a name or a :class:`~qcml.backends.base.Backend`) instead of
            the built-in simulation. The values are the same.

    Returns:
        A scalar in ``[0, 1]``.
    """
    return pairwise(_z_gram, x1, x2, repeats=repeats, scale=scale, backend=backend)


def _zz_gram(
    X1,
    X2,
    repeats: int = 2,
    entanglement: str = "full",
    scale: float = 1.0,
    backend=None,
):
    return _pauli_gram(
        X1,
        X2,
        paulis=("Z", "ZZ"),
        repeats=repeats,
        entanglement=entanglement,
        scale=scale,
        backend=backend,
    )


@_with_gram_matrix(_zz_gram)
def zz_feature_map_kernel(
    x1,
    x2,
    repeats: int = 2,
    entanglement: str = "full",
    scale: float = 1.0,
    backend=None,
):
    r"""Fidelity kernel of the ZZ feature map (Havlíček et al., 2019).

    :func:`pauli_feature_map_kernel` with ``paulis=("Z", "ZZ")``, Qiskit's
    ``zz_feature_map``. With full entanglement it equals
    :func:`iqp_embedding_kernel` with ``feature_map="havlicek"``.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        repeats: Number of layers.
        entanglement: ``"full"``, ``"linear"`` or ``"circular"``.
        scale: The data are multiplied by this before encoding.
        backend: Run the circuits of :mod:`qcml.kernels.feature_maps` on this
            backend (a name or a :class:`~qcml.backends.base.Backend`) instead of
            the built-in simulation. The values are the same.

    Returns:
        A scalar in ``[0, 1]``.
    """
    return pairwise(
        _zz_gram,
        x1,
        x2,
        repeats=repeats,
        entanglement=entanglement,
        scale=scale,
        backend=backend,
    )


def _hardware_efficient_gram(
    X1,
    X2,
    layers: int = 2,
    rotations: tuple = ("Y", "Z"),
    entangler: str = "CNOT",
    entanglement: str = "linear",
    scale: float = 1.0,
    backend=None,
):
    rotations = tuple(rotations)
    if not rotations or set(rotations) - set(_ROTATED):
        raise ValueError(f"rotations must be a sequence of X, Y, Z, got {rotations}.")
    if entangler not in ("CNOT", "CZ"):
        raise ValueError(f"entangler must be 'CNOT' or 'CZ', got {entangler!r}.")
    way = _way(X1, X2, backend)
    X1, X2 = _scaled(X1, X2, scale, way)
    n = X1.shape[1]
    pairs = feature_maps.qubit_groups(n, 2, entanglement) if n > 1 else []
    if way is None:
        states_fn = _jax_circuits().hardware_efficient_states_fn(
            n, int(layers), rotations, entangler, tuple(pairs)
        )
        return _jax_gram(states_fn, X1, X2)
    return _backend_gram(
        way,
        lambda x: feature_maps.hardware_efficient_circuit(
            x, pairs, int(layers), rotations, entangler
        ),
        X1,
        X2,
    )


@_with_gram_matrix(_hardware_efficient_gram)
def hardware_efficient_kernel(
    x1,
    x2,
    layers: int = 2,
    rotations: tuple = ("Y", "Z"),
    entangler: str = "CNOT",
    entanglement: str = "linear",
    scale: float = 1.0,
    backend=None,
):
    r"""Fidelity kernel of a "hardware-efficient" embedding.

    One qubit per feature. Each layer rotates qubit ``i`` by the angle
    :math:`x_i` about every axis in ``rotations``, then applies two-qubit gates
    between neighbours. "Hardware-efficient" means it uses only gates and
    connections that today's chips have (Kandala et al., 2017; used as a data
    embedding by Thanasilp et al., 2024).

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        layers: Number of layers.
        rotations: Rotation axes, applied in this order, from ``"X"``, ``"Y"``
            and ``"Z"``.
        entangler: ``"CNOT"`` or ``"CZ"``.
        entanglement: ``"linear"``, ``"circular"`` or ``"full"``.
        scale: The data are multiplied by this before encoding.
        backend: Run the circuits of :mod:`qcml.kernels.feature_maps` on this
            backend (a name or a :class:`~qcml.backends.base.Backend`) instead of
            the built-in simulation. The values are the same.

    Returns:
        A scalar in ``[0, 1]``.

    Raises:
        ValueError: If a setting is unknown.

    Example:
        >>> import numpy as np
        >>> x = np.array([0.1, 0.2, 0.3])
        >>> round(float(hardware_efficient_kernel(x, x)), 6)
        1.0
    """
    return pairwise(
        _hardware_efficient_gram,
        x1,
        x2,
        layers=layers,
        rotations=rotations,
        entangler=entangler,
        entanglement=entanglement,
        scale=scale,
        backend=backend,
    )


# --------------------------------------------------------------------------- #
# Covariant kernel
# --------------------------------------------------------------------------- #


def _covariant_gram(
    X1, X2, edges=None, fiducial_angle: float = np.pi / 2, backend=None
):
    way = _way(X1, X2, backend)
    X1, X2 = _scaled(X1, X2, 1.0, way)
    if X1.shape[1] % 2 or X1.shape[1] != X2.shape[1]:
        raise ValueError(
            "covariant_kernel needs two features (rotation angles) per qubit."
        )
    n_qubits = X1.shape[1] // 2
    if edges is None:
        edges = [(q, q + 1) for q in range(n_qubits - 1)]
    edges = tuple(map(tuple, edges))
    for a, b in edges:
        if a == b or not (0 <= a < n_qubits and 0 <= b < n_qubits):
            raise ValueError(
                f"Edge {(a, b)} needs two different qubits below {n_qubits}."
            )
    if way is None:
        states_fn = _jax_circuits().covariant_states_fn(
            n_qubits, edges, float(fiducial_angle)
        )
        return _jax_gram(states_fn, X1, X2)
    return _backend_gram(
        way,
        lambda x: feature_maps.covariant_circuit(x, edges, float(fiducial_angle)),
        X1,
        X2,
    )


@_with_gram_matrix(_covariant_gram)
def covariant_kernel(
    x1, x2, edges=None, fiducial_angle: float = np.pi / 2, backend=None
):
    r"""Covariant quantum kernel for data made of qubit rotations (Glick et al.).

    A covariant kernel is for data that are elements of a **group** (here:
    rotations of each qubit). The data point acts on a fixed *fiducial state*
    :math:`|\psi\rangle`:

    .. math::
        k(x, x') = |\langle\psi| D_x^\dagger D_{x'} |\psi\rangle|^2,
        \qquad D_x = \bigotimes_{q} R_X(x_{2q})\, R_Z(x_{2q+1}),

    with :math:`|\psi\rangle = \prod_{(a,b)\in E} CZ_{ab} \prod_q R_Y(\lambda)
    |0\rangle` (Eq. 5 of the paper). At :math:`\lambda = \pi/2` it is the graph
    state of the edges ``E``. ``x`` holds two angles per qubit, as made by
    :func:`~qcml.data.generate_labeling_cosets`.

    It is **not** a general-purpose kernel: use it when your features really are
    these rotation angles. For another group, write its circuit and use
    :func:`~qcml.kernels.custom.fidelity_kernel`. To learn ``fiducial_angle``
    from data, compare values with
    :func:`~qcml.kernels.analysis.kernel_target_alignment`.

    Args:
        x1: First input, shape ``(2 * n_qubits,)``.
        x2: Second input, shape ``(2 * n_qubits,)``.
        edges: Pairs of qubits joined by a CZ gate. Default: a chain.
        fiducial_angle: :math:`\lambda`.
        backend: Run the circuits of :mod:`qcml.kernels.feature_maps` on this
            backend (a name or a :class:`~qcml.backends.base.Backend`) instead of
            the built-in simulation. The values are the same.

    Returns:
        A scalar in ``[0, 1]``.

    Raises:
        ValueError: For an odd number of features or a bad edge.

    Reference:
        J. R. Glick et al., "Covariant quantum kernels for data with group
        structure", arXiv:2105.03406.

    Example:
        >>> import numpy as np
        >>> x = np.array([0.1, 0.2, 0.3, 0.4])
        >>> round(float(covariant_kernel(x, x)), 6)
        1.0
    """
    return pairwise(
        _covariant_gram,
        x1,
        x2,
        edges=edges,
        fiducial_angle=fiducial_angle,
        backend=backend,
    )


# --------------------------------------------------------------------------- #
# Projected quantum kernel
# --------------------------------------------------------------------------- #

_PQK_EMBEDDINGS = ("Hamiltonian", "IQP")


def _pqk_backend_features(
    backend,
    X,
    embedding: str,
    t: float,
    trotter_steps: int,
    seed: int,
    paulis: str,
    subsystem: int,
    groups: str,
) -> np.ndarray:
    n_features = X.shape[1]
    if embedding == "IQP":
        n_qubits = n_features

        def circuit_of(x):
            return feature_maps.iqp_circuit(x, 2)

    else:
        n_qubits = n_features + 1
        angles = feature_maps.haar_random_rotation_angles(n_qubits, seed)
        step = 2.0 * t * n_features / trotter_steps

        def circuit_of(x):
            return feature_maps.hamiltonian_circuit(x, angles, step, trotter_steps)

    words = []
    for factors in feature_maps.pqk_observables(n_qubits, paulis, subsystem, groups):
        word = ["I"] * n_qubits
        for letter, q in factors:
            word[q] = letter
        words.append("".join(word))
    if isinstance(backend, str):
        backend = get_backend(backend)
    if getattr(backend, "counts_only", False):  # a real device: no states
        circuits = [circuit_of(x) for x in np.asarray(X)]
        return np.asarray(backend.expectations(circuits, words))
    states = _backend_states(backend, circuit_of, X)
    return word_means(np.ascontiguousarray(states), words, n_qubits)


def projected_quantum_features(
    X,
    embedding: str = "Hamiltonian",
    t: float = 1.0 / 3,
    trotter_steps: int = 5,
    seed: int = 42,
    dev_type: str = DEFAULT_DEVICE,
    scale: float = 1.0,
    paulis: str = "XYZ",
    subsystem: int = 1,
    groups: str = "linear",
    backend=None,
):
    r"""Single-qubit Pauli expectation values of the embedded states.

    For every data point ``x`` this returns the vector

    .. math::
        \big(\langle X_1\rangle, \dots, \langle X_n\rangle,
        \langle Y_1\rangle, \dots, \langle Y_n\rangle,
        \langle Z_1\rangle, \dots, \langle Z_n\rangle\big)

    of the state :math:`\rho(x)`. These numbers fully describe the one-qubit
    reduced density matrices :math:`\rho_k(x)` used by the projected quantum
    kernel of Huang et al. (2021).

    Embeddings:

    ``"Hamiltonian"`` (default, "E3" in Huang et al.)
        ``n_features + 1`` qubits start in fixed Haar-random single-qubit
        states. Then ``T = trotter_steps`` Trotter steps of the 1D Heisenberg
        evolution are applied, with couplings given by the data:

        .. math::
            |\phi(x)\rangle = \Big[\prod_{j=1}^{n} e^{-i\frac{\tau}{T} x_j
            (X_j X_{j+1} + Y_j Y_{j+1} + Z_j Z_{j+1})}\Big]^T
            \bigotimes_{j=1}^{n+1} |\psi_j\rangle,
            \qquad \tau = t \cdot n_\text{features}.

        Huang et al. use ``t = 1/3`` (so :math:`\tau = n/3`) and ``T = 20``.
    ``"IQP"`` ("E2" in Huang et al.)
        ``qml.IQPEmbedding`` with two layers; see :func:`iqp_embedding_kernel`.

    Args:
        X: Data of shape ``(n_samples, n_features)``.
        embedding: ``"Hamiltonian"`` or ``"IQP"``.
        t: Evolution time per feature for the Hamiltonian embedding.
        trotter_steps: Number of Trotter steps ``T`` for the Hamiltonian
            embedding.
        seed: Seed for the Haar-random initial states of the Hamiltonian
            embedding. Keep it fixed for all data of one experiment.
        dev_type: PennyLane device used to simulate the circuits.
        scale: The data are multiplied by this before encoding.
        paulis: Which Pauli operators are measured, e.g. ``"XYZ"`` or ``"Z"``.
            Fewer letters mean fewer measurements on a real device.
        subsystem: Number of qubits in each measured group. With ``1`` (Huang
            et al.) only single qubits are measured; ``2`` also measures
            correlations between two qubits, and so on.
        groups: Which groups of qubits, for ``subsystem > 1``: ``"linear"``
            (neighbours), ``"circular"`` (neighbours, closing the ring) or
            ``"full"`` (all).
        backend: Run the circuits of :mod:`qcml.kernels.feature_maps` on this
            backend (a name or a :class:`~qcml.backends.base.Backend`) instead of
            the built-in simulation. The values are the same.

    Returns:
        Array of shape ``(n_samples, n_strings * n_groups)`` with values in
        ``[-1, 1]``, where ``n_strings = (len(paulis) + 1) ** subsystem - 1``.
        With the defaults that is ``(n_samples, 3 * n_qubits)``.

    Raises:
        ValueError: If ``embedding`` or a measurement setting is unknown.
    """
    if not paulis or set(paulis) - set("XYZ") or len(set(paulis)) != len(paulis):
        raise ValueError(f"paulis must be distinct letters from XYZ, got {paulis!r}.")
    if embedding not in _PQK_EMBEDDINGS:
        raise ValueError(
            f"Unknown embedding {embedding!r}. Expected one of {_PQK_EMBEDDINGS}."
        )
    way = _way(X, X, backend, dev_type)
    X = scale * _as_matrix(X, _module(way))
    settings = (embedding, float(t), int(trotter_steps), int(seed))
    measured = (paulis, int(subsystem), groups)
    if way is not None:
        return _pqk_backend_features(way, X, *settings, *measured)
    in_jax = _jax_circuits()
    features_fn = in_jax.pqk_features_fn(X.shape[1], *settings, dev_type, *measured)
    return in_jax.map_in_chunks(features_fn, X)


def default_projected_gamma(features, n_features: int) -> float:
    r"""Bandwidth :math:`\gamma_0 = 1 / (n_\text{features}\,\mathrm{Var}[\phi])`.

    ``Var`` is the variance of all entries of the projected feature vectors of
    a reference data set (normally the training set). This is the default of
    Huang et al. (2021, Appendix L) and Bowles et al. (2024, Eq. C24).
    """
    variance = float(np.var(np.asarray(features)))
    return 1.0 / (n_features * max(variance, 1e-12))


def _squared_distances(F1, F2):
    sq = (F1**2).sum(axis=1)[:, None] + (F2**2).sum(axis=1)[None, :] - 2.0 * F1 @ F2.T
    return sq.clip(0.0)


def _projected_gram(
    X1,
    X2,
    embedding: str = "Hamiltonian",
    t: float = 1.0 / 3,
    trotter_steps: int = 5,
    gamma: float | None = None,
    gamma_factor: float = 1.0,
    seed: int = 42,
    dev_type: str = DEFAULT_DEVICE,
    scale: float = 1.0,
    paulis: str = "XYZ",
    subsystem: int = 1,
    groups: str = "linear",
    backend=None,
):
    module = _module(_way(X1, X2, backend, dev_type))
    X1, X2 = _as_matrix(X1, module), _as_matrix(X2, module)
    kwargs = {
        "backend": backend,
        "scale": scale,
        "paulis": paulis,
        "subsystem": subsystem,
        "groups": groups,
        "embedding": embedding,
        "t": t,
        "trotter_steps": trotter_steps,
        "seed": seed,
        "dev_type": dev_type,
    }
    F1 = projected_quantum_features(X1, **kwargs)
    # The same data is measured once, so that the matrix stays symmetric when
    # the features come from a device's random shots.
    F2 = F1 if _same_data(X1, X2) else projected_quantum_features(X2, **kwargs)
    if gamma is None:
        gamma = default_projected_gamma(F2, X2.shape[1])
    return module.exp(-gamma_factor * gamma * _squared_distances(F1, F2))


@_with_gram_matrix(_projected_gram)
def projected_quantum_kernel(
    x1,
    x2,
    embedding: str = "Hamiltonian",
    t: float = 1.0 / 3,
    trotter_steps: int = 5,
    gamma: float | None = None,
    gamma_factor: float = 1.0,
    seed: int = 42,
    dev_type: str = DEFAULT_DEVICE,
    scale: float = 1.0,
    paulis: str = "XYZ",
    subsystem: int = 1,
    groups: str = "linear",
    backend=None,
):
    r"""Projected quantum kernel (Huang et al., 2021, Eq. 9 and Eq. L6).

    .. math::
        k(x, x') = \exp\!\Big(-\gamma \sum_{k=1}^{n} \sum_{P\in\{X,Y,Z\}}
        \big(\mathrm{tr}[P\rho_k(x)] - \mathrm{tr}[P\rho_k(x')]\big)^2\Big),

    where :math:`\rho_k(x)` is the reduced state of qubit ``k``. This is a
    Gaussian (RBF) kernel on the features of
    :func:`projected_quantum_features`. It equals
    :math:`\exp(-2\gamma\sum_k \lVert\rho_k(x)-\rho_k(x')\rVert_F^2)`.
    With ``subsystem=m`` the sum runs over the reduced states of groups of ``m``
    qubits instead (the factor 2 becomes :math:`2^m`), and with fewer
    ``paulis`` only the chosen measurements enter.

    The bandwidth is ``gamma_factor * gamma``. Huang et al. set ``gamma`` from
    the data, :math:`\gamma_0 = 1/(n_\text{features}\,\mathrm{Var}[\phi])`
    (see :func:`default_projected_gamma`), and scan a factor around it.

    * In ``projected_quantum_kernel.gram_matrix(X1, X2, ...)`` and in
      :func:`qcml.utils.kernel.compute_gram_matrix`, ``gamma=None`` (default)
      means :math:`\gamma_0` computed from the reference set ``X2`` (pass the
      training data as ``X2``, as for a precomputed SVC kernel).
    * A single pair of points carries no information about the data set, so
      the pairwise form needs an explicit ``gamma``.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        embedding: ``"Hamiltonian"`` or ``"IQP"``; see
            :func:`projected_quantum_features`.
        t: Evolution time per feature for the Hamiltonian embedding.
        trotter_steps: Number of Trotter steps for the Hamiltonian embedding.
        gamma: Base bandwidth :math:`\gamma`. Required for the pairwise form.
        gamma_factor: Factor that multiplies ``gamma``.
        seed: Seed for the Haar-random initial states of the Hamiltonian
            embedding.
        dev_type: PennyLane device used to simulate the circuits.
        scale: The data are multiplied by this before encoding.
        paulis: Measured Pauli operators; see
            :func:`projected_quantum_features`.
        subsystem: Number of qubits in each measured group.
        groups: ``"linear"``, ``"circular"`` or ``"full"``.
        backend: Run the circuits of :mod:`qcml.kernels.feature_maps` on this
            backend (a name or a :class:`~qcml.backends.base.Backend`) instead of
            the built-in simulation. The values are the same.

    Returns:
        A scalar in ``(0, 1]``.

    Raises:
        ValueError: If ``gamma`` is not given, or a setting is unknown.
    """
    if gamma is None and np.ndim(x2) < 2:
        raise ValueError(
            "projected_quantum_kernel(x1, x2) needs an explicit gamma. To use the "
            "data-dependent default of Huang et al., compute the whole matrix with "
            "projected_quantum_kernel.gram_matrix(X1, X2) or compute_gram_matrix."
        )
    return pairwise(
        _projected_gram,
        x1,
        x2,
        embedding=embedding,
        t=t,
        trotter_steps=trotter_steps,
        gamma=gamma,
        gamma_factor=gamma_factor,
        seed=seed,
        dev_type=dev_type,
        scale=scale,
        paulis=paulis,
        subsystem=subsystem,
        groups=groups,
        backend=backend,
    )
