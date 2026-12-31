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

r"""Quantum kernels from your own circuit: embedding, ansatz and measurements.

The kernels in :mod:`qcml.kernels.quantum_kernels` use fixed circuits. Here you give
the circuit yourself and get back a kernel with the same fast ``gram_matrix`` path
(every data point is simulated once). The circuit is a
:class:`~qcml.encoding.Encoding`, run on qcml's own simulator, or a function that applies
PennyLane gates.

``fidelity_kernel``
    ``k(x, x') = |<phi(x')|phi(x)>|^2`` for the state ``|phi(x)> = U(x[, params])|0>``
    that **your** circuit prepares. The circuit can contain a trainable ansatz.

``projected_kernel``
    ``k(x, x') = exp(-gamma * sum_o (<o>_x - <o>_x')^2)``, where ``o`` runs over the
    observables **you** choose to measure (Huang et al., 2021: the one-qubit Pauli
    expectation values; by default all of them).

``train_kernel_alignment``
    Adjust the ansatz parameters so that the kernel is aligned with the labels
    (Hubregtsen et al., 2022).

An :class:`~qcml.encoding.Encoding` has no trainable parameters, so
``train_kernel_alignment`` needs a function. A function is ``embedding(x, wires)`` or, with trainable parameters,
``embedding(x, wires, params)``. ``x`` is one data point, ``wires`` the list of qubits
``[0, ..., n_qubits - 1]``. Use ``jax.numpy`` for any maths on ``x`` or ``params``.

Example:
    >>> import numpy as np
    >>> import pennylane as qml
    >>> from qcml.kernels.custom import fidelity_kernel
    >>> def embedding(x, wires):
    ...     qml.AngleEmbedding(x, wires=wires, rotation="Y")
    >>> kernel = fidelity_kernel(embedding)
    >>> X = np.array([[0.1, 0.2], [0.3, 0.4]])
    >>> K = np.asarray(kernel.gram_matrix(X, X))
    >>> bool(np.allclose(np.diag(K), 1.0))
    True
"""

from __future__ import annotations

import hashlib
import inspect
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np

from qcml._extras import needed_for
from qcml.backends import get_backend
from qcml.backends.builtin import word_means
from qcml.circuits import Circuit
from qcml.encoding import Encoding
from qcml.kernels._shapes import pairwise
from qcml.kernels.analysis import classical_shadows, shadow_gram
from qcml.kernels.quantum_kernels import (
    DEFAULT_DEVICE,
    _as_matrix,
    _fidelity_gram,
    _map_both,
    _squared_distances,
    default_projected_gamma,
)
from qcml.noise import NoiseModel

if TYPE_CHECKING:
    import pennylane as qml

__all__ = [
    "fidelity_kernel",
    "noisy_fidelity_kernel",
    "shadow_kernel",
    "projected_kernel",
    "pauli_observables",
    "train_kernel_alignment",
]


def _pennylane():
    """``jax``, ``jax.numpy``, ``pennylane`` and the chunking: only for your own functions."""
    with needed_for("A kernel from a PennyLane function", "pennylane"):
        import jax
        import jax.numpy as jnp
        import pennylane as qml

        from qcml.kernels._quantum_jax import map_in_chunks
    jax.config.update("jax_enable_x64", True)
    return jax, jnp, qml, map_in_chunks


def _check_encoding(encoding: Encoding, n_qubits, params=None) -> None:
    if n_qubits is not None:
        raise ValueError(
            "An Encoding has its own number of qubits: leave n_qubits out."
        )
    if params is not None:
        raise ValueError("An Encoding takes no params.")


def _points(X1, X2) -> tuple[np.ndarray, np.ndarray]:
    X1, X2 = _as_matrix(X1, np), _as_matrix(X2, np)
    if X1.shape[1] != X2.shape[1]:
        raise ValueError("X1 and X2 must have the same number of features.")
    return X1, X2


def _states(encoding: Encoding, X: np.ndarray) -> np.ndarray:
    return encoding._states(X, get_backend("qcml"))


def _encoding_fidelity(encoding: Encoding) -> Callable:
    def gram(X1, X2, params=None):
        _check_encoding(encoding, None, params)
        return encoding.gram_matrix(*_points(X1, X2))

    def kernel(x1, x2, params=None):
        return pairwise(gram, x1, x2, params)

    return _with_gram(kernel, gram)


def _encoding_noisy(encoding: Encoding, errors: tuple) -> Callable:
    single, two, readout = errors
    noise = NoiseModel(depolarizing=single, two_qubit_depolarizing=two, readout=readout)

    def gram(X1, X2, params=None):
        _check_encoding(encoding, None, params)
        X1, X2 = _points(X1, X2)
        backend = get_backend("qcml")
        there = [encoding.circuit(x) for x in X1]
        back = [encoding.circuit(x).inverse() for x in X2]
        symmetric = np.array_equal(X1, X2)
        K = np.zeros((len(X1), len(X2)))
        for i, first in enumerate(there):
            for j in range(i if symmetric else 0, len(X2)):
                circuit = Circuit(first.n_qubits, [*first.gates, *back[j].gates])
                K[i, j] = backend.probabilities(circuit, noise=noise)[0]
                if symmetric:
                    K[j, i] = K[i, j]
        return K

    def kernel(x1, x2, params=None):
        return pairwise(gram, x1, x2, params)

    return _with_gram(kernel, gram)


def _encoding_projected(
    encoding: Encoding, observables, gamma: float | None, gamma_factor: float
) -> Callable:
    def features(X, params=None):
        _check_encoding(encoding, None, params)
        X = _as_matrix(X, np)
        n = encoding.n_qubits(X.shape[1])
        words = observables
        if words is None:
            words = ["I" * q + p + "I" * (n - q - 1) for p in "XYZ" for q in range(n)]
        elif callable(words):
            words = words(n)
        words = list(words)
        if not words or not all(isinstance(w, str) for w in words):
            raise ValueError(
                'With an Encoding, observables are Pauli words such as "XI" or "ZZ".'
            )
        return word_means(_states(encoding, X), words, n)

    def gram(X1, X2, params=None):
        X1, X2 = _points(X1, X2)
        F1, F2 = _map_both(lambda X: features(X, params), X1, X2)
        g = gamma if gamma is not None else default_projected_gamma(F2, X2.shape[1])
        return np.exp(-gamma_factor * g * _squared_distances(F1, F2))

    def kernel(x1, x2, params=None):
        if gamma is None and np.ndim(x2) < 2:
            raise ValueError(
                "The pairwise form needs gamma: a single pair carries no information "
                "about the data. Pass gamma, or use kernel.gram_matrix."
            )
        return pairwise(gram, x1, x2, params)

    kernel.features = features
    return _with_gram(kernel, gram)


def _check_embedding(embedding: Callable) -> bool:
    """Validate the signature; return True if the circuit takes ``params``."""
    if not callable(embedding):
        raise ValueError("embedding must be a function embedding(x, wires[, params]).")
    signature = inspect.signature(embedding)
    for arguments in ((0, [0]), (0, [0], 0)):
        try:
            signature.bind(*arguments)
            return len(arguments) == 3
        except TypeError:
            continue
    raise ValueError(
        "embedding must accept (x, wires) or, for trainable circuits, "
        f"(x, wires, params); its signature is {signature}."
    )


def _check_params(needs_params: bool, params) -> None:
    if needs_params and params is None:
        raise ValueError("This circuit takes trainable parameters: pass params=...")
    if not needs_params and params is not None:
        raise ValueError("This circuit has no params argument, but params were given.")


def _apply(embedding: Callable, x, wires: list[int], params) -> None:
    if params is None:
        embedding(x, wires)
    else:
        embedding(x, wires, params)


def _n_qubits(n_qubits: int | None, n_features: int) -> int:
    n = n_features if n_qubits is None else int(n_qubits)
    if n < 1:
        raise ValueError("n_qubits must be at least 1.")
    return n


def _with_gram(kernel: Callable, gram: Callable) -> Callable:
    kernel.gram_matrix = gram
    return kernel


def _pennylane_states(
    embedding: Callable, n_qubits: int | None, dev_type: str
) -> Callable:
    """``states(X, params)`` of the PennyLane function ``embedding``."""
    jax, jnp, qml, map_in_chunks = _pennylane()
    cache: dict[int, Callable] = {}

    def states_fn(n: int) -> Callable:
        if n not in cache:
            dev = qml.device(dev_type, wires=n)

            @qml.qnode(dev, interface="jax")
            def state(x, params):
                _apply(embedding, x, list(range(n)), params)
                return qml.state()

            cache[n] = jax.jit(jax.vmap(state, in_axes=(0, None)))
        return cache[n]

    def states(X, params):
        fn = states_fn(_n_qubits(n_qubits, X.shape[1]))
        p = None if params is None else jnp.asarray(params, dtype=jnp.float64)
        return map_in_chunks(lambda chunk: fn(chunk, p), jnp.asarray(X))

    return states


def fidelity_kernel(
    embedding: Callable | Encoding,
    n_qubits: int | None = None,
    dev_type: str = DEFAULT_DEVICE,
) -> Callable:
    r"""Build the fidelity kernel of your own circuit.

    .. math::
        k(x, x') = |\langle \phi(x') | \phi(x) \rangle|^2, \qquad
        |\phi(x)\rangle = U(x, \theta)\,|0\ldots 0\rangle .

    It is a valid kernel: symmetric, positive semi-definite, ``k(x, x) = 1`` and values
    in ``[0, 1]``.

    .. warning::
        Trainable gates must come **before** or **between** the data-dependent gates.
        Gates applied after the last data-dependent gate cancel out of the fidelity
        (``|<phi(x')|V†V|phi(x)>|² = |<phi(x')|phi(x)>|²``), so training them changes
        nothing. (For :func:`projected_kernel` they matter only if the measured
        observables are incomplete: a one-qubit gate just permutes the values of X, Y
        and Z on that qubit, which leaves the distance unchanged. With, say, only Z
        measured, the kernel is not invariant under ``V``.)

    Args:
        embedding: ``embedding(x, wires)`` applies your gates for one data point
            ``x``. For a trainable circuit, write ``embedding(x, wires, params)`` and
            give ``params`` when you call the kernel. Or a
            :class:`~qcml.encoding.Encoding`, which needs no PennyLane and takes no
            ``params``, ``n_qubits`` or ``dev_type``.
        n_qubits: Number of qubits. By default one per feature.
        dev_type: PennyLane device (default ``"default.qubit"``).

    Returns:
        A kernel ``k(x1, x2, params=None)`` with the fast path
        ``k.gram_matrix(X1, X2, params=None)``.

    Raises:
        ValueError: If ``embedding`` has the wrong signature.

    Example:
        A trainable circuit: angle embedding followed by a layer of rotations.

        >>> import numpy as np
        >>> import pennylane as qml
        >>> def circuit(x, wires, params):
        ...     qml.AngleEmbedding(x, wires=wires)
        ...     for w in wires:
        ...         qml.RY(params[w], wires=w)
        >>> kernel = fidelity_kernel(circuit)
        >>> X = np.array([[0.1, 0.2], [0.5, 0.6]])
        >>> kernel.gram_matrix(X, X, params=np.array([0.3, 0.7])).shape
        (2, 2)
    """
    if isinstance(embedding, Encoding):
        _check_encoding(embedding, n_qubits)
        return _encoding_fidelity(embedding)
    needs_params = _check_embedding(embedding)
    _, jnp, _, _ = _pennylane()
    states = _pennylane_states(embedding, n_qubits, dev_type)

    def gram(X1, X2, params=None):
        _check_params(needs_params, params)
        X1, X2 = _as_matrix(X1, jnp), _as_matrix(X2, jnp)
        if X1.shape[1] != X2.shape[1]:
            raise ValueError("X1 and X2 must have the same number of features.")
        return _fidelity_gram(*_map_both(lambda X: states(X, params), X1, X2))

    def kernel(x1, x2, params=None):
        return pairwise(gram, x1, x2, params)

    return _with_gram(kernel, gram)


def _gates(operation) -> list:
    """``operation`` as a list of gates: templates and large gates are split."""
    is_template = not type(operation).__module__.startswith("pennylane.ops")
    if (is_template or len(operation.wires) > 2) and operation.has_decomposition:
        return [g for part in operation.decomposition() for g in _gates(part)]
    return [operation]


def noisy_fidelity_kernel(
    embedding: Callable | Encoding,
    n_qubits: int | None = None,
    single_qubit_error: float = 0.0,
    two_qubit_error: float = 0.0,
    readout_error: float = 0.0,
) -> Callable:
    r"""The fidelity kernel of your circuit on a **noisy** simulated device.

    The overlap circuit :math:`U(x)` then :math:`U(x')^\dagger` is simulated
    with a density matrix (PennyLane ``default.mixed``), and the kernel is the
    probability of reading all zeros:

    * after every gate, each qubit it touched gets depolarising noise
      (``qml.DepolarizingChannel``) with the one- or two-qubit error;
    * before reading, each qubit's bit is flipped with ``readout_error``.

    With an :class:`~qcml.encoding.Encoding` the same errors are added by qcml's
    simulator, to its own gates. A ``pauli_rot`` on three or more qubits is one gate
    there, while PennyLane splits it into several that each have errors.

    Every pair of points is one simulation, so this is much slower than
    :func:`fidelity_kernel` and meant for small problems. With noise the result
    is no longer exactly a kernel: ``k(x, x) < 1`` and the matrix may need
    :func:`~qcml.kernels.analysis.nearest_psd`. For a finite number of
    measurements pass the matrix to
    :func:`~qcml.kernels.analysis.sample_kernel`.

    Args:
        embedding: ``embedding(x, wires)`` or ``embedding(x, wires, params)``,
            as for :func:`fidelity_kernel`. PennyLane templates are split into
            their gates.
        n_qubits: Number of qubits. By default one per feature.
        single_qubit_error: Error probability after a one-qubit gate.
        two_qubit_error: Error probability (per qubit) after a two-qubit gate.
        readout_error: Probability of reading a qubit wrongly.

    Returns:
        A kernel ``k(x1, x2, params=None)`` with
        ``k.gram_matrix(X1, X2, params=None)``. If ``X1`` equals ``X2`` each
        pair is simulated once and the matrix is symmetric.

    Raises:
        ValueError: If an error rate is outside ``[0, 1]`` or ``embedding`` has
            the wrong signature.

    Example:
        >>> import numpy as np
        >>> import pennylane as qml
        >>> def circuit(x, wires):
        ...     qml.AngleEmbedding(x, wires=wires, rotation="Y")
        >>> kernel = noisy_fidelity_kernel(circuit, readout_error=0.1)
        >>> round(float(kernel(np.array([0.4]), np.array([0.4]))), 6)
        0.9
    """
    errors = (single_qubit_error, two_qubit_error, readout_error)
    if not all(0 <= e <= 1 for e in errors):
        raise ValueError(f"Error probabilities must be between 0 and 1, got {errors}.")
    if isinstance(embedding, Encoding):
        _check_encoding(embedding, n_qubits)
        return _encoding_noisy(embedding, errors)
    needs_params = _check_embedding(embedding)
    jax, jnp, qml, map_in_chunks = _pennylane()
    cache: dict[int, Callable] = {}

    def probability_fn(n: int) -> Callable:
        if n not in cache:
            wires = list(range(n))
            dev = qml.device("default.mixed", wires=n)

            def gates(x, params):
                with qml.queuing.QueuingManager.stop_recording():
                    tape = qml.tape.make_qscript(_apply)(embedding, x, wires, params)
                    return [g for op in tape.operations for g in _gates(op)]

            def run(gate):
                qml.apply(gate)
                error = two_qubit_error if len(gate.wires) > 1 else single_qubit_error
                if error:
                    for w in gate.wires:
                        qml.DepolarizingChannel(error, wires=w)

            @qml.qnode(dev, interface="jax")
            def overlap(x1, x2, params):
                for gate in gates(x1, params):
                    run(gate)
                for gate in reversed(gates(x2, params)):
                    with qml.queuing.QueuingManager.stop_recording():
                        inverse = qml.adjoint(gate, lazy=False)
                    run(inverse)
                if readout_error:
                    for w in wires:
                        qml.BitFlip(readout_error, wires=w)
                return qml.probs(wires=wires)

            cache[n] = jax.jit(
                jax.vmap(lambda a, b, p: overlap(a, b, p)[0], in_axes=(0, 0, None))
            )
        return cache[n]

    def gram(X1, X2, params=None):
        _check_params(needs_params, params)
        X1, X2 = _as_matrix(X1, jnp), _as_matrix(X2, jnp)
        if X1.shape[1] != X2.shape[1]:
            raise ValueError("X1 and X2 must have the same number of features.")
        d = X1.shape[1]
        fn = probability_fn(_n_qubits(n_qubits, d))
        p = None if params is None else jnp.asarray(params, dtype=jnp.float64)
        symmetric = X1.shape == X2.shape and bool(jnp.array_equal(X1, X2))
        if symmetric:
            rows, cols = np.triu_indices(len(X1))
        else:
            rows, cols = (i.ravel() for i in np.indices((len(X1), len(X2))))
        pairs = jnp.concatenate([X1[rows], X2[cols]], axis=1)
        values = map_in_chunks(lambda c: fn(c[:, :d], c[:, d:], p), pairs)
        K = jnp.zeros((len(X1), len(X2))).at[rows, cols].set(values)
        if symmetric:
            K = K.at[cols, rows].set(values)
        return K

    def kernel(x1, x2, params=None):
        return pairwise(gram, x1, x2, params)

    return _with_gram(kernel, gram)


def shadow_kernel(
    embedding: Callable | Encoding,
    shots: int = 200,
    gamma: float = 1.0,
    tau: float = 1.0,
    seed: int = 0,
    n_qubits: int | None = None,
    dev_type: str = DEFAULT_DEVICE,
    exclude_self_pairs: bool = False,
) -> Callable:
    r"""The shadow kernel of your circuit's states, with simulated measurements.

    Each data point is turned into a state by ``embedding``, the state is
    measured ``shots`` times in random bases
    (:func:`~qcml.kernels.analysis.classical_shadows`), and the records are
    compared with :func:`~qcml.kernels.analysis.shadow_gram`. The kernel is
    random because the measurements are, but seeded: a point always gets the
    same measurements, so train and test values agree.

    For states you measured yourself, call ``shadow_gram`` directly.

    Args:
        embedding: ``embedding(x, wires)`` or ``embedding(x, wires, params)``,
            as for :func:`fidelity_kernel`.
        shots: Measurements per data point.
        gamma: See ``shadow_gram``.
        tau: See ``shadow_gram``.
        seed: Seed of the random measurements.
        n_qubits: Number of qubits. By default one per feature.
        dev_type: PennyLane device used to simulate the states.
        exclude_self_pairs: See ``shadow_gram``.

    Returns:
        A kernel ``k(x1, x2, params=None)`` with
        ``k.gram_matrix(X1, X2, params=None)``.

    Raises:
        ValueError: If ``embedding`` has the wrong signature.

    Example:
        >>> import numpy as np
        >>> import pennylane as qml
        >>> def circuit(x, wires):
        ...     qml.AngleEmbedding(x, wires=wires)
        >>> kernel = shadow_kernel(circuit, shots=100)
        >>> round(float(kernel(np.array([0.3, 0.4]), np.array([0.3, 0.4]))), 6)
        1.0
    """
    if isinstance(embedding, Encoding):
        _check_encoding(embedding, n_qubits)
        needs_params = False

        def states(X, params):
            return _states(embedding, X)

    else:
        needs_params = _check_embedding(embedding)
        states = _pennylane_states(embedding, n_qubits, dev_type)

    def shadows(X, params):
        found = states(X, params)
        seeds = [
            [seed, *np.frombuffer(hashlib.sha256(row.tobytes()).digest(), "<u4")]
            for row in X
        ]
        return classical_shadows(found, shots, seeds)

    def gram(X1, X2, params=None):
        _check_params(needs_params, params)
        X1, X2 = _points(X1, X2)
        S1 = shadows(X1, params)
        S2 = S1 if np.array_equal(X1, X2) else shadows(X2, params)
        return shadow_gram(S1, S2, gamma, tau, exclude_self_pairs=exclude_self_pairs)

    def kernel(x1, x2, params=None):
        return pairwise(gram, x1, x2, params)

    return _with_gram(kernel, gram)


def pauli_observables(
    n_qubits: int, paulis: str = "XYZ", pairs: bool = False
) -> list[qml.operation.Operator]:
    """Pauli observables to measure, for :func:`projected_kernel`.

    Args:
        n_qubits: Number of qubits.
        paulis: Which one-qubit Paulis, any of ``"X"``, ``"Y"``, ``"Z"``. The order is
            all qubits for the first letter, then all qubits for the second, ...
            (the order of :func:`qcml.kernels.projected_quantum_features`).
        pairs: Also add the two-qubit correlators ``P_i P_{i+1}`` of neighbouring
            qubits, for each letter ``P`` (these go beyond the one-qubit reduced
            states).

    Returns:
        A list of PennyLane observables.

    Raises:
        ValueError: If ``paulis`` has a letter other than X, Y, Z.
    """
    with needed_for("qcml.kernels.pauli_observables", "pennylane"):
        import pennylane as qml
    table = {"X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ}
    if not paulis or any(p not in table for p in paulis):
        raise ValueError(f"paulis must use the letters X, Y and Z, got {paulis!r}.")
    observables = [table[p](q) for p in paulis for q in range(n_qubits)]
    if pairs:
        observables += [
            table[p](q) @ table[p](q + 1) for p in paulis for q in range(n_qubits - 1)
        ]
    return observables


def projected_kernel(
    embedding: Callable | Encoding,
    observables: Sequence | Callable | None = None,
    n_qubits: int | None = None,
    gamma: float | None = None,
    gamma_factor: float = 1.0,
    dev_type: str = DEFAULT_DEVICE,
) -> Callable:
    r"""Build a projected kernel from your own circuit and your own measurements.

    .. math::
        k(x, x') = \exp\Big(-\gamma \sum_{o}
        \big(\langle o\rangle_{x} - \langle o\rangle_{x'}\big)^2\Big),

    where :math:`\langle o\rangle_x` is the expectation value of the observable ``o``
    in the state your circuit prepares for ``x``. With the default observables (all
    one-qubit ``X``, ``Y``, ``Z``) this is the projected quantum kernel of Huang et al.
    (2021). The bandwidth is ``gamma_factor * gamma``; by default
    ``gamma = 1 / (n_features * Var[features])`` of the second data set, as in
    :func:`qcml.kernels.projected_quantum_kernel`.

    Args:
        embedding: ``embedding(x, wires)`` (or ``embedding(x, wires, params)``).
        observables: A list of PennyLane observables (see :func:`pauli_observables`),
            or a function ``n_qubits -> list``. Default: all one-qubit X, Y, Z. With an
            :class:`~qcml.encoding.Encoding`, Pauli words such as ``"XI"`` or ``"ZZ"``.
        n_qubits: Number of qubits. By default one per feature.
        gamma: Base bandwidth. ``None`` means the data-dependent default above, which
            needs a data set: the pairwise form ``k(x1, x2)`` then needs ``gamma``.
        gamma_factor: Factor that multiplies ``gamma``.
        dev_type: PennyLane device.

    Returns:
        A kernel ``k(x1, x2, params=None)`` with ``k.gram_matrix(X1, X2, params=None)``
        and ``k.features(X, params=None)``, the measured values of every data point.

    Raises:
        ValueError: If ``embedding`` has the wrong signature or no observable is given.
    """
    if isinstance(embedding, Encoding):
        _check_encoding(embedding, n_qubits)
        return _encoding_projected(embedding, observables, gamma, gamma_factor)
    needs_params = _check_embedding(embedding)
    jax, jnp, qml, map_in_chunks = _pennylane()
    cache: dict[int, Callable] = {}

    def features_fn(n: int) -> Callable:
        if n not in cache:
            ops = observables
            if ops is None:
                ops = pauli_observables(n)
            elif callable(ops):
                ops = ops(n)
            ops = list(ops)
            if not ops:
                raise ValueError("At least one observable is needed.")
            dev = qml.device(dev_type, wires=n)

            @qml.qnode(dev, interface="jax")
            def circuit(x, params):
                _apply(embedding, x, list(range(n)), params)
                return [qml.expval(op) for op in ops]

            def stacked(x, params):
                return jnp.stack(circuit(x, params))

            cache[n] = jax.jit(jax.vmap(stacked, in_axes=(0, None)))
        return cache[n]

    def features(X, params=None):
        _check_params(needs_params, params)
        X = _as_matrix(X, jnp)
        fn = features_fn(_n_qubits(n_qubits, X.shape[1]))
        p = None if params is None else jnp.asarray(params, dtype=jnp.float64)
        return map_in_chunks(lambda chunk: fn(chunk, p), X)

    def gram(X1, X2, params=None):
        X1, X2 = _as_matrix(X1, jnp), _as_matrix(X2, jnp)
        if X1.shape[1] != X2.shape[1]:
            raise ValueError("X1 and X2 must have the same number of features.")
        F1, F2 = _map_both(lambda X: features(X, params), X1, X2)
        g = gamma if gamma is not None else default_projected_gamma(F2, X2.shape[1])
        return jnp.exp(-gamma_factor * g * _squared_distances(F1, F2))

    def kernel(x1, x2, params=None):
        if gamma is None and np.ndim(x2) < 2:
            raise ValueError(
                "The pairwise form needs gamma: a single pair carries no information "
                "about the data. Pass gamma, or use kernel.gram_matrix."
            )
        return pairwise(gram, x1, x2, params)

    kernel.features = features
    return _with_gram(kernel, gram)


def _alignment(K, y, centered: bool):
    """Differentiable kernel-target alignment (the NumPy version is in analysis.py)."""
    import jax.numpy as jnp

    if centered:
        n = K.shape[0]
        H = jnp.eye(n) - 1.0 / n
        K, y = H @ K @ H, H @ y
    return y @ K @ y / (jnp.linalg.norm(K) * (y @ y))


def train_kernel_alignment(
    kernel: Callable,
    X,
    y,
    params,
    steps: int = 100,
    learning_rate: float = 0.1,
    centered: bool = True,
    optimizer=None,
):
    r"""Train the ansatz parameters of a kernel to align it with the labels.

    Maximises the kernel-target alignment
    :math:`A = \langle K, yy^\top\rangle_F / (\lVert K\rVert_F \lVert y\rVert^2)`
    (Cristianini et al., 2001; Hubregtsen et al., 2022) on the training data, by
    gradient ascent (Adam from ``optax`` by default). The gradient comes from JAX
    through the simulation, so it is exact. The cost per step is one simulation of every
    training point, so keep ``len(X)`` moderate.

    Args:
        kernel: A kernel from :func:`fidelity_kernel` or :func:`projected_kernel` whose
            circuit takes ``params``.
        X: Training features, shape ``(n_samples, n_features)``.
        y: Training labels (two classes, ``-1`` and ``1`` or any two values).
        params: Starting parameters (any array shape your circuit expects).
        steps: Number of optimisation steps.
        learning_rate: Step size of the default Adam optimiser.
        centered: Use the centred alignment (robust against unbalanced classes).
        optimizer: Any ``optax`` optimiser; overrides ``learning_rate``.

    Returns:
        ``(params, history)``: the trained parameters and the alignment after each step
        (before the update), as a list of floats. Using ``params`` in the kernel gives
        at least the starting alignment if the history is increasing.

    Raises:
        ValueError: If there are not exactly two classes, ``steps < 0``, or ``kernel``
            has no ``gram_matrix``.
    """
    jax, jnp, _, _ = _pennylane()
    import optax

    if not hasattr(kernel, "gram_matrix"):
        raise ValueError(
            "kernel needs a gram_matrix: build it with fidelity_kernel or projected_kernel."
        )
    if steps < 0:
        raise ValueError("steps must be >= 0.")
    X = _as_matrix(X, jnp)
    y = np.asarray(y).ravel()
    classes = np.unique(y)
    if len(classes) != 2 or len(y) != len(X):
        raise ValueError("y must have one label per row of X and exactly two classes.")
    target = jnp.asarray(np.where(y == classes[1], 1.0, -1.0))
    params = jnp.asarray(params, dtype=jnp.float64)

    def loss(p):
        return -_alignment(kernel.gram_matrix(X, X, params=p), target, centered)

    optimizer = optimizer or optax.adam(learning_rate)
    state = optimizer.init(params)
    value_and_grad = jax.value_and_grad(loss)
    history = []
    for _ in range(steps):
        value, grad = value_and_grad(params)
        history.append(float(-value))
        updates, state = optimizer.update(grad, state, params)
        params = optax.apply_updates(params, updates)
    return params, history
