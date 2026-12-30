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

"""The quantum kernels' circuits for JAX, which can compile and differentiate them.

Loaded by :mod:`qcml.kernels.quantum_kernels` when the data are JAX arrays, or when
PennyLane is asked for. Settings are checked there. The functions ``..._states_fn``
return a compiled function from a table of data points to their states.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pennylane as qml

from qcml.kernels.feature_maps import haar_random_rotation_angles, pqk_observables

jax.config.update("jax_enable_x64", True)

_CHUNK_SIZE = 128
"""Number of data points simulated together. Inputs are padded to a multiple of
this size, so a compiled simulation is reused for data sets of any size."""


def map_in_chunks(fn: Callable, X: jnp.ndarray) -> jnp.ndarray:
    """Apply a vectorised ``fn`` to the rows of ``X`` in fixed-size chunks.

    Padding the last chunk keeps the input shape constant, so ``fn`` is compiled
    once and memory use stays bounded for large data sets.
    """
    n = X.shape[0]
    if n <= _CHUNK_SIZE:
        size = max(1, int(2 ** np.ceil(np.log2(max(n, 1)))))
        padded = jnp.pad(X, ((0, size - n), (0, 0)))
        return fn(padded)[:n]
    n_pad = (-n) % _CHUNK_SIZE
    padded = jnp.pad(X, ((0, n_pad), (0, 0)))
    chunks = [fn(padded[i : i + _CHUNK_SIZE]) for i in range(0, n + n_pad, _CHUNK_SIZE)]
    return jnp.concatenate(chunks)[:n]


def product_fidelity_gram(states1: jnp.ndarray, states2: jnp.ndarray) -> jnp.ndarray:
    """Fidelity of product states given per qubit, shape ``(n, n_qubits, 2)``.

    The overlap of two product states is the product of the single-qubit
    overlaps, so the full ``2**n_qubits`` state vector is never built.
    """
    overlaps = jnp.einsum("iqa,jqa->ijq", states1, states2.conj())
    return jnp.prod(jnp.abs(overlaps) ** 2, axis=-1)


def _rx(theta):
    c, s = jnp.cos(theta / 2), jnp.sin(theta / 2)
    return jnp.array([[c, -1j * s], [-1j * s, c]])


def _ry(theta):
    c, s = jnp.cos(theta / 2), jnp.sin(theta / 2)
    return jnp.array([[c, -s], [s, c]], dtype=jnp.complex128)


def _rz(theta):
    return jnp.array(
        [[jnp.exp(-0.5j * theta), 0.0], [0.0, jnp.exp(0.5j * theta)]],
        dtype=jnp.complex128,
    )


@functools.lru_cache(maxsize=32)
def separable_states_fn(encoding_layers: int) -> Callable:
    ket0 = jnp.array([1.0, 0.0], dtype=jnp.complex128)
    rx = _rx(jnp.pi / 4)

    def qubit_state(x):
        state = ket0
        for _ in range(encoding_layers):
            state = _ry(x) @ (rx @ state)
        return state

    # (n_samples, n_features) -> (n_samples, n_features, 2)
    return jax.jit(jax.vmap(jax.vmap(qubit_state)))


_ROTATIONS = {"X": _rx, "Y": _ry, "Z": _rz}


@functools.lru_cache(maxsize=8)
def angle_states_fn(rotation: str) -> Callable:
    gate = _ROTATIONS[rotation]
    ket0 = jnp.array([1.0, 0.0], dtype=jnp.complex128)
    return jax.jit(jax.vmap(jax.vmap(lambda x: gate(x) @ ket0)))


def _havlicek_layer(x, wires):
    r"""One layer :math:`U_\Phi(x) H^{\otimes n}` of Havlíček et al. (2019), Eq. 26.

    :math:`U_\Phi(x) = \exp\big(i[\sum_i x_i Z_i
    + \sum_{i<j} (\pi - x_i)(\pi - x_j) Z_i Z_j]\big)`. Since
    ``RZ(a) = exp(-i a Z / 2)`` and ``IsingZZ(a) = exp(-i a ZZ / 2)``, the angles
    are ``-2`` times the coefficients.
    """
    for w in wires:
        qml.Hadamard(wires=w)
    for i, w in enumerate(wires):
        qml.RZ(-2.0 * x[i], wires=w)
    for i in range(len(wires)):
        for j in range(i + 1, len(wires)):
            phi = (jnp.pi - x[i]) * (jnp.pi - x[j])
            qml.IsingZZ(-2.0 * phi, wires=[wires[i], wires[j]])


@functools.lru_cache(maxsize=32)
def iqp_states_fn(
    n_qubits: int, repeats: int, feature_map: str, dev_type: str
) -> Callable:
    wires = list(range(n_qubits))
    dev = qml.device(dev_type, wires=n_qubits)

    @qml.qnode(dev, interface="jax")
    def state(x):
        if feature_map == "pennylane":
            qml.IQPEmbedding(x, wires=wires, n_repeats=repeats)
        else:
            for _ in range(repeats):
                _havlicek_layer(x, wires)
        return qml.state()

    return jax.jit(jax.vmap(state))


def _pauli_action(n_qubits: int, group: tuple, pauli: str):
    """``(source, phase)`` with ``(P psi)[i] = phase[i] * psi[source[i]]``.

    ``pauli`` is read from right to left, as in Qiskit: its last letter acts on
    ``group[0]``. Qubit 0 is the most significant bit of the index.
    """
    index = np.arange(2**n_qubits)
    flip = 0
    phase = np.ones(2**n_qubits, dtype=np.complex128)
    for qubit, letter in zip(group, reversed(pauli), strict=True):
        shift = n_qubits - 1 - qubit
        sign = 1 - 2 * ((index >> shift) & 1)  # +1 for bit 0, -1 for bit 1
        if letter in "XY":
            flip |= 1 << shift
        if letter == "Z":
            phase *= sign
        elif letter == "Y":
            phase *= -1j * sign  # <b|Y|1-b> is -i for b = 0 and +i for b = 1
    return jnp.asarray(index ^ flip), jnp.asarray(phase)


def _one_qubit(state, gate, qubit: int, n_qubits: int):
    """Apply a 2x2 ``gate`` to one qubit of a state vector."""
    state = state.reshape(2**qubit, 2, -1)
    return jnp.einsum("ab,ibj->iaj", gate, state).reshape(2**n_qubits)


def _hadamard_layer(state, n_qubits: int):
    """A Hadamard gate on every qubit of a state vector."""
    for qubit in range(n_qubits):
        halves = state.reshape(2**qubit, 2, -1)
        a, b = halves[:, 0], halves[:, 1]
        state = jnp.stack([a + b, a - b], axis=1).reshape(2**n_qubits)
    return state / 2 ** (n_qubits / 2)


def _pauli_angle(x, group: tuple):
    """The angle of one Pauli string: ``x_i``, or the product of ``pi - x_i``."""
    if len(group) == 1:
        return x[group[0]]
    return jnp.prod(jnp.pi - x[np.array(group)])


def _bit_signs(n_bits: int) -> np.ndarray:
    """``(-1)^b`` of every bit ``b`` of every index, shape ``(2**n_bits, n_bits)``."""
    index = np.arange(2**n_bits)[:, None]
    return 1.0 - 2.0 * ((index >> np.arange(n_bits)[::-1]) & 1)


def _diagonal_states_fn(n_qubits: int, groups: list[tuple], repeats: int) -> Callable:
    r""":func:`pauli_states_fn` for the strings Z and ZZ.

    These gates are diagonal and commute, so a layer multiplies the amplitude of
    each bit string by :math:`e^{-i\theta}` with
    :math:`\theta = \sum_i h_i s_i + \sum_{ij} J_{ij} s_i s_j`, where
    :math:`s_i = \pm 1` is the sign of bit ``i``. The bits are split into a left
    and a right half, so that the pairs across the halves are one matrix product.
    ``theta`` is the same in every layer and is computed once.
    """
    half = n_qubits // 2
    left, right = _bit_signs(half), _bit_signs(n_qubits - half)
    # how often each string occurs: Z on qubit i, ZZ on qubits i < j
    n_fields, n_pairs = np.zeros(n_qubits), np.zeros((n_qubits, n_qubits))
    for group in groups:
        if len(group) == 1:
            n_fields[group[0]] += 1
        else:
            n_pairs[min(group), max(group)] += 1

    def inside(signs, h, J):
        return signs @ h + jnp.sum((signs @ J) * signs, axis=1)

    def state(x):
        shifted = jnp.pi - x
        h = x * n_fields
        J = shifted[:, None] * shifted[None, :] * n_pairs
        theta = (
            inside(left, h[:half], J[:half, :half])[:, None]
            + inside(right, h[half:], J[half:, half:])[None, :]
            + left @ J[:half, half:] @ right.T
        )
        layer = jnp.exp(-1j * theta.reshape(-1))
        psi = jnp.zeros(2**n_qubits, dtype=jnp.complex128).at[0].set(1.0)
        for _ in range(repeats):
            psi = layer * _hadamard_layer(psi, n_qubits)
        return psi

    return jax.jit(jax.vmap(state))


@functools.lru_cache(maxsize=32)
def pauli_states_fn(n_qubits: int, strings: tuple, repeats: int) -> Callable:
    """``strings`` are ``(qubit group, Pauli word)`` pairs."""
    if {pauli for _, pauli in strings} <= {"Z", "ZZ"}:
        return _diagonal_states_fn(n_qubits, [group for group, _ in strings], repeats)
    terms = [(group, _pauli_action(n_qubits, group, pauli)) for group, pauli in strings]

    def state(x):
        psi = jnp.zeros(2**n_qubits, dtype=jnp.complex128).at[0].set(1.0)
        for _ in range(repeats):
            psi = _hadamard_layer(psi, n_qubits)
            for group, (source, phase) in terms:
                angle = _pauli_angle(x, group)
                # exp(-i angle P) = cos(angle) - i sin(angle) P, since P^2 = 1
                psi = jnp.cos(angle) * psi - 1j * jnp.sin(angle) * phase * psi[source]
        return psi

    return jax.jit(jax.vmap(state))


@functools.lru_cache(maxsize=32)
def hardware_efficient_states_fn(
    n_qubits: int, layers: int, rotations: tuple, entangler: str, pairs: tuple
) -> Callable:
    index = np.arange(2**n_qubits)
    gates = []
    for control, target in pairs:
        c = (index >> (n_qubits - 1 - control)) & 1
        t = 1 << (n_qubits - 1 - target)
        if entangler == "CNOT":
            gates.append(jnp.asarray(index ^ (c * t)))
        else:
            gates.append(jnp.asarray(1 - 2 * (c & ((index & t) > 0))))

    def state(x):
        psi = jnp.zeros(2**n_qubits, dtype=jnp.complex128).at[0].set(1.0)
        for _ in range(layers):
            for qubit in range(n_qubits):
                for axis in rotations:
                    gate = _ROTATIONS[axis](x[qubit])
                    psi = _one_qubit(psi, gate, qubit, n_qubits)
            for gate in gates:
                psi = psi[gate] if entangler == "CNOT" else gate * psi
        return psi

    return jax.jit(jax.vmap(state))


@functools.lru_cache(maxsize=32)
def covariant_states_fn(n_qubits: int, edges: tuple, fiducial_angle: float):
    index = np.arange(2**n_qubits)
    bits = [(index >> (n_qubits - 1 - q)) & 1 for q in range(n_qubits)]
    cz = np.ones(2**n_qubits)
    for a, b in edges:
        cz = cz * (1 - 2 * (bits[a] & bits[b]))
    fiducial = jnp.zeros(2**n_qubits, dtype=jnp.complex128).at[0].set(1.0)
    for q in range(n_qubits):
        fiducial = _one_qubit(fiducial, _ry(fiducial_angle), q, n_qubits)
    fiducial = jnp.asarray(cz) * fiducial

    def state(x):
        psi = fiducial
        for q in range(n_qubits):
            # D = RX(x_2q) RZ(x_2q+1): the RZ acts first
            psi = _one_qubit(psi, _rz(x[2 * q + 1]), q, n_qubits)
            psi = _one_qubit(psi, _rx(x[2 * q]), q, n_qubits)
        return psi

    return jax.jit(jax.vmap(state))


@functools.lru_cache(maxsize=64)
def pqk_features_fn(
    n_features: int,
    embedding: str,
    t: float,
    trotter_steps: int,
    seed: int,
    dev_type: str,
    paulis: str = "XYZ",
    subsystem: int = 1,
    groups: str = "linear",
) -> Callable:
    if embedding == "IQP":
        n_qubits = n_features

        def embed(x):
            qml.IQPEmbedding(x, wires=range(n_qubits), n_repeats=2)

    else:
        n_qubits = n_features + 1
        angles = haar_random_rotation_angles(n_qubits, seed)
        # exp(-i tau/T x_j P P) == IsingPP(2 tau/T x_j), with total time
        # tau = t * n_features (Huang et al. use t = 1/3, i.e. tau = n/3).
        step = 2.0 * t * n_features / trotter_steps

        def embed(x):
            for q in range(n_qubits):
                qml.Rot(*angles[q], wires=q)
            for _ in range(trotter_steps):
                for j in range(n_features):
                    qml.IsingXX(step * x[j], wires=[j, j + 1])
                    qml.IsingYY(step * x[j], wires=[j, j + 1])
                    qml.IsingZZ(step * x[j], wires=[j, j + 1])

    observables = pqk_observables(n_qubits, paulis, subsystem, groups)
    gates = {"X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ}
    dev = qml.device(dev_type, wires=n_qubits)

    def observable(factors):
        operators = [gates[letter](q) for letter, q in factors]
        return operators[0] if len(operators) == 1 else qml.prod(*operators)

    @qml.qnode(dev, interface="jax")
    def circuit(x):
        embed(x)
        return [qml.expval(observable(factors)) for factors in observables]

    return jax.jit(jax.vmap(lambda x: jnp.stack(circuit(x))))


def circuit_states(circuit_of: Callable, X, dev_type: str) -> np.ndarray:
    """The states of ``circuit_of(x)`` for every row, from a PennyLane device."""
    from qcml.backends.pennylane import _apply

    n = circuit_of(X[0]).n_qubits

    @qml.qnode(qml.device(dev_type, wires=n))
    def state(x):
        for gate in circuit_of(x).gates:
            _apply(*gate)
        return qml.state()

    return np.stack([np.asarray(state(x)) for x in np.asarray(X)])
