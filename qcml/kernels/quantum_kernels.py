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

"""Pairwise quantum kernels built with PennyLane and JAX.

Every function takes two feature vectors ``x1`` and ``x2`` of shape
``(n_features,)`` and returns a scalar, so they can be used directly with
:func:`qcml.utils.kernel.compute_gram_matrix` or inside the benchmark grids.

The *fidelity* kernels (:func:`iqp_embedding_kernel`,
:func:`angle_embedding_kernel` and :func:`amplitude_embedding_kernel`) return
the overlap ``|<phi(x2)|phi(x1)>|^2``, measured as the probability of reading
the all-zeros bit string after applying ``U(x1)`` followed by ``U(x2)^dagger``.
This value is always in ``[0, 1]`` and equals ``1`` when ``x1 == x2``.
"""

from __future__ import annotations

import logging
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pennylane as qml

logger = logging.getLogger(__name__)
jax.config.update("jax_enable_x64", True)

DEFAULT_DEVICE = "default.qubit"
"""PennyLane device used when ``dev_type`` is not given."""


def _qnode_kwargs(qnode_kwargs: dict[str, Any] | None) -> dict[str, Any]:
    """Return the QNode options, defaulting to the JAX interface."""
    return {"interface": "jax"} if qnode_kwargs is None else dict(qnode_kwargs)


def _maybe_jit(fn, jit: bool):
    return jax.jit(fn) if jit else fn


def separable_kernel(
    x1,
    x2,
    encoding_layers: int = 1,
    jit: bool = False,
    dev_type: str = DEFAULT_DEVICE,
    qnode_kwargs: dict[str, Any] | None = None,
):
    """Product kernel where every feature is encoded on its own qubit.

    For each feature ``i`` a single-qubit circuit encodes ``x1[i]`` and then
    un-encodes ``x2[i]``. The kernel is the product over features of the
    probability of measuring ``|0>``. This is the kernel used by
    :class:`qcml.models.SeparableKernelClassifier`.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        encoding_layers: Number of times the encoding block is repeated.
        jit: Whether to JIT-compile the circuit with JAX.
        dev_type: PennyLane device name.
        qnode_kwargs: Extra keyword arguments for :func:`pennylane.qnode`.

    Returns:
        A scalar in ``[0, 1]``.
    """
    n_features = x1.shape[0]
    projector = np.array([[1.0, 0.0], [0.0, 0.0]])
    dev = qml.device(dev_type, wires=1)

    @qml.qnode(dev, **_qnode_kwargs(qnode_kwargs))
    def qubit_circuit(x):
        for _ in range(encoding_layers):
            qml.RX(-np.pi / 4, wires=0)
            qml.RY(-x[0], wires=0)
        for _ in range(encoding_layers):
            qml.RY(x[1], wires=0)
            qml.RX(np.pi / 4, wires=0)
        return qml.expval(qml.Hermitian(projector, wires=0))

    def full_circuit(z):
        probs = [
            qubit_circuit(jnp.array([z[i], z[i + n_features]]))
            for i in range(n_features)
        ]
        return jnp.prod(jnp.array(probs))

    return _maybe_jit(full_circuit, jit)(jnp.concatenate((x1, x2)))


def projected_quantum_kernel(
    x1,
    x2,
    embedding: str = "Hamiltonian",
    t: float = 1.0 / 3,
    trotter_steps: int = 5,
    gamma_factor: float = 1.0,
    seed: int = 42,
    jit: bool = False,
    dev_type: str = DEFAULT_DEVICE,
    qnode_kwargs: dict[str, Any] | None = None,
):
    """Projected quantum kernel (Huang et al., 2021).

    Both inputs are embedded in a quantum state, every qubit is "projected" to
    its single-qubit Pauli expectation values ``<X_i>, <Y_i>, <Z_i>``, and a
    Gaussian kernel is applied to those classical vectors.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        embedding: ``"Hamiltonian"`` (Trotterised Heisenberg evolution) or
            ``"IQP"``.
        t: Total evolution time for the Hamiltonian embedding.
        trotter_steps: Number of Trotter steps for the Hamiltonian embedding.
        gamma_factor: Multiplier for the Gaussian bandwidth.
        seed: Seed for the random single-qubit rotations that prepare the
            initial state of the Hamiltonian embedding. The same seed must be
            used for every pair of a Gram matrix, otherwise the kernel is not
            symmetric.
        jit: Whether to JIT-compile the circuit with JAX.
        dev_type: PennyLane device name.
        qnode_kwargs: Extra keyword arguments for :func:`pennylane.qnode`.

    Returns:
        A scalar in ``(0, 1]``.

    Note:
        The bandwidth is ``gamma_factor / (n_features * var)``, where ``var`` is
        the variance of the projected features of *this pair* of points. This
        keeps the function symmetric and self-contained. For a bandwidth based
        on the variance of the whole dataset (as in the original paper) use
        :class:`qcml.models.ProjectedQuantumKernel`.
    """
    n_features = x1.shape[0]

    if embedding == "IQP":
        n_qubits = n_features

        def embedding_fn(x):
            qml.IQPEmbedding(x, wires=range(n_qubits), n_repeats=2)

    elif embedding == "Hamiltonian":
        n_qubits = n_features + 1
        rng = np.random.default_rng(seed)
        rotation_angles = rng.uniform(size=(n_qubits, 3)) * 2 * np.pi
        evol_time = t / trotter_steps * (n_qubits - 1)

        def embedding_fn(x):
            for i in range(n_qubits):
                qml.Rot(*rotation_angles[i], wires=i)
            for _ in range(trotter_steps):
                for j in range(n_qubits - 1):
                    qml.IsingXX(x[j] * evol_time, wires=[j, j + 1])
                    qml.IsingYY(x[j] * evol_time, wires=[j, j + 1])
                    qml.IsingZZ(x[j] * evol_time, wires=[j, j + 1])

    else:
        raise ValueError(
            f"Unknown embedding {embedding!r}. Expected 'Hamiltonian' or 'IQP'."
        )

    dev = qml.device(dev_type, wires=n_qubits)

    @qml.qnode(dev, **_qnode_kwargs(qnode_kwargs))
    def circuit(x):
        embedding_fn(x)
        return (
            [qml.expval(qml.PauliX(wires=i)) for i in range(n_qubits)]
            + [qml.expval(qml.PauliY(wires=i)) for i in range(n_qubits)]
            + [qml.expval(qml.PauliZ(wires=i)) for i in range(n_qubits)]
        )

    circuit = _maybe_jit(circuit, jit)
    expvals_x1 = jnp.array(circuit(x1))
    expvals_x2 = jnp.array(circuit(x2))

    diff_squared_sum = jnp.sum((expvals_x1 - expvals_x2) ** 2)
    variance = jnp.var(jnp.concatenate((expvals_x1, expvals_x2)))
    gamma = gamma_factor / (n_features * jnp.maximum(variance, 1e-12))
    return jnp.exp(-gamma * diff_squared_sum)


def iqp_embedding_kernel(
    x1,
    x2,
    repeats: int = 1,
    jit: bool = False,
    dev_type: str = DEFAULT_DEVICE,
    qnode_kwargs: dict[str, Any] | None = None,
):
    """Fidelity kernel with an IQP feature map (Havlíček et al., 2019).

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        repeats: Number of times the IQP block is repeated.
        jit: Whether to JIT-compile the circuit with JAX.
        dev_type: PennyLane device name.
        qnode_kwargs: Extra keyword arguments for :func:`pennylane.qnode`.

    Returns:
        ``|<phi(x2)|phi(x1)>|^2``, a scalar in ``[0, 1]``.
    """
    n_qubits = x1.shape[0]
    wires = range(n_qubits)
    dev = qml.device(dev_type, wires=n_qubits)

    @qml.qnode(dev, **_qnode_kwargs(qnode_kwargs))
    def circuit(a, b):
        qml.IQPEmbedding(a, wires=wires, n_repeats=repeats)
        qml.adjoint(qml.IQPEmbedding)(b, wires=wires, n_repeats=repeats)
        return qml.probs(wires=wires)

    return _maybe_jit(circuit, jit)(x1, x2)[0]


def angle_embedding_kernel(
    x1,
    x2,
    rotation: str = "Y",
    jit: bool = False,
    dev_type: str = DEFAULT_DEVICE,
    qnode_kwargs: dict[str, Any] | None = None,
):
    """Fidelity kernel with one rotation per feature (angle encoding).

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        rotation: Rotation axis, one of ``"X"``, ``"Y"`` or ``"Z"``. Note that
            ``"Z"`` rotations act trivially on ``|0>``, so that kernel is
            constant and equal to ``1``.
        jit: Whether to JIT-compile the circuit with JAX.
        dev_type: PennyLane device name.
        qnode_kwargs: Extra keyword arguments for :func:`pennylane.qnode`.

    Returns:
        ``|<phi(x2)|phi(x1)>|^2``, a scalar in ``[0, 1]``.
    """
    n_qubits = x1.shape[0]
    wires = range(n_qubits)
    dev = qml.device(dev_type, wires=n_qubits)

    @qml.qnode(dev, **_qnode_kwargs(qnode_kwargs))
    def circuit(a, b):
        qml.AngleEmbedding(a, wires=wires, rotation=rotation)
        qml.adjoint(qml.AngleEmbedding)(b, wires=wires, rotation=rotation)
        return qml.probs(wires=wires)

    return _maybe_jit(circuit, jit)(x1, x2)[0]


def amplitude_embedding_kernel(
    x1,
    x2,
    pad_with: float = 0.0,
    normalize: bool = True,
    jit: bool = False,
    dev_type: str = DEFAULT_DEVICE,
    qnode_kwargs: dict[str, Any] | None = None,
):
    """Fidelity kernel with amplitude encoding.

    The (padded and normalised) feature vector is loaded into the amplitudes of
    ``ceil(log2(n_features))`` qubits.

    Args:
        x1: First input vector with shape ``(n_features,)``.
        x2: Second input vector with shape ``(n_features,)``.
        pad_with: Value used to pad the vectors to a power of two.
        normalize: Whether to normalise the vectors to unit length.
        jit: Whether to JIT-compile the circuit with JAX.
        dev_type: PennyLane device name.
        qnode_kwargs: Extra keyword arguments for :func:`pennylane.qnode`.

    Returns:
        ``|<phi(x2)|phi(x1)>|^2``, a scalar in ``[0, 1]``.
    """
    n_qubits = max(1, int(np.ceil(np.log2(max(len(x1), len(x2))))))
    wires = range(n_qubits)
    dev = qml.device(dev_type, wires=n_qubits)

    @qml.qnode(dev, **_qnode_kwargs(qnode_kwargs))
    def circuit(a, b):
        qml.AmplitudeEmbedding(a, wires=wires, pad_with=pad_with, normalize=normalize)
        qml.adjoint(qml.AmplitudeEmbedding)(
            b, wires=wires, pad_with=pad_with, normalize=normalize
        )
        return qml.probs(wires=wires)

    return _maybe_jit(circuit, jit)(x1, x2)[0]
