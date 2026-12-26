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

r"""Use your own **Qiskit** circuit as a quantum kernel.

A circuit with one free parameter per feature (a *feature map*) turns each data
point into a state; the states are simulated exactly with
``qiskit.quantum_info.Statevector``. The kernels plug into scikit-learn and
:class:`~qcml.models.classical.svc.SVCCustom` like every other qcml kernel.

Needs Qiskit: ``pip install "qcml[qiskit]"``. It is imported only when used.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from qcml.kernels._shapes import pairwise

__all__ = ["qiskit_states", "qiskit_fidelity_kernel", "qiskit_projected_kernel"]


def _split_parameters(circuit, data_parameters):
    """``(data, trainable)`` parameters of ``circuit``."""
    free = list(circuit.parameters)  # sorted by name; vector entries by index
    data = free if data_parameters is None else list(data_parameters)
    if not data:
        raise ValueError("The circuit needs one free parameter per feature.")
    unknown = [p for p in data if p not in circuit.parameters]
    if unknown:
        raise ValueError(f"Not parameters of the circuit: {unknown}.")
    return data, [p for p in free if p not in data]


def qiskit_states(circuit, X, data_parameters=None, params=None) -> np.ndarray:
    """The state each row of ``X`` produces in a Qiskit circuit.

    Args:
        circuit: A ``qiskit.QuantumCircuit`` without measurements.
        X: Data of shape ``(n_samples, n_features)``.
        data_parameters: The circuit parameters that receive the features, in
            feature order. Default: all parameters, in Qiskit's sorted order.
        params: Values of the remaining (trainable) parameters, in Qiskit's
            sorted order.

    Returns:
        ndarray: Shape ``(n_samples, 2**n_qubits)``. As in Qiskit, qubit 0 is the
        **least** significant bit (the opposite of PennyLane).

    Raises:
        ValueError: If the numbers of features or parameters do not match.
    """
    from qiskit.quantum_info import Statevector

    data, trainable = _split_parameters(circuit, data_parameters)
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != len(data):
        raise ValueError(
            f"Expected data of shape (n_samples, {len(data)}), got {X.shape}."
        )
    values = [] if params is None else np.ravel(np.asarray(params, dtype=float))
    if len(values) != len(trainable):
        raise ValueError(
            f"The circuit has {len(trainable)} trainable parameters, got "
            f"{len(values)} values in params."
        )
    fixed = dict(zip(trainable, values, strict=True))
    return np.array(
        [
            Statevector(
                circuit.assign_parameters(fixed | dict(zip(data, row, strict=True)))
            ).data
            for row in X
        ]
    )


def qiskit_fidelity_kernel(circuit, data_parameters=None) -> Callable:
    r"""The fidelity kernel :math:`|\langle\phi(x')|\phi(x)\rangle|^2` of a
    Qiskit feature map.

    Args:
        circuit: A ``qiskit.QuantumCircuit`` without measurements, such as
            ``qiskit.circuit.library.zz_feature_map(3)``.
        data_parameters: See :func:`qiskit_states`.

    Returns:
        A kernel ``k(x1, x2, params=None)`` with
        ``k.gram_matrix(X1, X2, params=None)``.

    Raises:
        ValueError: If the circuit has no free parameters.

    Example:
        >>> import numpy as np
        >>> from qiskit.circuit.library import zz_feature_map
        >>> kernel = qiskit_fidelity_kernel(zz_feature_map(2))
        >>> round(float(kernel(np.array([0.1, 0.2]), np.array([0.1, 0.2]))), 6)
        1.0
    """
    _split_parameters(circuit, data_parameters)

    def gram(X1, X2, params=None):
        S1 = qiskit_states(circuit, X1, data_parameters, params)
        S2 = qiskit_states(circuit, X2, data_parameters, params)
        return np.abs(S1 @ S2.conj().T) ** 2

    def kernel(x1, x2, params=None):
        return pairwise(gram, x1, x2, params)

    kernel.gram_matrix = gram
    return kernel


def _one_qubit_expectations(states: np.ndarray) -> np.ndarray:
    """``<X>, <Y>, <Z>`` of every qubit, shape ``(n_states, 3 * n_qubits)``."""
    n_qubits = states.shape[1].bit_length() - 1
    features = []
    for q in range(n_qubits):
        psi = states.reshape(len(states), -1, 2, 2**q)
        rho = np.einsum("siaj,sibj->sab", psi, psi.conj())
        features += [
            2 * rho[:, 1, 0].real,
            2 * rho[:, 1, 0].imag,
            (rho[:, 0, 0] - rho[:, 1, 1]).real,
        ]
    return np.stack(features, axis=1)


def qiskit_projected_kernel(
    circuit, data_parameters=None, gamma: float | None = None
) -> Callable:
    r"""The projected quantum kernel (Huang et al., 2021) of a Qiskit feature map.

    .. math::
        k(x, x') = \exp\Big(-\gamma \sum_{q}\sum_{P \in \{X,Y,Z\}}
        \big(\langle P_q\rangle_x - \langle P_q\rangle_{x'}\big)^2\Big)

    Args:
        circuit: A ``qiskit.QuantumCircuit`` without measurements.
        data_parameters: See :func:`qiskit_states`.
        gamma: Bandwidth. ``None``: :math:`1/(n_\text{features}\mathrm{Var})`
            of the features of ``X2`` (pass the training data there).

    Returns:
        A kernel ``k(x1, x2, params=None)`` with
        ``k.gram_matrix(X1, X2, params=None)``. The pairwise form needs
        ``gamma``.

    Raises:
        ValueError: If the circuit has no free parameters.
    """
    data, _ = _split_parameters(circuit, data_parameters)

    def gram(X1, X2, params=None):
        F1, F2 = (
            _one_qubit_expectations(qiskit_states(circuit, X, data_parameters, params))
            for X in (X1, X2)
        )
        width = gamma
        if width is None:
            width = 1.0 / (len(data) * max(float(F2.var()), 1e-12))
        squared = ((F1[:, None, :] - F2[None, :, :]) ** 2).sum(axis=-1)
        return np.exp(-width * squared)

    def kernel(x1, x2, params=None):
        if gamma is None and np.ndim(x2) < 2:
            raise ValueError(
                "Comparing one pair needs an explicit gamma; without it use "
                "kernel.gram_matrix."
            )
        return pairwise(gram, x1, x2, params)

    kernel.gram_matrix = gram
    return kernel
