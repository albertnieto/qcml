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

r"""Quantum autoencoder (Romero, Olson and Aspuru-Guzik, arXiv:1612.02806).

A circuit ``U`` is trained to move the information of a set of states into
``n_latent`` qubits, leaving the other ("trash") qubits in ``|0...0>``. ``U``
reversed, applied to the kept qubits and fresh ``|0>`` qubits, rebuilds the
state.

Version read: arXiv:1612.02806v2. The cost follows Eq. (7), training on the trash state.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from qcml.algorithms.common import as_backend
from qcml.backends import Backend
from qcml.circuits import Circuit, Parameter

_MAX_QUBITS = 8


def autoencoder_circuit(n_qubits: int, model: str = "B") -> Circuit:
    """One unit cell of the two circuits of Fig. 3.

    ``"A"``: an arbitrary two-qubit gate on every pair of qubits, 15 parameters
    each. ``"B"``: a rotation on every qubit, then a controlled rotation for
    every ordered pair (control by control), then a rotation on every qubit:
    ``3 n (n - 1) + 6 n`` parameters. A rotation is ``rz, ry, rz``.

    Controlled rotations are written with ``cx`` and single rotations of half
    the angle.

    Args:
        n_qubits: Number of qubits.
        model: ``"A"`` or ``"B"``.

    Raises:
        ValueError: For another ``model``.

    Examples:
        >>> from qcml.algorithms import autoencoder_circuit
        >>> autoencoder_circuit(4, "B").n_params
        60
    """
    if model not in ("A", "B"):
        raise ValueError(f"model must be 'A' or 'B', got {model!r}")
    gates: list[tuple] = []
    count = 0

    def rotation(qubit: int) -> None:
        nonlocal count
        for name in ("rz", "ry", "rz"):
            gates.append((name, (qubit,), Parameter(count)))
            count += 1

    def controlled_rotation(control: int, target: int) -> None:
        nonlocal count
        for name in ("rz", "ry", "rz"):
            for scale in (0.5, -0.5):
                gates.append((name, (target,), Parameter(count, scale)))
                gates.append(("cx", (control, target)))
            count += 1

    qubits = range(n_qubits)
    if model == "A":
        for a in qubits:
            for b in range(a + 1, n_qubits):
                rotation(a)
                rotation(b)
                for name in ("rxx", "ryy", "rzz"):
                    gates.append((name, (a, b), Parameter(count)))
                    count += 1
                rotation(a)
                rotation(b)
    else:
        for q in qubits:
            rotation(q)
        for control in qubits:
            for target in qubits:
                if control != target:
                    controlled_rotation(control, target)
        for q in qubits:
            rotation(q)
    return Circuit(n_qubits, gates)


def _with_state(circuit: Circuit, state: np.ndarray) -> Circuit:
    start = ("amplitudes", tuple(range(circuit.n_qubits)), state)
    return Circuit(circuit.n_qubits, [start, *circuit.gates])


def _weights(weights, count: int) -> np.ndarray:
    if weights is None:
        return np.full(count, 1 / count)
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (count,) or (weights < 0).any():
        raise ValueError("give one weight of 0 or more per state")
    if not np.isclose(weights.sum(), 1):
        raise ValueError("the weights must add up to 1")
    return weights / weights.sum()


def _zero_probability(backend, circuit, points, states, trash, weights):
    """Weighted probability that the trash qubits read 0, per row of ``points``.

    All states run at once: extra qubits in front hold the number ``i`` of the
    state, ``sum_i sqrt(p_i) |i>|psi_i>``. The encoder does not touch them, so
    the probability is ``sum_i p_i`` times the one of state ``i``.
    """
    extra = (len(states) - 1).bit_length()
    joint = np.zeros((2**extra, states.shape[1]), dtype=complex)
    joint[: len(states)] = np.sqrt(np.asarray(weights))[:, None] * states
    n = circuit.n_qubits
    start = ("amplitudes", tuple(range(extra + n)), joint.ravel())
    gates = [
        (gate[0], tuple(q + extra for q in gate[1]), *gate[2:])
        for gate in circuit.gates
    ]
    probabilities = backend.probabilities(
        Circuit(extra + n, [start, *gates]), points, qubits=[q + extra for q in trash]
    )
    return np.asarray(probabilities)[..., 0]


def trash_fidelity(
    backend: str | Backend,
    circuit: Circuit,
    params,
    states,
    trash: Sequence[int],
    weights=None,
) -> float:
    """The cost ``C2`` of Eq. 7 with the reference state ``|0...0>``.

    Args:
        backend: Name or :class:`~qcml.backends.Backend`.
        circuit: The encoder.
        params: Its values.
        states: Input state vectors, shape ``(n_states, 2**n)``.
        trash: Qubits that must end in ``|0...0>``.
        weights: ``p_i`` of each state (default: all equal).
    """
    states = np.asarray(states)
    weights = _weights(weights, len(states))
    params = np.asarray(params, dtype=float)
    return float(
        _zero_probability(as_backend(backend), circuit, params, states, trash, weights)
    )


def trash_fidelity_gradient(
    backend: str | Backend,
    circuit: Circuit,
    params,
    states,
    trash: Sequence[int],
    weights=None,
) -> tuple[float, np.ndarray]:
    """:func:`trash_fidelity` and its exact gradient (parameter shift rule).

    ``circuit`` may only have parameters in single- and two-qubit rotations,
    as :func:`autoencoder_circuit` does.
    """
    states = np.asarray(states)
    weights = _weights(weights, len(states))
    params = np.asarray(params, dtype=float)
    # Give every gate its own angle, then collect the slopes per parameter.
    gates: list[tuple] = []
    index, scales = [], []
    for gate in circuit.gates:
        if len(gate) > 2 and isinstance(gate[2], Parameter):
            gates.append((gate[0], gate[1], Parameter(len(index))))
            index.append(gate[2].index)
            scales.append(gate[2].scale)
        else:
            gates.append(gate)
    separate = Circuit(circuit.n_qubits, gates)
    index, scales = np.array(index), np.array(scales)
    angles = scales * params[index]
    steps = np.eye(len(angles)) * (np.pi / 2)
    points = np.vstack([angles, angles + steps, angles - steps])
    values = _zero_probability(
        as_backend(backend), separate, points, states, trash, weights
    )
    _, plus, minus = np.split(values, [1, len(angles) + 1])
    gradient = np.zeros(len(params))
    np.add.at(gradient, index, scales * (plus - minus) / 2)
    return float(values[0]), gradient


class QuantumAutoencoder(BaseEstimator):
    """Compress quantum states into fewer qubits.

    Training minimizes ``log10(1 - C2)``, as in Sec. III, with L-BFGS-B and the
    angles kept in ``[0, 4 pi]``.

    Args:
        n_latent: Number of qubits kept (the first ones).
        model: ``"A"`` or ``"B"``, see :func:`autoencoder_circuit`.
        max_iterations: Iteration limit.
        backend: Name or :class:`~qcml.backends.Backend`.
        random_state: Seed of the start point.

    Attributes:
        circuit_: The encoder ``U``.
        params_: Its trained values.
        trash_: The qubits that are thrown away.
        cost_: ``C2`` on the training states; 1 means nothing is lost.
        n_qubits_: Qubits of the input states.

    Examples:
        >>> import numpy as np
        >>> from qcml.algorithms import QuantumAutoencoder
        >>> states = np.array([[1, 0, 0, 0], [0, 0, 0, 1]])
        >>> model = QuantumAutoencoder(n_latent=1).fit(states)
        >>> model.fidelities(states).round(3).tolist()
        [1.0, 1.0]
    """

    def __init__(
        self,
        n_latent: int = 1,
        model: str = "B",
        max_iterations: int = 200,
        backend: str | Backend = "qcml",
        random_state: int | None = 0,
    ) -> None:
        self.n_latent = n_latent
        self.model = model
        self.max_iterations = max_iterations
        self.backend = backend
        self.random_state = random_state

    def _check_states(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=complex)
        if X.ndim != 2 or len(X) == 0:
            raise ValueError("states must be a 2-D array (n_states, 2**n_qubits)")
        n = X.shape[1].bit_length() - 1
        if X.shape[1] != 2**n or not 2 <= n <= _MAX_QUBITS:
            raise ValueError(
                f"the length of a state must be a power of 2 from 4 to "
                f"{2**_MAX_QUBITS}, got {X.shape[1]}"
            )
        if not np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-8):
            raise ValueError("every state must have length 1")
        return X / np.linalg.norm(X, axis=1, keepdims=True)

    def fit(self, X, y=None, weights=None) -> QuantumAutoencoder:
        """Train on the state vectors ``X``; ``y`` is ignored."""
        X = self._check_states(X)
        n = X.shape[1].bit_length() - 1
        if not 1 <= self.n_latent < n:
            raise ValueError(f"n_latent must be from 1 to {n - 1}: {self.n_latent}")
        self.circuit_ = autoencoder_circuit(n, self.model)
        self.n_qubits_ = n
        self.trash_ = list(range(self.n_latent, n))
        backend = as_backend(self.backend)
        rng = np.random.default_rng(self.random_state)
        start = rng.uniform(0, 4 * np.pi, self.circuit_.n_params)

        def objective(params):
            value, gradient = trash_fidelity_gradient(
                backend, self.circuit_, params, X, self.trash_, weights
            )
            lost = max(1 - value, 1e-15)
            return np.log10(lost), -gradient / (lost * np.log(10))

        result = minimize(
            objective,
            start,
            jac=True,
            method="L-BFGS-B",
            bounds=[(0, 4 * np.pi)] * len(start),
            options={"maxiter": self.max_iterations, "ftol": 0, "gtol": 1e-8},
        )
        self.params_ = result.x
        self.cost_ = trash_fidelity(
            backend, self.circuit_, self.params_, X, self.trash_, weights
        )
        return self

    def _unitary(self) -> np.ndarray:
        check_is_fitted(self, "params_")
        backend = as_backend(self.backend)
        columns = [
            np.asarray(backend.state(_with_state(self.circuit_, state), self.params_))
            for state in np.eye(2**self.n_qubits_)
        ]
        return np.stack(columns, axis=1)

    def encode(self, X) -> np.ndarray:
        """The kept qubits of each state, as density matrices.

        Returns:
            Shape ``(n_states, 2**n_latent, 2**n_latent)``.
        """
        unitary = self._unitary()
        out = self._check_states(X) @ unitary.T
        out = out.reshape(len(out), 2**self.n_latent, -1)
        return np.einsum("bit,bjt->bij", out, out.conj())

    def decode(self, compressed) -> np.ndarray:
        """Add fresh ``|0>`` qubits and undo the encoder (Eq. 2).

        Returns:
            Shape ``(n_states, 2**n, 2**n)``.
        """
        unitary = self._unitary()
        # Columns of U^dagger whose trash qubits are |0...0>.
        kept = unitary.conj().T[:, :: 2 ** len(self.trash_)]
        return kept @ np.asarray(compressed) @ kept.conj().T

    def fidelities(self, X) -> np.ndarray:
        """``<psi|rho_out|psi>`` of each state after compressing and rebuilding."""
        states = self._check_states(X)
        restored = self.decode(self.encode(states))
        return np.einsum("bi,bij,bj->b", states.conj(), restored, states).real
