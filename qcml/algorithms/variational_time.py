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

"""Time evolution by moving the parameters of a circuit.

McLachlan's variational principle (McArdle et al., 2019; Yuan et al., 2019):
pick the change of the parameters whose effect on the state is closest to what
the Schroedinger equation asks for. It solves ``A dtheta/dt = C`` with
``A_ij = Re <d_i psi| (1 - |psi><psi|) |d_j psi>``, and ``C_i`` equal to
``-Re <d_i psi|H|psi>`` in imaginary time or
``Im <d_i psi| (H - E) |psi>`` in real time.

It needs the state vector, so it runs only in simulation.

Sources: McArdle et al., arXiv:1804.03023v4, Eq. (3) (McLachlan's principle in imaginary
time); Yuan et al., arXiv:1812.08767v4, Eq. (10) and section 4.2 (global phase). Differs:
both sides are computed from state vectors with finite differences and solved by least
squares with a cut-off; the papers measure them with circuits.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qcml.algorithms.common import as_backend, as_pauli_sum
from qcml.backends import Backend
from qcml.circuits import Circuit

_STEP = 1e-5  # of the numerical derivative of the state


@dataclass
class EvolutionResult:
    """A path through the parameters.

    Attributes:
        times: ``steps + 1`` times, from 0.
        params: Shape ``(steps + 1, n_params)``.
        energies: ``<psi|H|psi>`` at each time.
        circuit: The ansatz with the final values filled in.
    """

    times: np.ndarray
    params: np.ndarray
    energies: np.ndarray
    circuit: Circuit


def _evolve(
    real: bool, hamiltonian, ansatz, initial_params, time, steps, backend, rcond
) -> EvolutionResult:
    hamiltonian = as_pauli_sum(hamiltonian)
    n = hamiltonian.n_qubits
    if ansatz.n_qubits != n:
        raise ValueError(f"the ansatz has {ansatz.n_qubits} qubits, not {n}")
    if int(steps) != steps or steps < 1:
        raise ValueError(f"steps must be a positive integer, got {steps!r}")
    theta = np.asarray(initial_params, dtype=float)
    if theta.shape != (ansatz.n_params,):
        raise ValueError(
            f"the ansatz has {ansatz.n_params} parameters, got shape {theta.shape}"
        )
    backend = as_backend(backend)
    matrix = hamiltonian.matrix()

    def state(x):
        return np.asarray(backend.state(ansatz, x), dtype=complex)

    def energy(psi) -> float:
        return float(np.vdot(psi, matrix @ psi).real)

    def velocity(x) -> np.ndarray:
        psi = state(x)
        shifts = _STEP * np.eye(len(x))
        slopes = state(x + shifts) - state(x - shifts)  # one row per parameter
        slopes = slopes.reshape(len(x), -1) / (2 * _STEP)
        along = slopes.conj() @ psi  # <d_i psi|psi>
        a = (slopes.conj() @ slopes.T - np.outer(along, along.conj())).real
        h_psi = matrix @ psi
        if real:
            c = (slopes.conj() @ h_psi - along * energy(psi)).imag
        else:
            c = -(slopes.conj() @ h_psi).real
        return np.linalg.lstsq(a, c, rcond=rcond)[0]

    dt = time / steps
    path = [theta]
    for _ in range(int(steps)):  # fourth order Runge-Kutta
        k1 = velocity(theta)
        k2 = velocity(theta + dt / 2 * k1)
        k3 = velocity(theta + dt / 2 * k2)
        k4 = velocity(theta + dt * k3)
        theta = theta + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        path.append(theta)
    params = np.array(path)
    return EvolutionResult(
        np.linspace(0, time, int(steps) + 1),
        params,
        np.array([energy(state(x)) for x in params]),
        ansatz.bind(theta),
    )


def variational_imaginary_time(
    hamiltonian,
    ansatz: Circuit,
    initial_params,
    time: float,
    steps: int = 100,
    *,
    backend: str | Backend = "qcml",
    rcond: float = 1e-6,
) -> EvolutionResult:
    """Follow ``exp(-time H) |psi>`` (normalized) with a parameterized circuit.

    For a long ``time`` the state approaches the lowest level it overlaps with,
    as far as the ansatz can express it.

    Args:
        hamiltonian: A :class:`~qcml.operators.PauliSum` or ``(word,
            coefficient)`` pairs.
        ansatz: Circuit with parameters.
        initial_params: Where to start.
        time: Total time.
        steps: Number of Runge-Kutta steps.
        backend: Name or :class:`~qcml.backends.Backend`.
        rcond: Directions of ``A`` smaller than this (relative) are ignored.

    Raises:
        ValueError: If the sizes or ``steps`` do not fit.
    """
    return _evolve(
        False, hamiltonian, ansatz, initial_params, time, steps, backend, rcond
    )


def variational_real_time(
    hamiltonian,
    ansatz: Circuit,
    initial_params,
    time: float,
    steps: int = 100,
    *,
    backend: str | Backend = "qcml",
    rcond: float = 1e-6,
) -> EvolutionResult:
    """Follow ``exp(-i time H) |psi>`` with a parameterized circuit.

    The overall phase of the state is not followed. How close the path stays to
    the exact one depends on what the ansatz can express.

    Args:
        hamiltonian: A :class:`~qcml.operators.PauliSum` or ``(word,
            coefficient)`` pairs.
        ansatz: Circuit with parameters.
        initial_params: Where to start.
        time: Total time.
        steps: Number of Runge-Kutta steps.
        backend: Name or :class:`~qcml.backends.Backend`.
        rcond: Directions of ``A`` smaller than this (relative) are ignored.

    Raises:
        ValueError: If the sizes or ``steps`` do not fit.
    """
    return _evolve(
        True, hamiltonian, ansatz, initial_params, time, steps, backend, rcond
    )
