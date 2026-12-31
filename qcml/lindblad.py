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
r"""Errors from the Lindblad equation of an open quantum system.

.. math::

    \dot\rho = -i[H, \rho] + \sum_k \left( C_k \rho C_k^\dagger
    - \tfrac12 \{C_k^\dagger C_k, \rho\} \right)

(Eq. 9 of Johansson, Nation and Nori, 2012, arXiv:1110.0573, the QuTiP paper,
with :math:`\hbar = 1`). ``H`` is the Hamiltonian in radians per second and each
*collapse operator* :math:`C_k` describes one way of losing information, in
units of :math:`1/\sqrt{\mathrm{second}}`.

:func:`lindblad_channel` turns a fixed ``H`` and time into a
:class:`~qcml.noise.Channel` for circuits;
:meth:`qcml.pulse.schedule.Schedule.density_matrix` solves the equation while
pulses play.

Version read: arXiv:1110.0573v2 (Eq. 9).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.linalg import expm

from qcml.noise import Channel

__all__ = ["lindblad_channel", "relaxation_operators"]

_MAX_QUBITS = 4  # the equation is solved with a matrix of 4**k by 4**k


def relaxation_operators(
    t1: float, t2: float | None = None, excited_population: float = 0.0
) -> list[np.ndarray]:
    """Collapse operators of one qubit with these decay times.

    Args:
        t1: Seconds in which the difference of the chance of ``1`` from
            ``excited_population`` shrinks by ``e``.
        t2: The same for superpositions, at most ``2 * t1`` (the default).
        excited_population: Chance of ``1`` after a long wait.

    Raises:
        ValueError: For times or a population that do not fit.
    """
    t2 = 2 * t1 if t2 is None else t2
    if not (t1 > 0 and 0 < t2 <= 2 * t1 and 0 <= excited_population <= 1):
        raise ValueError("need 0 < t2 <= 2 * t1 and a population from 0 to 1")
    down = np.array([[0, 1], [0, 0]], dtype=complex)
    dephasing = max(1 / t2 - 1 / (2 * t1), 0.0)
    rates = [
        ((1 - excited_population) / t1, down),
        (excited_population / t1, down.T),
        (dephasing / 2, np.diag([1.0, -1.0]).astype(complex)),
    ]
    return [np.sqrt(rate) * operator for rate, operator in rates if rate > 0]


def lindblad_channel(hamiltonian, collapse: Sequence, duration: float) -> Channel:
    """The error that the equation makes in ``duration`` seconds.

    Args:
        hamiltonian: Matrix of ``k`` qubits in radians per second, the first
            qubit most significant; ``None`` for no Hamiltonian.
        collapse: The collapse operators, matrices of the same size.
        duration: In seconds.

    Returns:
        The exact solution as a channel, to use in
        :class:`~qcml.noise.GateError`. It contains what ``hamiltonian`` does,
        so give ``None`` to get only the errors added to a gate.

    Raises:
        ValueError: For matrices that do not fit, more than 4 qubits or a
            negative duration.

    Example:
        >>> from qcml.lindblad import lindblad_channel, relaxation_operators
        >>> wait = lindblad_channel(None, relaxation_operators(100e-6), 1e-6)
        >>> wait.n_qubits
        1
    """
    operators = [np.asarray(c, dtype=complex) for c in collapse]
    if hamiltonian is not None:
        hamiltonian = np.asarray(hamiltonian, dtype=complex)
    matrices = operators + ([] if hamiltonian is None else [hamiltonian])
    if not matrices:
        raise ValueError("give a hamiltonian or a collapse operator")
    d = len(matrices[0]) if matrices[0].ndim == 2 else 0
    if d < 2 or d & (d - 1) or any(m.shape != (d, d) for m in matrices):
        raise ValueError("the matrices must all be 2**k by 2**k")
    if d > 2**_MAX_QUBITS:
        raise ValueError(f"at most {_MAX_QUBITS} qubits")
    if hamiltonian is not None and not np.allclose(hamiltonian, hamiltonian.conj().T):
        raise ValueError("the hamiltonian must be Hermitian")
    if not 0 <= duration < np.inf:
        raise ValueError(f"a duration must be 0 or more, got {duration}")

    # acts on rho.reshape(-1), where vec(A rho B) = (A kron B^T) vec(rho)
    one = np.eye(d)
    generator = np.zeros((d * d, d * d), dtype=complex)
    if hamiltonian is not None:
        generator -= 1j * (np.kron(hamiltonian, one) - np.kron(one, hamiltonian.T))
    for c in operators:
        decay = c.conj().T @ c
        generator += np.kron(c, c.conj())
        generator -= 0.5 * (np.kron(decay, one) + np.kron(one, decay.T))
    solution = expm(generator * duration)
    choi = solution.reshape(d, d, d, d).transpose(2, 0, 3, 1).reshape(d * d, d * d)
    return Channel.from_choi((choi + choi.conj().T) / 2)
