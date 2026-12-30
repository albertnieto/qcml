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

r"""The metric of quantum states, for the natural gradient.

Stokes, Izaac, Killoran and Carleo (2019, arXiv:1909.02108): plain gradient
descent measures a step by how much the *parameters* change. The quantum natural
gradient measures it by how much the *state* changes, with the Fubini-Study
metric :math:`g` (Eqs. 6 and 7):

.. math::

    g_{ij} = \mathrm{Re}\left[\langle\partial_i\psi|\partial_j\psi\rangle
    - \langle\partial_i\psi|\psi\rangle\langle\psi|\partial_j\psi\rangle\right],
    \qquad \theta \leftarrow \theta - \eta\, g^{+} \nabla f(\theta).

Version read: arXiv:1909.02108v3. The metric is followed exactly; its computation from
finite differences of state vectors is own design.
"""

from __future__ import annotations

import numpy as np

from qcml.algorithms.common import as_backend
from qcml.backends import Backend
from qcml.circuits import Circuit, Parameter

__all__ = ["metric_tensor"]

_STEP = 1e-5


def _layers(circuit: Circuit) -> list[set[int]]:
    """Parameters of each layer: parameterized gates side by side (Eq. 14).

    A fixed gate, or a second parameterized gate on a qubit, starts a new layer.
    Layers that share a parameter are joined.
    """
    layers: list[set[int]] = []
    current: set[int] = set()
    used: set[int] = set()
    for _, qubits, *values in circuit.gates:
        found = {v.index for v in values if isinstance(v, Parameter)}
        if not found or used & set(qubits):
            layers.append(current)
            current, used = set(), set()
        if found:
            current |= found
            used |= set(qubits)
    layers.append(current)
    joined: list[set[int]] = []
    for layer in filter(None, layers):
        for other in [g for g in joined if g & layer]:
            joined.remove(other)
            layer = layer | other
        joined.append(layer)
    return joined


def metric_tensor(
    circuit: Circuit,
    params,
    *,
    approximation: str | None = None,
    backend: str | Backend = "qcml",
) -> np.ndarray:
    """The Fubini-Study metric of the state a circuit prepares.

    Computed from state vectors, with derivatives from small finite steps; on
    hardware it would be measured (section 2.5 of the paper).

    Args:
        circuit: Circuit with parameters.
        params: Their values.
        approximation: ``None`` for the whole matrix, ``"block"`` to keep only
            entries within one layer (Eqs. 18 and 27), ``"diag"`` for the
            diagonal alone.
        backend: Name or :class:`~qcml.backends.Backend`.

    Returns:
        A real symmetric matrix of shape ``(n_params, n_params)``.

    Raises:
        ValueError: For a wrong number of parameters or an unknown
            ``approximation``.

    Examples:
        >>> from qcml.algorithms import metric_tensor
        >>> from qcml.circuits import Circuit, Parameter
        >>> turn = Circuit(1, [("ry", (0,), Parameter(0))])
        >>> metric_tensor(turn, [0.3]).round(6)
        array([[0.25]])
    """
    if approximation not in (None, "block", "diag"):
        raise ValueError(f"unknown approximation {approximation!r}")
    theta = np.asarray(params, dtype=float)
    if theta.shape != (circuit.n_params,):
        raise ValueError(
            f"the circuit has {circuit.n_params} parameters, got shape {theta.shape}"
        )
    backend = as_backend(backend)
    shifts = _STEP * np.eye(len(theta))
    points = np.concatenate([theta[None], theta + shifts, theta - shifts])
    states = np.asarray(backend.state(circuit, points), dtype=complex)
    psi = states[0]
    plus, minus = states[1 : len(theta) + 1], states[len(theta) + 1 :]
    slopes = (plus - minus) / (2 * _STEP)  # one row per parameter
    along = slopes.conj() @ psi  # <d_i psi|psi>
    g = (slopes.conj() @ slopes.T - np.outer(along, along.conj())).real
    if approximation == "diag":
        return np.diag(np.diag(g))
    if approximation == "block":
        keep = np.zeros_like(g)
        for layer in _layers(circuit):
            chosen = np.ix_(sorted(layer), sorted(layer))
            keep[chosen] = g[chosen]
        return keep
    return g
