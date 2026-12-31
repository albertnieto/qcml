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

"""Encodings (feature maps): load a batch of data into the qubits.

Every encoding is ``encoding(x, wires, layers, weights)`` with ``x`` of shape
``(batch, n_wires)`` (``amplitude``: ``(batch, up to 2**n_wires)``). ``layers``
repeats the block where the encoding supports it. ``weights`` is used by
``qaoa`` only, see :func:`qaoa_weights_shape`.

Source: the encodings compared in arXiv:2506.20355v2, Section II (``angle``,
``amplitude``, ``iqp``, ``qaoa``, ``ring``, ``waterfall``); ``qaoa`` is PennyLane's
``QAOAEmbedding``. Differs: ``ring`` applies ``RY(x)`` twice with a second, reversed
ring of CNOTs, and ``waterfall`` adds ``RZ(x)``. ``nqe`` is not in that paper: its pair angles ``(pi - x_i)(pi - x_j)`` are those of
Havlíček et al., arXiv:1804.11326v2, given to ``RZ`` as they are (the paper's gate is
``exp(i phi Z)``).
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations

import numpy as np
import pennylane as qml


def angle(rotation: str) -> Callable:
    """One rotation per feature around ``rotation`` (``"X"``, ``"Y"`` or ``"Z"``).

    ``"Z"`` acting on ``|0>`` only changes a global phase, so it carries no data.
    """

    def encoding(x, wires, layers=1, weights=None):
        qml.AngleEmbedding(x, wires=wires, rotation=rotation)

    return encoding


def amplitude(x, wires, layers=1, weights=None):
    """Features become the amplitudes (normalised, padded with zeros)."""
    qml.AmplitudeEmbedding(x, wires=wires, pad_with=0.0, normalize=True)


def iqp(x, wires, layers=1, weights=None):
    """Per layer: H and RZ(x_i) on every qubit, then ZZ(x_i x_j) on every pair."""
    wires = list(wires)
    for _ in range(layers):
        for i, wire in enumerate(wires):
            qml.Hadamard(wires=wire)
            qml.RZ(x[:, i], wires=wire)
        for i, j in combinations(range(len(wires)), 2):
            qml.IsingZZ(x[:, i] * x[:, j], wires=[wires[i], wires[j]])


def nqe(x, wires, layers=1, weights=None):
    """The ZZ feature map with pair angles ``(pi - x_i)(pi - x_j)``."""
    wires = list(wires)
    for _ in range(layers):
        for i, wire in enumerate(wires):
            qml.Hadamard(wires=wire)
            qml.RZ(x[:, i], wires=wire)
        for i, j in combinations(range(len(wires)), 2):
            pair = [wires[i], wires[j]]
            qml.CNOT(wires=pair)
            qml.RZ((np.pi - x[:, i]) * (np.pi - x[:, j]), wires=wires[j])
            qml.CNOT(wires=pair)


def ring(x, wires, layers=1, weights=None):
    """H, RY(x), a ring of CNOTs, RY(x) again and the reversed ring."""
    wires = list(wires)
    n = len(wires)
    for _ in range(layers):
        for i, wire in enumerate(wires):
            qml.Hadamard(wires=wire)
            qml.RY(x[:, i], wires=wire)
        for i in range(n):
            qml.CNOT(wires=[wires[i], wires[(i + 1) % n]])
        for i, wire in enumerate(wires):
            qml.RY(x[:, i], wires=wire)
        for i in range(n):
            qml.CNOT(wires=[wires[(i + 1) % n], wires[i]])


def waterfall(x, wires, layers=1, weights=None):
    """Per layer: H and RY(x), CNOT from every qubit to all later ones, then RZ(x)."""
    wires = list(wires)
    for _ in range(layers):
        for i, wire in enumerate(wires):
            qml.Hadamard(wires=wire)
            qml.RY(x[:, i], wires=wire)
        for control, target in combinations(wires, 2):
            qml.CNOT(wires=[control, target])
        for i, wire in enumerate(wires):
            qml.RZ(x[:, i], wires=wire)


def qaoa(local_field: str) -> Callable:
    """PennyLane's ``QAOAEmbedding`` with local field ``"X"``, ``"Y"`` or ``"Z"``."""

    def encoding(x, wires, layers=1, weights=None):
        qml.QAOAEmbedding(
            features=x,
            weights=weights,
            wires=wires,
            local_field=getattr(qml, f"R{local_field}"),
        )

    return encoding


def qaoa_weights_shape(n_wires: int, layers: int) -> tuple[int, ...]:
    """Shape of the ``weights`` of a ``qaoa`` encoding."""
    return qml.QAOAEmbedding.shape(n_layers=layers, n_wires=n_wires)


ENCODINGS: dict[str, Callable] = {
    "angle_x": angle("X"),
    "angle_y": angle("Y"),
    "angle_z": angle("Z"),
    "amplitude": amplitude,
    "iqp": iqp,
    "nqe": nqe,
    "ring": ring,
    "waterfall": waterfall,
    "qaoa_x": qaoa("X"),
    "qaoa_y": qaoa("Y"),
    "qaoa_z": qaoa("Z"),
}


def get_encoding(name: str) -> Callable:
    """The encoding called ``name``.

    Raises:
        ValueError: For an unknown name.
    """
    if name not in ENCODINGS:
        raise ValueError(f"encoding must be one of {sorted(ENCODINGS)}, got {name!r}.")
    return ENCODINGS[name]
