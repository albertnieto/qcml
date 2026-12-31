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

"""Circuits with adjustable values, to search through.

Source: the alternation of single-qubit rotations and entanglers of Kandala et al.,
arXiv:1704.05018v2. Differs: the entangler is a chain of CNOT gates and the rotations
are chosen by the caller; their circuit uses cross-resonance gates of the device.
"""

from __future__ import annotations

from collections.abc import Sequence

from qcml.circuits import Circuit, Parameter


def hardware_efficient(
    n_qubits: int, layers: int = 2, rotations: Sequence[str] = ("ry", "rz")
) -> Circuit:
    """Layers of single-qubit rotations and a chain of ``cx`` gates.

    Each layer rotates every qubit and then applies ``cx(q, q + 1)`` along the
    chain; one more rotation layer follows. Every rotation has its own
    parameter: ``n_qubits * len(rotations) * (layers + 1)`` in total.

    Args:
        n_qubits: Number of qubits.
        layers: Number of rotation-and-``cx`` layers.
        rotations: Gates out of ``"rx"``, ``"ry"``, ``"rz"``.

    Raises:
        ValueError: For a negative ``layers`` or an unknown rotation.

    Example:
        >>> from qcml.algorithms import hardware_efficient
        >>> hardware_efficient(2, layers=1).n_params
        8
    """
    if layers < 0:
        raise ValueError(f"layers must not be negative, got {layers}")
    if not rotations or set(rotations) - {"rx", "ry", "rz"}:
        raise ValueError(f"rotations must be out of rx, ry, rz, got {rotations}")
    gates: list[tuple] = []
    count = 0
    for layer in range(layers + 1):
        for name in rotations:
            for qubit in range(n_qubits):
                gates.append((name, (qubit,), Parameter(count)))
                count += 1
        if layer < layers:
            gates += [("cx", (q, q + 1)) for q in range(n_qubits - 1)]
    return Circuit(n_qubits, gates)
