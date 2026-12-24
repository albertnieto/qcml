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

"""Count what a circuit needs."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from qcml.circuits.ir import Circuit, Parameter


@dataclass
class Resources:
    """What :func:`resources` counted.

    Attributes:
        n_qubits: Qubits.
        n_params: Parameters.
        n_gates: Entries, including those inside ``if`` and ``while`` blocks.
        counts: Entries by name.
        multi_qubit_gates: Gates on two or more qubits, usually the noisiest.
        t_count: ``t`` gates and ``p`` gates by an odd multiple of ``pi / 4``,
            the costly gates of error-corrected computers. Rotations by other
            angles are not counted.
        depth: Steps needed if gates on different qubits run at the same time.
    """

    n_qubits: int
    n_params: int
    n_gates: int
    counts: dict[str, int]
    multi_qubit_gates: int
    t_count: int
    depth: int


def _flat(gates):
    for gate in gates:
        if gate[0] in ("if", "while"):
            yield (gate[0], ())
            for block in gate[3:]:
                yield from _flat(block)
        else:
            yield gate


def _is_t(gate: tuple) -> bool:
    if gate[0] == "t":
        return True
    if gate[0] != "p" or isinstance(gate[2], Parameter) or np.ndim(gate[2]):
        return False
    eighths = gate[2] / (np.pi / 4)
    return bool(np.isclose(eighths, round(eighths)) and round(eighths) % 2)


def resources(circuit: Circuit) -> Resources:
    """Qubits, gates and depth of a circuit, as it is written.

    With ``if`` and ``while``, both blocks and one round of the loop are counted
    one after the other, so the depth is that of one such run at most. To count
    in a fixed set of gates, apply
    :func:`qcml.circuits.decompose.decompose` first.
    """
    gates = list(_flat(circuit.gates))
    level = [0] * circuit.n_qubits
    for gate in gates:
        name, qubits = gate[:2]
        if qubits:
            step = max(level[q] for q in qubits) + (name != "barrier")
            for q in qubits:
                level[q] = step
    gates = [gate for gate in gates if gate[0] != "barrier"]
    return Resources(
        n_qubits=circuit.n_qubits,
        n_params=circuit.n_params,
        n_gates=len(gates),
        counts=dict(Counter(gate[0] for gate in gates)),
        multi_qubit_gates=sum(
            len(gate[1]) > 1 and gate[0] != "delay" for gate in gates
        ),
        t_count=sum(map(_is_t, gates)),
        depth=max(level),
    )
