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

"""Building blocks of parameterised quantum circuits, chosen by name.

A circuit has three parts: an *encoding* that loads the data into the qubits, an
*ansatz* with trainable weights, and a *measurement* that reads numbers out.
The functions only place PennyLane operations, so they work inside any QNode.
"""

from qcml.circuits.ansatze import ANSATZE, get_ansatz
from qcml.circuits.encodings import ENCODINGS, get_encoding
from qcml.circuits.measurements import MEASUREMENTS, pauli_string_observables
from qcml.circuits.orderings import ORDERINGS, amplitude_order

__all__ = [
    "ANSATZE",
    "ENCODINGS",
    "MEASUREMENTS",
    "ORDERINGS",
    "amplitude_order",
    "get_ansatz",
    "get_encoding",
    "pauli_string_observables",
]
