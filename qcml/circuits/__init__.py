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

"""Quantum circuits: a backend-free description, and named building blocks.

:class:`Circuit` describes a circuit as a list of gates that any backend in
:mod:`qcml.backends` can run.

The named building blocks have three parts: an *encoding* that loads the data into
the qubits, an *ansatz* with trainable weights, and a *measurement* that reads
numbers out. Those functions only place PennyLane operations, so they work inside
any QNode. They are imported when first used, so that describing a circuit needs
no quantum library.
"""

from importlib import import_module
from typing import TYPE_CHECKING

# The functions ``decompose``, ``simplify`` and ``resources`` have the names of
# their modules. Importing them here makes the package attributes the functions.
from qcml._extras import needed_for
from qcml.circuits.decompose import decompose
from qcml.circuits.ir import GATES, Circuit, Parameter
from qcml.circuits.openqasm import from_openqasm3, to_openqasm3
from qcml.circuits.recording import record
from qcml.circuits.resources import resources
from qcml.circuits.simplify import simplify
from qcml.circuits.synthesis import synthesize

if TYPE_CHECKING:  # for code editors and the documentation tool only
    from qcml.circuits.ansatze import ANSATZE, get_ansatz
    from qcml.circuits.encodings import ENCODINGS, get_encoding
    from qcml.circuits.measurements import MEASUREMENTS, pauli_string_observables
    from qcml.circuits.orderings import ORDERINGS, amplitude_order

_LAZY = {
    "ANSATZE": "ansatze",
    "get_ansatz": "ansatze",
    "ENCODINGS": "encodings",
    "get_encoding": "encodings",
    "MEASUREMENTS": "measurements",
    "pauli_string_observables": "measurements",
    "ORDERINGS": "orderings",
    "amplitude_order": "orderings",
}

__all__ = [
    "ANSATZE",
    "ENCODINGS",
    "GATES",
    "MEASUREMENTS",
    "ORDERINGS",
    "Circuit",
    "Parameter",
    "amplitude_order",
    "decompose",
    "from_openqasm3",
    "get_ansatz",
    "get_encoding",
    "pauli_string_observables",
    "record",
    "resources",
    "simplify",
    "synthesize",
    "to_openqasm3",
]


def __getattr__(name: str):
    if name in _LAZY:
        with needed_for(f"qcml.circuits.{name}", "pennylane"):
            value = getattr(import_module(f"{__name__}.{_LAZY[name]}"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
