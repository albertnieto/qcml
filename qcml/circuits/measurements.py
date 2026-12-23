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

"""Measurements: turn the final quantum state into numbers."""

from __future__ import annotations

from itertools import product

import numpy as np
import pennylane as qml

MEASUREMENTS = ("x", "y", "z", "histogram", "paulis")
"""``x``, ``y``, ``z``: one expectation value per qubit. ``histogram``: outcome
probabilities. ``paulis``: expectation values of random Pauli strings."""

_PAULIS = {"x": qml.PauliX, "y": qml.PauliY, "z": qml.PauliZ}


def pauli_string_observables(wires, n_observables: int, seed: int = 42) -> list:
    """``n_observables`` different Pauli strings on ``wires``, drawn with ``seed``.

    The identity string is excluded.

    Raises:
        ValueError: If there are fewer than ``n_observables`` strings.
    """
    wires = list(wires)
    n_strings = 4 ** len(wires) - 1
    if n_observables > n_strings:
        raise ValueError(f"Only {n_strings} Pauli strings on {len(wires)} qubits.")
    # Shuffle indices, not the strings: there are 4**n of them.
    order = np.arange(n_strings)
    np.random.RandomState(seed).shuffle(order)
    strings = []
    for index in order[:n_observables]:
        digits = np.base_repr(index + 1, 4).zfill(len(wires))
        word = {w: "IXYZ"[int(d)] for w, d in zip(wires, digits) if d != "0"}
        strings.append(qml.pauli.PauliWord(word).operation())
    return strings


def expectation_values(basis: str, wires) -> list:
    """One ``<X>``, ``<Y>`` or ``<Z>`` per wire."""
    return [qml.expval(_PAULIS[basis](w)) for w in wires]


def all_pauli_strings(n_wires: int) -> list[str]:
    """Every non-identity Pauli string as text, mainly for inspection."""
    return ["".join(p) for p in product("IXYZ", repeat=n_wires)][1:]
