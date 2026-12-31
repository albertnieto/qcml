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

"""Measuring several Pauli words with the same circuit runs.

Own implementation of qubit-wise grouping; no paper was read.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def group_qubit_wise(
    observable: Sequence[tuple[str, float]],
) -> list[tuple[str, list[tuple[str, float]]]]:
    """Put words that can be measured together into one group.

    Two words fit if on every qubit they have the same letter or one has ``I``.
    Words that are only ``I`` need no measurement and are left out. Words are
    placed greedily, so the number of groups may not be the smallest possible.

    Args:
        observable: Pairs ``(word, coefficient)``.

    Returns:
        Pairs ``(basis, terms)``: measuring qubit ``q`` in ``basis[q]`` gives
        every term of the group.

    Examples:
        >>> from qcml.measurement import group_qubit_wise
        >>> groups = group_qubit_wise([("ZI", 1.0), ("IZ", 1.0), ("XX", 1.0)])
        >>> [basis for basis, _ in groups]
        ['ZZ', 'XX']
    """
    groups: list[tuple[list[str], list]] = []
    for word, coefficient in observable:
        if set(word) <= {"I"}:
            continue
        for basis, terms in groups:
            if all(
                a == "I" or b == "I" or a == b for a, b in zip(word, basis, strict=True)
            ):
                basis[:] = [
                    b if a == "I" else a for a, b in zip(word, basis, strict=True)
                ]
                terms.append((word, coefficient))
                break
        else:
            groups.append((list(word), [(word, coefficient)]))
    return [("".join(basis), terms) for basis, terms in groups]


def basis_change(basis: str) -> list[tuple]:
    """Gates that turn a measurement in ``basis`` into one of 0 and 1."""
    gates: list[tuple] = []
    for q, letter in enumerate(basis):
        if letter == "X":
            gates.append(("h", (q,)))
        elif letter == "Y":
            gates.append(("rx", (q,), np.pi / 2))
    return gates


def signs(word: str) -> np.ndarray:
    """``+1`` or ``-1`` for every outcome, after measuring in the right basis."""
    n = len(word)
    index = np.arange(2**n)
    out = np.ones(2**n)
    for q, letter in enumerate(word):
        if letter != "I":
            out *= 1 - 2 * ((index >> (n - 1 - q)) & 1)
    return out
