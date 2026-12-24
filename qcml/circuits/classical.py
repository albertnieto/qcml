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

"""Calculations on classical bits, written as nested tuples.

``("bit", i)`` is classical bit ``i``, ``("bits", (i, j))`` the whole number whose
lowest bit is ``i``, ``("const", v)`` a number, ``(op, a, b)`` an operation and
``("!", a)`` a single-argument one.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

BINARY = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: (
        int(a / b) if isinstance(a, int) and isinstance(b, int) else a / b
    ),
    "%": lambda a, b: (
        int(math.fmod(a, b))
        if isinstance(a, int) and isinstance(b, int)
        else math.fmod(a, b)
    ),
    "**": lambda a, b: a**b,
    "==": lambda a, b: int(a == b),
    "!=": lambda a, b: int(a != b),
    "<": lambda a, b: int(a < b),
    "<=": lambda a, b: int(a <= b),
    ">": lambda a, b: int(a > b),
    ">=": lambda a, b: int(a >= b),
    "&": lambda a, b: int(a) & int(b),
    "|": lambda a, b: int(a) | int(b),
    "^": lambda a, b: int(a) ^ int(b),
    "<<": lambda a, b: int(a) << int(b),
    ">>": lambda a, b: int(a) >> int(b),
    "&&": lambda a, b: int(bool(a) and bool(b)),
    "||": lambda a, b: int(bool(a) or bool(b)),
}
UNARY = {
    "!": lambda a: int(not a),
    "neg": lambda a: -a,
    "int": int,
    "popcount": lambda a: bin(int(a)).count("1"),
}


def bits_used(expression) -> list[int]:
    """The classical bits an expression reads.

    Raises:
        ValueError: If it is not a valid expression.
    """
    try:
        kind, *rest = expression
        if kind == "const" and len(rest) == 1:
            return []
        if kind == "bit" and len(rest) == 1 and rest[0] >= 0:
            return [int(rest[0])]
        if kind == "bits" and len(rest) == 1 and all(i >= 0 for i in rest[0]):
            return [int(i) for i in rest[0]]
        if kind in BINARY and len(rest) == 2:
            return bits_used(rest[0]) + bits_used(rest[1])
        if kind in UNARY and len(rest) == 1:
            return bits_used(rest[0])
    except TypeError:
        pass
    raise ValueError(f"not a classical expression: {expression!r}")


def evaluate(expression, bits: Sequence[int]):
    """The value of ``expression`` for the values of the classical bits."""
    kind, *rest = expression
    if kind == "const":
        return rest[0]
    if kind == "bit":
        return bits[rest[0]]
    if kind == "bits":
        return sum(bits[i] << position for position, i in enumerate(rest[0]))
    if kind in BINARY:
        a, b = evaluate(rest[0], bits), evaluate(rest[1], bits)
        try:
            return BINARY[kind](a, b)
        except ZeroDivisionError:
            raise ValueError("division by zero in a classical expression") from None
    return UNARY[kind](evaluate(rest[0], bits))
