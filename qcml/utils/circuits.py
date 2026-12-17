# Copyright 2024 Albert Nieto

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Circuit-building helpers shared by the quantum models."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any


def _pattern_wires(wires: Sequence[Any], pattern) -> list[list[Any]]:
    w = list(wires)
    n = len(w)
    if not isinstance(pattern, str):
        return [list(p) for p in pattern]
    if pattern == "single":
        return [[x] for x in w]
    if pattern == "double":
        return [[w[i], w[i + 1]] for i in range(0, n - 1, 2)]
    if pattern == "double_odd":
        return [[w[i], w[i + 1]] for i in range(1, n - 1, 2)]
    if pattern == "chain":
        return [[w[i], w[i + 1]] for i in range(n - 1)]
    if pattern == "ring":
        if n < 2:
            return []
        if n == 2:
            return [[w[0], w[1]]]
        return [[w[i], w[(i + 1) % n]] for i in range(n)]
    if pattern == "all_to_all":
        return [[w[i], w[j]] for i in range(n) for j in range(i + 1, n)]
    raise ValueError(f"Unknown broadcast pattern {pattern!r}.")


def broadcast(
    unitary: Callable[..., Any],
    wires: Sequence[Any],
    pattern,
    parameters=None,
) -> None:
    """Apply ``unitary`` repeatedly following a wiring ``pattern``.

    Drop-in replacement for ``qml.broadcast``, which was removed from
    PennyLane. It queues exactly the same gates in the same order.

    Args:
        unitary: A PennyLane operation class, e.g. ``qml.CNOT``.
        wires: Wires the pattern is built on.
        pattern: ``"single"``, ``"double"``, ``"double_odd"``, ``"chain"``,
            ``"ring"``, ``"all_to_all"``, or an explicit list of wire groups
            such as ``[[0, 2], [1, 3]]``.
        parameters: Optional parameters, one entry per gate. An entry can be a
            scalar or a sequence of parameters for that gate.

    Example:
        >>> _pattern_wires(range(4), "ring")
        [[0, 1], [1, 2], [2, 3], [3, 0]]
    """
    sequence = _pattern_wires(wires, pattern)
    if parameters is not None and len(parameters) != len(sequence):
        raise ValueError(
            f"Pattern {pattern!r} on {len(list(wires))} wires needs "
            f"{len(sequence)} parameter sets, got {len(parameters)}."
        )
    for i, gate_wires in enumerate(sequence):
        if parameters is None:
            unitary(wires=gate_wires)
            continue
        p = parameters[i]
        args = (
            tuple(p)
            if getattr(p, "ndim", None) not in (None, 0) or isinstance(p, (list, tuple))
            else (p,)
        )
        unitary(*args, wires=gate_wires)
