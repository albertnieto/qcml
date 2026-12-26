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

"""Draw a circuit as text.

Each horizontal line is a qubit and time runs from left to right. ``●`` marks a
control: the gate it is joined to acts only when that qubit is 1.
"""

from __future__ import annotations

import numpy as np

from qcml.circuits import Circuit, Parameter

__all__ = ["draw_circuit"]

_TWO_QUBIT = {
    "cx": ("●", "X"),
    "cz": ("●", "●"),
    "swap": ("×", "×"),
    "ccx": ("●", "●", "X"),
}
_CONTROLLED_ROTATION = {"crz": "RZ", "cp": "P", "cu": "U"}


def _number(value) -> str:
    if isinstance(value, Parameter):
        scale = {1.0: "", -1.0: "-"}.get(value.scale, f"{value.scale:.3g}")
        offset = f"{value.offset:+.3g}" if value.offset else ""
        return f"{scale}θ{value.index}{offset}"
    if np.ndim(value):
        return "…"  # one value per circuit of a batch
    return f"{float(value):.3g}"


def _call(name: str, values) -> str:
    if not values:
        return name
    return f"{name}({','.join(_number(v) for v in values)})"


def _condition(expression) -> str:
    """A classical expression, see :mod:`qcml.circuits.classical`."""
    op, *args = expression
    if op == "bit":
        return f"c{args[0]}"
    if op == "bits":
        return f"c[{','.join(str(i) for i in args[0])}]"
    if op == "const":
        return str(args[0])
    if len(args) == 1:
        inside = _condition(args[0])
        return f"!{inside}" if op == "!" else f"{op}({inside})"
    return f"({_condition(args[0])}{op}{_condition(args[1])})"


def _labels(name: str, qubits: tuple, values: tuple) -> dict[int, str]:
    """What to write on each qubit the gate acts on."""
    if name in _TWO_QUBIT:
        return dict(zip(qubits, _TWO_QUBIT[name], strict=True))
    if name in _CONTROLLED_ROTATION:
        target = _call(_CONTROLLED_ROTATION[name], values)
        return {qubits[0]: "●", qubits[1]: target}
    if name == "controlled":
        count, inner, *rest = values
        labels = dict.fromkeys(qubits[:count], "●")
        if inner == "gphase":
            labels[qubits[count - 1]] = _call("PHASE", rest)
            return labels
        return labels | _labels(inner, qubits[count:], tuple(rest))
    if name == "pauli_rot":
        angle, word = values
        return {
            q: _call(f"R{letter}", [angle])
            for q, letter in zip(qubits, word, strict=True)
        }
    if name in ("unitary", "amplitudes"):
        letter = "U" if name == "unitary" else "ψ"
        return {q: f"{letter}[{k}]" for k, q in enumerate(qubits)}
    if name == "barrier":
        return dict.fromkeys(qubits, "░")
    if name == "reset":
        return {qubits[0]: "|0>"}
    if name == "measure":
        return {qubits[0]: f"M→c{values[0]}"}
    if name == "gphase":
        return {0: _call("PHASE", values)}
    label = _call(name.upper(), values)
    return dict.fromkeys(qubits, label)


def _marks(gates, n_qubits: int):
    """``(labels, joined, uses bits)`` for every gate, blocks written out."""
    for name, qubits, *values in gates:
        if name in ("if", "while"):
            expression, *blocks = values
            heads = [f"{name.upper()} {_condition(expression)}", "ELSE"]
            for head, block in zip(heads, blocks, strict=False):
                if block or head != "ELSE":
                    yield dict.fromkeys(range(n_qubits), head), True, True
                    yield from _marks(block, n_qubits)
            yield dict.fromkeys(range(n_qubits), "END"), True, True
        elif name == "set":
            text = f"c{values[0]}={_condition(values[1])}"
            yield {0: text}, False, True
        else:
            labels = _labels(name, qubits, tuple(values))
            yield labels, name != "barrier", name == "measure"


def _columns(circuit: Circuit) -> list[tuple[dict, set]]:
    """Put each gate in the first column where its stretch of qubits is free."""
    columns: list[tuple[dict, set]] = []
    free = [0] * circuit.n_qubits  # first free column of each qubit
    after_bits = 0  # gates that use classical bits keep their order
    for labels, joined, uses_bits in _marks(circuit.gates, circuit.n_qubits):
        low, high = min(labels), max(labels)
        span = range(low, high + 1)
        at = max(free[q] for q in span)
        if uses_bits:
            at = max(at, after_bits)
            after_bits = at + 1
        if at >= len(columns):
            columns += [({}, set()) for _ in range(at + 1 - len(columns))]
        cells, links = columns[at]
        for q in span:
            free[q] = at + 1
            cells[q] = labels.get(q, "┼" if joined else "─")
        if joined:
            links.update(range(low, high))
    return columns


def draw_circuit(circuit: Circuit, width: int = 100) -> str:
    """A text picture of a circuit.

    Parameters are written ``θ0``, ``θ1`` and so on. The gates of an ``if`` or
    ``while`` block stand between its name and ``END``.

    Args:
        circuit: Any circuit.
        width: Longest line, in characters; longer circuits continue below.

    Returns:
        The picture, to be shown with ``print``.

    Raises:
        ValueError: If ``width`` is below 20.

    Examples:
        >>> from qcml.circuits import Circuit
        >>> from qcml.visualization import draw_circuit
        >>> print(draw_circuit(Circuit(2, [("h", (0,)), ("cx", (0, 1))])))
        q0: ─H─●─
               │
        q1: ───X─
    """
    if width < 20:
        raise ValueError(f"width must be at least 20, got {width!r}")
    n = circuit.n_qubits
    names = [f"q{q}: ".ljust(len(f"q{n - 1}: ")) for q in range(n)]
    margin = len(names[0])

    blocks: list[list] = [[]]
    used = margin + 1
    for cells, links in _columns(circuit):
        size = max(len(label) for label in cells.values())
        if blocks[-1] and used + size + 1 > width:
            blocks.append([])
            used = margin + 1
        blocks[-1].append((cells, links, size))
        used += size + 1

    def draw(block) -> str:
        lines = []
        for q in range(n):
            row = "".join(
                cells.get(q, "").center(size, "─") + "─" for cells, _, size in block
            )
            lines.append(names[q] + "─" + row)
            if q < n - 1:
                gap = "".join(
                    ("│" if q in links else " ").center(size) + " "
                    for _, links, size in block
                )
                lines.append((" " * (margin + 1) + gap).rstrip())
        return "\n".join(lines)

    return "\n\n".join(draw(block) for block in blocks)
