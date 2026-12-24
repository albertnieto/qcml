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

"""Write a :class:`Circuit` as OpenQASM 3 text, and read such text back.

The reader expands gate definitions, modifiers, fixed ``for`` loops and
subroutines into plain gates. Statements that need a measurement result, hardware
timing or code outside the program are refused with a ``ValueError`` naming the
line. Qubit ``q[i]`` of the first register is qcml's qubit ``i``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

import numpy as np

from qcml.circuits.ir import Circuit, Parameter, _inverse

__all__ = ["from_openqasm3", "to_openqasm3"]

# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #

_PLAIN = frozenset(
    [
        "h",
        "x",
        "y",
        "z",
        "s",
        "t",
        "rx",
        "ry",
        "rz",
        "p",
        "cx",
        "cz",
        "swap",
        "ccx",
        "crz",
        "cp",
    ]
)


def _number(value) -> str:
    if isinstance(value, Parameter):
        raise ValueError("bind the parameters before writing OpenQASM")
    return repr(float(value))


def _call(name: str, *values) -> str:
    return f"{name}({', '.join(_number(v) for v in values)})" if values else name


def _lines(name: str, qubits: tuple, values: tuple) -> list[tuple[str, tuple]]:
    """One gate as ``(call, qubits)`` pairs using only standard OpenQASM gates."""
    if name in _PLAIN:
        return [(_call(name, *values), qubits)]
    if name == "cu":
        return [(_call("cu", *values, 0.0), qubits)]
    if name == "gphase":
        return [(_call("gphase", *values), ())]
    if name == "u":
        # OpenQASM's U has an extra phase exp(i theta / 2), taken out again here.
        return [
            (_call("U", *values), qubits),
            (_call("gphase", -values[0] / 2), ()),
        ]
    if name in ("rxx", "ryy", "rzz"):
        return _lines("pauli_rot", qubits, (values[0], name[1:].upper()))
    if name == "pauli_rot":
        angle, word = values
        active = [(q, p) for q, p in zip(qubits, word, strict=True) if p != "I"]
        if not active:
            return [(_call("gphase", -angle / 2), ())]
        enter = [("h", (q,)) for q, p in active if p == "X"]
        enter += [(_call("rx", np.pi / 2), (q,)) for q, p in active if p == "Y"]
        leave = [("h", (q,)) for q, p in active if p == "X"]
        leave += [(_call("rx", -np.pi / 2), (q,)) for q, p in active if p == "Y"]
        wires = [q for q, _ in active]
        ladder = [("cx", pair) for pair in zip(wires[:-1], wires[1:], strict=True)]
        middle = [(_call("rz", angle), (wires[-1],))]
        return enter + ladder + middle + ladder[::-1] + leave
    if name == "controlled":
        n_controls, inner, *rest = values
        return [
            (f"ctrl({n_controls}) @ {call}", qubits[:n_controls] + targets)
            for call, targets in _lines(inner, qubits[n_controls:], tuple(rest))
        ]
    raise ValueError(f"{name!r} cannot be written as OpenQASM yet")


def to_openqasm3(circuit: Circuit) -> str:
    """``circuit`` as OpenQASM 3 text using the standard gate library.

    Args:
        circuit: A circuit with all values filled in (see :meth:`Circuit.bind`).

    Raises:
        ValueError: If the circuit has parameters, or contains ``unitary`` or
            ``amplitudes``.

    Example:
        >>> from qcml.circuits import Circuit, to_openqasm3
        >>> print(to_openqasm3(Circuit(2, [("h", (0,)), ("cx", (0, 1))])))
        OPENQASM 3.0;
        include "stdgates.inc";
        qubit[2] q;
        h q[0];
        cx q[0], q[1];
        <BLANKLINE>
    """
    out = [
        "OPENQASM 3.0;",
        'include "stdgates.inc";',
        f"qubit[{circuit.n_qubits}] q;",
    ]
    for name, qubits, *values in circuit.gates:
        for call, targets in _lines(name, qubits, tuple(values)):
            operands = ", ".join(f"q[{q}]" for q in targets)
            out.append(f"{call} {operands};" if operands else f"{call};")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- #
# Reading: tokens
# --------------------------------------------------------------------------- #

_TOKEN = re.compile(
    r"""(?P<skip>\s+|//[^\n]*|/\*.*?\*/)
    |(?P<number>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)
    |(?P<name>\$\d+|[^\W\d]\w*)
    |(?P<string>"[^"\n]*")
    |(?P<symbol>->|\*\*|\+\+|\+=|-=|\*=|/=|==|!=|<=|>=|.)""",
    re.DOTALL | re.VERBOSE,
)


def _tokenize(text: str) -> list[tuple[str, str, int]]:
    tokens, line = [], 1
    for match in _TOKEN.finditer(text):
        kind, value = match.lastgroup, match.group()
        if kind != "skip":
            tokens.append((kind, value, line))
        line += value.count("\n")
    return tokens


def _fail(line: int, message: str):
    raise ValueError(f"line {line}: {message}")


# --------------------------------------------------------------------------- #
# Reading: statements
# --------------------------------------------------------------------------- #

_MAX_GATES = 1_000_000  # a short program must not be able to fill the memory
_TYPES = frozenset({"int", "uint", "float", "angle", "bool"})
_NEEDS_MEASUREMENT = "needs mid-circuit measurement, planned for qcml 0.5"
_HARDWARE = "is a hardware pulse or timing statement, planned for qcml 0.9"
_REFUSED = {
    **dict.fromkeys(["if", "else", "while", "reset", "switch"], _NEEDS_MEASUREMENT),
    **dict.fromkeys(
        ["defcal", "defcalgrammar", "cal", "delay", "box", "duration", "stretch"],
        _HARDWARE,
    ),
    **dict.fromkeys(
        ["extern", "return", "array", "complex", "output", "pragma"],
        "is not supported",
    ),
}


class _Parser:
    """Turns tokens into statements ``(line, kind, ...)``."""

    def __init__(self, text: str) -> None:
        self.tokens = _tokenize(text)
        self.position = 0

    @property
    def line(self) -> int:
        index = min(self.position, len(self.tokens) - 1)
        return self.tokens[index][2] if self.tokens else 1

    def peek(self) -> str | None:
        if self.position < len(self.tokens):
            return self.tokens[self.position][1]
        return None

    def take(self, expected: str | None = None) -> str:
        found = self.peek()
        if found is None or (expected is not None and found != expected):
            # Report the line of the last complete token.
            line = self.tokens[self.position - 1][2] if self.position else 1
            _fail(line, f"expected {expected or 'more input'!r}, found {found!r}")
        self.position += 1
        return found

    def accept(self, value: str) -> bool:
        if self.peek() == value:
            self.position += 1
            return True
        return False

    def name(self) -> str:
        if self.position >= len(self.tokens) or self.tokens[self.position][0] != "name":
            _fail(self.line, f"expected a name, found {self.peek()!r}")
        return self.take()

    def program(self) -> list:
        if self.accept("OPENQASM"):
            version = self.take()
            if version.split(".")[0] != "3":
                _fail(self.line, f"only OpenQASM 3 is read, got version {version}")
            self.take(";")
        statements = []
        while self.peek() is not None:
            statements.append(self.statement())
        return statements

    def block(self) -> list:
        if not self.accept("{"):
            return [self.statement()]
        statements = []
        while not self.accept("}"):
            statements.append(self.statement())
        return statements

    def size(self):
        if not self.accept("["):
            return None
        value = self.expression()
        self.take("]")
        return value

    def names(self) -> list[str]:
        names = [self.name()]
        while self.accept(","):
            names.append(self.name())
        return names

    def statement(self) -> tuple:
        line, word = self.line, self.peek()
        if word in _REFUSED:
            _fail(line, f"'{word}' {_REFUSED[word]}")
        if self.accept("include"):
            file = self.take()
            self.take(";")
            return (line, "include", file.strip('"'))
        if word in ("qubit", "qreg"):
            self.take()
            size = self.size() if word == "qubit" else None
            name = self.name()
            size = self.size() if word == "qreg" else size
            self.take(";")
            return (line, "qubits", name, size)
        if word in ("bit", "creg"):
            self.take()
            self.size()
            self.name()
            self.size()
            value = self.value() if self.accept("=") else None
            self.take(";")
            if value and value[0] == "measure":
                return (line, "measure", value[1])
            return (line, "nothing")
        if word == "const" or word in _TYPES:
            operator = "const" if self.accept("const") else "declare"
            kind = self.take()
            self.size()
            name = self.name()
            self.take("=")
            value = self.value()
            self.take(";")
            return (line, "assign", name, operator, value, kind)
        if self.accept("let"):
            name = self.name()
            self.take("=")
            parts = [self.expression()]
            while self.accept("++"):
                parts.append(self.expression())
            self.take(";")
            return (line, "alias", name, parts)
        if self.accept("input"):
            if self.take() not in _TYPES:
                _fail(line, "an input must be a number")
            self.size()
            name = self.name()
            self.take(";")
            return (line, "input", name)
        if self.accept("barrier"):
            while self.peek() != ";":
                self.take()
            self.take(";")
            return (line, "nothing")
        if self.accept("measure"):
            operand = self.expression()
            if self.accept("->"):
                self.expression()
            self.take(";")
            return (line, "measure", operand)
        if self.accept("gate"):
            name = self.name()
            params = []
            if self.accept("("):
                params = [] if self.peek() == ")" else self.names()
                self.take(")")
            qubits = self.names()
            if self.peek() != "{":
                self.take("{")
            return (line, "gate", name, params, qubits, self.block())
        if self.accept("def"):
            return self.subroutine(line)
        if self.accept("for"):
            kind = self.take()
            self.size()
            variable = self.name()
            self.take("in")
            values = self.iterable()
            return (line, "for", variable, kind, values, self.block())
        return self.call_or_assignment(line)

    def subroutine(self, line: int) -> tuple:
        name = self.name()
        self.take("(")
        arguments = []
        while not self.accept(")"):
            kind = self.take()
            size = self.size()
            if kind != "qubit" and kind not in _TYPES:
                _fail(line, f"unsupported argument type {kind!r}")
            arguments.append((kind, self.name(), size))
            self.accept(",")
        if self.peek() != "{":
            _fail(line, "a subroutine with a return value is not supported")
        return (line, "def", name, arguments, self.block())

    def iterable(self):
        if self.accept("{"):
            values = [self.expression()]
            while self.accept(","):
                values.append(self.expression())
            self.take("}")
            return ("set", values)
        self.take("[")
        parts = [self.expression()]
        while self.accept(":"):
            parts.append(self.expression())
        self.take("]")
        if len(parts) not in (2, 3):
            _fail(self.line, "a range is [start:stop] or [start:step:stop]")
        return ("range", parts)

    def call_or_assignment(self, line: int) -> tuple:
        modifiers = []
        while self.peek() in ("ctrl", "negctrl", "inv", "pow"):
            kind = self.take()
            argument = None
            if self.accept("("):
                argument = self.expression()
                self.take(")")
            self.take("@")
            modifiers.append((kind, argument))
        name = self.name()
        if not modifiers and self.peek() in ("[", "=", "+=", "-=", "*=", "/="):
            self.size()
            operator = self.take()
            value = self.value()
            self.take(";")
            if value[0] == "measure":
                return (line, "measure", value[1])
            return (line, "assign", name, operator, value, None)
        arguments = []
        if self.accept("("):
            while not self.accept(")"):
                arguments.append(self.expression())
                self.accept(",")
        operands = []
        while not self.accept(";"):
            operands.append(self.expression())
            if not self.accept(",") and self.peek() != ";":
                self.take(";")
        return (line, "call", modifiers, name, arguments, operands)

    def value(self):
        if self.accept("measure"):
            return ("measure", self.expression())
        return self.expression()

    # Expressions, from weakest to strongest binding.
    def expression(self):
        left = self.term()
        while self.peek() in ("+", "-"):
            left = (self.take(), left, self.term())
        return left

    def term(self):
        left = self.unary()
        while self.peek() in ("*", "/", "%"):
            left = (self.take(), left, self.unary())
        return left

    def unary(self):
        if self.accept("-"):
            return ("negate", self.unary())
        base = self.primary()
        if self.accept("**"):
            return ("**", base, self.unary())
        return base

    def primary(self):
        if self.accept("("):
            inner = self.expression()
            self.take(")")
            return inner
        if self.position >= len(self.tokens):
            self.take()
        kind, text, line = self.tokens[self.position]
        self.position += 1
        if kind == "number":
            return ("number", float(text) if re.search(r"[.eE]", text) else int(text))
        if kind != "name":
            _fail(line, f"expected a value, found {text!r}")
        if text in _TYPES and self.peek() == "[":
            self.size()  # the number of bits of a cast such as float[64](x)
        if self.accept("("):
            arguments = []
            while not self.accept(")"):
                arguments.append(self.expression())
                self.accept(",")
            return ("function", text, arguments)
        if self.accept("["):
            return ("index", text, self.index())
        return ("name", text)

    def index(self):
        """What stands between ``[`` and ``]``: one number, a range or a set."""
        if self.peek() == "{":
            index = self.iterable()
        else:
            parts = [self.expression()]
            while self.accept(":"):
                parts.append(self.expression())
            if len(parts) > 3:
                _fail(self.line, "a range is [start:stop] or [start:step:stop]")
            index = parts[0] if len(parts) == 1 else ("range", parts)
        self.take("]")
        return index


# --------------------------------------------------------------------------- #
# Reading: values. A value is a number, or a Parameter that may only be scaled
# and shifted, because a gate value is ``scale * params[index] + offset``.
# --------------------------------------------------------------------------- #

_CONSTANTS = {
    "pi": math.pi,
    "π": math.pi,
    "tau": math.tau,
    "τ": math.tau,
    "euler": math.e,
    "ℇ": math.e,
    "true": 1,
    "false": 0,
}
_FUNCTIONS = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "arcsin": math.asin,
    "arccos": math.acos,
    "arctan": math.atan,
    "exp": math.exp,
    "log": math.log,
    "sqrt": math.sqrt,
    "floor": math.floor,
    "ceiling": math.ceil,
    "mod": math.fmod,
    "pow": math.pow,
}


def _arithmetic(line: int, operator: str, a, b):
    symbolic = isinstance(a, Parameter) or isinstance(b, Parameter)
    if not symbolic:
        if operator == "/":
            if isinstance(a, int) and isinstance(b, int):
                return int(a / b)  # OpenQASM divides integers as integers
            return a / b
        return {
            "+": lambda: a + b,
            "-": lambda: a - b,
            "*": lambda: a * b,
            "%": lambda: (
                int(math.fmod(a, b))
                if isinstance(a, int) and isinstance(b, int)
                else math.fmod(a, b)
            ),
            "**": lambda: a**b,
        }[operator]()
    if operator == "-":
        return _arithmetic(line, "+", a, -b)
    if isinstance(a, Parameter) and isinstance(b, Parameter):
        if operator == "+" and a.index == b.index:
            return Parameter(a.index, a.scale + b.scale, a.offset + b.offset)
        _fail(line, "an expression may use one input parameter, only linearly")
    parameter, number = (a, b) if isinstance(a, Parameter) else (b, a)
    index, scale, offset = parameter.index, parameter.scale, parameter.offset
    if operator == "+":
        return Parameter(index, scale, offset + number)
    if operator == "*":
        return Parameter(index, scale * number, offset * number)
    if operator == "/" and parameter is a:
        return Parameter(index, scale / number, offset / number)
    _fail(line, "a parameter can only be scaled and shifted")


def _cast(line: int, kind: str, value):
    """``value`` as the OpenQASM type ``kind``; the type decides how ``/`` works."""
    if isinstance(value, Parameter):
        if kind not in ("float", "angle"):
            _fail(line, f"an input parameter cannot become {kind!r}")
        return value
    if kind in ("float", "angle"):
        return float(value)
    return int(bool(value)) if kind == "bool" else int(value)


# --------------------------------------------------------------------------- #
# Reading: standard gates, as lists of qcml gates
# --------------------------------------------------------------------------- #

# name -> (number of values, number of qubits)
_STANDARD = {
    **dict.fromkeys(["x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "id"], (0, 1)),
    **dict.fromkeys(["p", "rx", "ry", "rz", "phase", "u1"], (1, 1)),
    "u2": (2, 1),
    "u3": (3, 1),
    **dict.fromkeys(["cx", "CX", "cy", "cz", "ch", "swap"], (0, 2)),
    **dict.fromkeys(["cp", "cphase", "crx", "cry", "crz"], (1, 2)),
    "cu": (4, 2),
    **dict.fromkeys(["ccx", "cswap"], (0, 3)),
}
_BUILT_IN = {"U": (3, 1), "gphase": (1, 0)}


def _phase(angle) -> list[tuple]:
    if not isinstance(angle, Parameter) and angle == 0:
        return []
    return [("gphase", (), angle)]


def _standard_gate(line: int, name: str, values: list, q: Sequence[int]) -> list:
    """The standard gate ``name`` as qcml gates, exactly including phases."""

    def times(factor, value):
        return _arithmetic(line, "*", value, factor)

    def plus(a, b):
        return _arithmetic(line, "+", a, b)

    if name in ("x", "y", "z", "h", "s", "t", "cz", "swap", "ccx"):
        return [(name, tuple(q))]
    if name in ("p", "rx", "ry", "rz", "cp", "crz"):
        return [(name, tuple(q), *values)]
    if name in ("cx", "CX"):
        return [("cx", tuple(q))]
    if name in ("phase", "u1"):
        return [("p", tuple(q), *values)]
    if name == "cphase":
        return [("cp", tuple(q), *values)]
    if name == "id":
        return []
    if name in ("sdg", "tdg"):
        return [("p", tuple(q), -math.pi / (2 if name == "sdg" else 4))]
    if name == "sx":
        return [("rx", tuple(q), math.pi / 2), *_phase(math.pi / 4)]
    if name in ("cy", "ch", "cswap", "crx", "cry"):
        return [("controlled", tuple(q), 1, name[1:], *values)]
    if name == "cu":
        theta, phi, lam, gamma = values
        extra = [] if not _phase(gamma) else [("p", (q[0],), gamma)]
        return [*extra, ("cu", tuple(q), theta, phi, lam)]
    if name == "U":
        # OpenQASM 3 defines U as exp(i theta / 2) times the usual u gate.
        return [("u", tuple(q), *values), *_phase(times(0.5, values[0]))]
    if name == "u2":
        phi, lam = values
        phase = _phase(times(-0.5, plus(phi, lam)))
        return [("u", tuple(q), math.pi / 2, phi, lam), *phase]
    if name == "u3":
        theta, phi, lam = values
        return [("u", tuple(q), *values), *_phase(times(-0.5, plus(phi, lam)))]
    return _phase(values[0])  # gphase


# --------------------------------------------------------------------------- #
# Reading: modifiers
# --------------------------------------------------------------------------- #


def _inverted(gates: list) -> list:
    return [_inverse(g[0], g[1], g[2:]) for g in reversed(gates)]


def _controlled(gates: list, controls: tuple) -> list:
    out = []
    for name, qubits, *values in gates:
        n = len(controls)
        if name == "controlled":
            n, name, values = n + values[0], values[1], values[2:]
        out.append(("controlled", controls + qubits, n, name, *values))
    return out


def _fraction(line: int, gate: tuple, k: float) -> list:
    """``gate`` to a power ``k`` that is not a whole number."""
    name, qubits, *values = gate
    # The principal root: first bring the angle back into one turn, which is
    # (-pi, pi] for a phase and (-2 pi, 2 pi] for a rotation.
    turn = None
    if name in ("p", "cp", "gphase"):
        turn = math.tau
    elif name in ("rx", "ry", "rz", "crz", "rxx", "ryy", "rzz", "pauli_rot"):
        turn = 2 * math.tau
    if turn:
        if isinstance(values[0], Parameter):
            _fail(line, "pow with a fraction of an input parameter is not supported")
        angle = turn / 2 - (turn / 2 - values[0]) % turn
        return [(name, qubits, angle * k, *values[1:])]
    if name in ("x", "y"):
        return [(f"r{name}", qubits, math.pi * k), ("gphase", (), math.pi * k / 2)]
    if name in ("z", "s", "t"):
        return [("p", qubits, math.pi * k / {"z": 1, "s": 2, "t": 4}[name])]
    _fail(line, f"pow({k}) of {name!r} is not supported")


def _power(line: int, gates: list, k) -> list:
    if isinstance(k, Parameter):
        _fail(line, "pow needs a fixed number")
    if float(k).is_integer():
        if len(gates) * abs(k) > _MAX_GATES:
            _fail(line, f"pow({k}) makes too many gates (limit {_MAX_GATES})")
        base = gates if k >= 0 else _inverted(gates)
        return base * abs(int(k))
    if len(gates) > 1:
        _fail(line, f"pow({k}) of a gate made of several gates is not supported")
    return [new for gate in gates for new in _fraction(line, gate, k)]


# --------------------------------------------------------------------------- #
# Reading: running the statements
# --------------------------------------------------------------------------- #


class _Reader:
    def __init__(self) -> None:
        self.gates: list[tuple] = []
        self.n_qubits = 0
        self.n_inputs = 0
        self.definitions: dict[str, tuple] = {}
        self.subroutines: dict[str, tuple] = {}
        self.standard = False
        self.measured: set[int] = set()
        self.depth = 0
        self.constants: dict = {}
        self.physical = 0  # one more than the highest "$n" qubit used

    def evaluate(self, line: int, node, scope: dict):
        kind = node[0]
        if kind == "number":
            return node[1]
        if kind == "name":
            name = node[1]
            if name in scope and not isinstance(scope[name], list):
                return scope[name]
            if name in _CONSTANTS:
                return _CONSTANTS[name]
            _fail(line, f"unknown name {name!r}")
        if kind == "negate":
            return -self.evaluate(line, node[1], scope)
        if kind == "function":
            arguments = [self.evaluate(line, a, scope) for a in node[2]]
            if node[1] in _TYPES and len(arguments) == 1:
                return _cast(line, node[1], arguments[0])
            if node[1] not in _FUNCTIONS:
                _fail(line, f"unknown function {node[1]!r}")
            if any(isinstance(a, Parameter) for a in arguments):
                _fail(line, "a parameter can only be scaled and shifted")
            return _FUNCTIONS[node[1]](*arguments)
        if kind in ("+", "-", "*", "/", "%", "**"):
            a = self.evaluate(line, node[1], scope)
            b = self.evaluate(line, node[2], scope)
            return _arithmetic(line, kind, a, b)
        _fail(line, "expected a number")

    def qubits(self, line: int, node, scope: dict) -> list[int]:
        """The qubits an operand stands for."""
        if node[0] == "name" and node[1].startswith("$"):
            if self.n_qubits:
                _fail(line, "physical qubits cannot be mixed with declared ones")
            number = int(node[1][1:])
            self.physical = max(self.physical, number + 1)
            return [number]
        if node[0] not in ("name", "index"):
            _fail(line, "expected a qubit")
        register = scope.get(node[1])
        if not isinstance(register, list):
            _fail(line, f"unknown qubit {node[1]!r}")
        if node[0] == "name":
            return register

        def pick(value):
            if not -len(register) <= value < len(register):
                _fail(line, f"index {value} is out of range for {node[1]!r}")
            return register[value]

        index = node[2]
        if index[0] == "set":
            return [pick(self.evaluate(line, i, scope)) for i in index[1]]
        if index[0] == "range":
            return [pick(i) for i in self.span(line, index[1], scope)]
        return [pick(self.evaluate(line, index, scope))]

    def span(self, line: int, parts: list, scope: dict) -> range:
        """``[start:stop]`` or ``[start:step:stop]``; the stop is included."""
        values = [self.evaluate(line, p, scope) for p in parts]
        start, step, stop = values if len(values) == 3 else (values[0], 1, values[1])
        return range(start, stop + (1 if step > 0 else -1), step)

    def run(self, statements: list, scope: dict) -> None:
        for statement in statements:
            line, kind, *rest = statement
            try:
                getattr(self, f"do_{kind}")(line, scope, *rest)
            except (ValueError, ZeroDivisionError, TypeError) as error:
                if str(error).startswith("line "):
                    raise
                raise ValueError(f"line {line}: {error}") from error

    def do_nothing(self, line, scope) -> None:
        pass

    def do_include(self, line, scope, file) -> None:
        if file != "stdgates.inc":
            _fail(line, f"only stdgates.inc can be included, not {file!r}")
        self.standard = True

    def do_qubits(self, line, scope, name, size) -> None:
        if self.physical:
            _fail(line, "physical qubits cannot be mixed with declared ones")
        count = 1 if size is None else self.evaluate(line, size, scope)
        scope[name] = list(range(self.n_qubits, self.n_qubits + count))
        self.n_qubits += count

    def do_alias(self, line, scope, name, parts) -> None:
        scope[name] = [q for part in parts for q in self.qubits(line, part, scope)]

    def do_input(self, line, scope, name) -> None:
        scope[name] = Parameter(self.n_inputs)
        self.n_inputs += 1

    def do_assign(self, line, scope, name, operator, node, kind) -> None:
        value = self.evaluate(line, node, scope)
        if operator not in ("const", "declare", "="):
            if name not in scope:
                _fail(line, f"unknown name {name!r}")
            value = _arithmetic(line, operator[0], scope[name], value)
        if kind is None and name in scope:  # keep the type it was declared with
            kind = "float" if isinstance(scope[name], float) else "int"
        if kind is not None and not (kind == "int" and isinstance(value, Parameter)):
            value = _cast(line, kind, value)
        scope[name] = value
        if operator == "const" and self.depth == 0:
            self.constants[name] = value

    def do_measure(self, line, scope, operand) -> None:
        self.measured.update(self.qubits(line, operand, scope))

    def do_gate(self, line, scope, name, params, qubits, body) -> None:
        if name in self.definitions or (self.standard and name in _STANDARD):
            _fail(line, f"gate {name!r} is already defined")
        # A body sees only the gates defined before it, so it cannot call itself.
        self.definitions[name] = (params, qubits, body, dict(self.definitions))

    def do_def(self, line, scope, name, arguments, body) -> None:
        self.subroutines[name] = (arguments, body, scope)

    def do_for(self, line, scope, variable, kind, iterable, body) -> None:
        form, parts = iterable
        if form == "range":
            values = self.span(line, parts, scope)
        else:
            values = [self.evaluate(line, p, scope) for p in parts]
        if len(values) > _MAX_GATES:
            _fail(line, f"the loop runs too many times (limit {_MAX_GATES})")
        for value in values:
            scope[variable] = _cast(line, kind, value)
            self.run(body, scope)

    def do_call(self, line, scope, modifiers, name, arguments, operands) -> None:
        if name in self.subroutines:
            if modifiers:
                _fail(line, "a subroutine cannot take modifiers")
            self.call_subroutine(line, scope, name, arguments + operands)
            return
        values = [self.evaluate(line, a, scope) for a in arguments]
        if name in _BUILT_IN:
            n_values, n_qubits = _BUILT_IN[name]
        elif name in self.definitions:
            params, names, _, _ = self.definitions[name]
            n_values, n_qubits = len(params), len(names)
        elif self.standard and name in _STANDARD:
            n_values, n_qubits = _STANDARD[name]
        else:
            _fail(line, f"unknown gate {name!r}")
        if len(values) != n_values:
            _fail(line, f"{name!r} takes {n_values} value(s), got {len(values)}")

        # How many control qubits each modifier takes, from left to right.
        counts = [
            (1 if a is None else self.evaluate(line, a, scope))
            if kind in ("ctrl", "negctrl")
            else 0
            for kind, a in modifiers
        ]
        n_controls = sum(counts)
        if len(operands) != n_controls + n_qubits:
            _fail(
                line,
                f"{name!r} needs {n_controls + n_qubits} qubit(s), got {len(operands)}",
            )
        registers = [self.qubits(line, o, scope) for o in operands]
        lengths = {len(r) for r in registers if len(r) > 1}
        if len(lengths) > 1:
            _fail(line, "registers used together must have the same size")
        for i in range(lengths.pop() if lengths else 1):
            wires = [r[i] if len(r) > 1 else r[0] for r in registers]
            if len(set(wires)) != len(wires):
                _fail(line, f"{name!r} repeats a qubit")
            if self.measured.intersection(wires):
                _fail(line, "a qubit is used after it was measured")
            gates = self.expand(line, name, values, wires[n_controls:])
            start = n_controls
            for (kind, argument), count in zip(
                reversed(modifiers), reversed(counts), strict=True
            ):
                if kind == "inv":
                    gates = _inverted(gates)
                elif kind == "pow":
                    gates = _power(line, gates, self.evaluate(line, argument, scope))
                else:
                    start -= count
                    controls = tuple(wires[start : start + count])
                    gates = _controlled(gates, controls)
                    if kind == "negctrl":
                        flips = [("x", (c,)) for c in controls]
                        gates = flips + gates + flips
            self.gates.extend(gates)
            if len(self.gates) > _MAX_GATES:
                _fail(line, f"the program makes too many gates (limit {_MAX_GATES})")

    def expand(self, line, name, values, wires) -> list:
        """The qcml gates of one gate call, without modifiers."""
        if name not in self.definitions:
            return _standard_gate(line, name, values, wires)
        params, names, body, visible = self.definitions[name]
        angles = [_cast(line, "angle", v) for v in values]
        local = {**self.constants, **dict(zip(params, angles, strict=True))}
        local.update({n: [w] for n, w in zip(names, wires, strict=True)})
        saved = self.gates, self.definitions, self.measured
        self.gates, self.definitions, self.measured = [], visible, set()
        try:
            self.run(body, local)
            return self.gates
        finally:
            self.gates, self.definitions, self.measured = saved

    def call_subroutine(self, line, scope, name, given) -> None:
        arguments, body, outer = self.subroutines[name]
        if len(given) != len(arguments):
            _fail(line, f"{name!r} takes {len(arguments)} argument(s)")
        local = dict(outer)
        for (kind, argument, size), node in zip(arguments, given, strict=True):
            if kind == "qubit":
                register = self.qubits(line, node, scope)
                expected = 1 if size is None else self.evaluate(line, size, scope)
                if len(register) != expected:
                    _fail(line, f"{argument!r} needs {expected} qubit(s)")
                local[argument] = register
            else:
                local[argument] = _cast(line, kind, self.evaluate(line, node, scope))
        self.depth += 1
        if self.depth > 100:
            _fail(line, f"{name!r} calls itself without end")
        try:
            self.run(body, local)
        finally:
            self.depth -= 1


def from_openqasm3(text: str) -> Circuit:
    """Read an OpenQASM 3 program into a :class:`Circuit`.

    ``input`` values become :class:`Parameter` objects in the order declared.
    Measurements at the end are dropped.

    Args:
        text: The program.

    Returns:
        The circuit; its gates contain no definitions, loops or modifiers.

    Raises:
        ValueError: For anything that cannot be read, naming the line.

    Example:
        >>> from qcml.circuits import from_openqasm3
        >>> from_openqasm3(
        ...     'include "stdgates.inc"; qubit[2] q; h q[0]; cx q[0], q[1];'
        ... ).gates
        (('h', (0,)), ('cx', (0, 1)))
    """
    reader = _Reader()
    reader.run(_Parser(text).program(), {})
    n_qubits = reader.n_qubits or reader.physical
    if not n_qubits:
        raise ValueError("the program declares no qubit")
    circuit = Circuit(n_qubits, reader.gates)
    if circuit.n_params < reader.n_inputs:
        # A declared input that no gate uses still takes a place in ``params``.
        unused = Parameter(reader.n_inputs - 1, scale=0.0)
        circuit = Circuit(n_qubits, [*reader.gates, ("gphase", (), unused)])
    return circuit
