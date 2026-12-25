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

The reader expands gate definitions, modifiers, loops with a fixed count and
subroutines into plain gates. What depends on a measurement result becomes
``if`` and ``while`` entries of the circuit. A measured value cannot set an
angle, an index or a non-bit variable. Hardware timing and code outside the
program are refused with a ``ValueError`` naming the line. Qubit ``q[i]`` of the
first register is qcml's qubit ``i``, and bit ``c[i]`` of the first bit register
is classical bit ``i``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from qcml.circuits.classical import BINARY
from qcml.circuits.decompose import _decompose
from qcml.circuits.ir import DYNAMIC, Circuit, Parameter, _inverse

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


def _expression(node) -> str:
    """A classical expression of a circuit as OpenQASM."""
    kind, *rest = node
    if kind == "const":
        return str(int(rest[0])) if float(rest[0]).is_integer() else repr(rest[0])
    if kind == "bit":
        return f"c[{rest[0]}]"
    if kind == "bits":
        parts = [f"int(c[{i}]) << {k}" for k, i in enumerate(rest[0])]
        return f"({' | '.join(parts)})"
    if len(rest) == 2:
        return f"({_expression(rest[0])} {kind} {_expression(rest[1])})"
    name = {"neg": "-"}.get(kind, kind)
    return f"{name}({_expression(rest[0])})"


def _holds_a_matrix(name: str, values) -> bool:
    if name == "controlled":
        return _holds_a_matrix(values[1], values[2:])
    return name in ("unitary", "amplitudes")


def _statements(gates, indent: str = "") -> list[str]:
    out = []
    for name, qubits, *values in gates:
        if _holds_a_matrix(name, values):
            # OpenQASM has no matrices: write the gates that make one.
            plain = _decompose([(name, qubits, *values)])
            out += _statements(plain, indent)
        elif name == "measure":
            out.append(f"{indent}c[{values[0]}] = measure q[{qubits[0]}];")
        elif name == "reset":
            out.append(f"{indent}reset q[{qubits[0]}];")
        elif name in ("delay", "barrier"):
            operands = ", ".join(f"q[{q}]" for q in qubits)
            call = f"delay[{float(values[0])!r}s]" if name == "delay" else name
            out.append(f"{indent}{call} {operands};")
        elif name == "set":
            out.append(f"{indent}c[{values[0]}] = {_expression(values[1])};")
        elif name in ("if", "while"):
            out.append(f"{indent}{name} ({_expression(values[0])}) {{")
            out += _statements(values[1], indent + "  ")
            if name == "if" and values[2]:
                out.append(f"{indent}}} else {{")
                out += _statements(values[2], indent + "  ")
            out.append(f"{indent}}}")
        else:
            for call, targets in _lines(name, qubits, tuple(values)):
                operands = ", ".join(f"q[{q}]" for q in targets)
                line = f"{call} {operands}" if operands else call
                out.append(f"{indent}{line};")
    return out


def to_openqasm3(circuit: Circuit) -> str:
    """``circuit`` as OpenQASM 3 text using the standard gate library.

    OpenQASM has no matrices, so ``unitary`` and ``amplitudes`` gates are
    written as the gates of :func:`~qcml.circuits.decompose.decompose`; reading
    the text back gives a longer circuit that does the same.

    Args:
        circuit: A circuit with all values filled in (see :meth:`Circuit.bind`).

    Raises:
        ValueError: If the circuit has parameters or a batch of matrices.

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
    if circuit.n_bits:
        out.append(f"bit[{circuit.n_bits}] c;")
    out += _statements(circuit.gates)
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- #
# Reading: tokens
# --------------------------------------------------------------------------- #

_TOKEN = re.compile(
    r"""(?P<skip>\s+|//[^\n]*|/\*.*?\*/)
    |(?P<number>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)
    |(?P<name>\$\d+|[^\W\d]\w*)
    |(?P<string>"[^"\n]*")
    |(?P<symbol>->|<<=|>>=|\*\*|\+\+|&&|\|\||<<|>>|\+=|-=|\*=|/=|&=|\|=|\^=
                |==|!=|<=|>=|.)""",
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

_MAX_ROUNDS = 10_000  # of a loop unrolled while reading
_MAX_GATES = 1_000_000  # a short program must not be able to fill the memory
_MAX_SIZE = 100_000  # qubits or bits
_MAX_EXPONENT = 10_000  # of a power or a shift of integers
_TYPES = frozenset({"int", "uint", "float", "angle", "bool"})
_PULSE = "describes pulses; read the program with qcml.pulse.read_openpulse"
_UNITS = {"ns": 1e-9, "us": 1e-6, "\u00b5s": 1e-6, "ms": 1e-3, "s": 1.0}
_ASSIGN = ("=", "+=", "-=", "*=", "/=", "&=", "|=", "^=", "<<=", ">>=")
# Weakest binding first.
_OPERATORS = (
    ("||",),
    ("&&",),
    ("|",),
    ("^",),
    ("&",),
    ("==", "!="),
    ("<", "<=", ">", ">="),
    ("<<", ">>"),
    ("+", "-"),
    ("*", "/", "%"),
)
_REFUSED = {
    **dict.fromkeys(["defcal", "defcalgrammar", "cal"], _PULSE),
    **dict.fromkeys(
        [
            "extern",
            "complex",
            "output",
            "pragma",
            "break",
            "continue",
            "end",
            "stretch",
        ],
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

    def operands(self) -> list:
        """Qubits up to the ``;``; none means all qubits."""
        operands = []
        while not self.accept(";"):
            operands.append(self.expression())
            self.accept(",")
        return operands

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
            size = self.size()
            name = self.name()
            if word == "creg":
                size = self.size()
            value = self.value() if self.accept("=") else None
            self.take(";")
            return (line, "bits", name, size, value)
        if self.accept("if"):
            self.take("(")
            condition = self.expression()
            self.take(")")
            then = self.block()
            other = self.block() if self.accept("else") else []
            return (line, "if", condition, then, other)
        if self.accept("while"):
            self.take("(")
            condition = self.expression()
            self.take(")")
            return (line, "while", condition, self.block())
        if self.accept("switch"):
            return self.switch(line)
        if self.accept("reset"):
            operand = self.expression()
            self.take(";")
            return (line, "reset", operand)
        if self.accept("return"):
            value = None if self.peek() == ";" else self.value()
            self.take(";")
            return (line, "return", value)
        if self.accept("array"):
            self.take("[")
            kind = self.take()
            self.size()
            self.take(",")
            length = self.expression()
            if self.peek() == ",":
                _fail(line, "arrays with several dimensions are not supported")
            self.take("]")
            name = self.name()
            self.take("=")
            self.take("{")
            values = []
            while not self.accept("}"):
                values.append(self.expression())
                self.accept(",")
            self.take(";")
            return (line, "array", name, kind, length, values)
        if word == "const" or word in _TYPES or word == "duration":
            constant = self.accept("const")
            kind = self.take()
            self.size()
            name = self.name()
            self.take("=")
            value = self.value()
            self.take(";")
            return (line, "declare", name, constant, value, kind)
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
            return (line, "barrier", self.operands())
        if self.accept("delay"):
            self.take("[")
            length = self.expression()
            self.take("]")
            return (line, "delay", length, self.operands())
        if self.accept("box"):
            if self.peek() == "[":
                _fail(line, "a box with a set duration is not supported")
            return (line, "box", self.block())
        if self.accept("measure"):
            operand = self.expression()
            target = self.expression() if self.accept("->") else None
            self.take(";")
            return (line, "measure", operand, target)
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
        if self.accept("->"):
            self.take()  # the returned type
            self.size()
        return (line, "def", name, arguments, self.block())

    def switch(self, line: int) -> tuple:
        self.take("(")
        subject = self.expression()
        self.take(")")
        self.take("{")
        cases, default = [], []
        while not self.accept("}"):
            if self.accept("default"):
                default = self.block()
                continue
            self.take("case")
            labels = [self.expression()]
            while self.accept(","):
                labels.append(self.expression())
            cases.append((labels, self.block()))
        return (line, "switch", subject, cases, default)

    def iterable(self):
        if self.accept("{"):
            values = [self.expression()]
            while self.accept(","):
                values.append(self.expression())
            self.take("}")
            return ("set", values)
        if not self.accept("["):
            return ("values", self.expression())  # an array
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
        if not modifiers and self.peek() in ("[", *_ASSIGN):
            target = ("name", name)
            if self.accept("["):
                target = ("index", name, self.index())
            operator = self.take()
            if operator not in _ASSIGN:
                _fail(line, f"expected '=', found {operator!r}")
            value = self.value()
            self.take(";")
            return (line, "assign", target, operator, value)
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
    def expression(self, level: int = 0):
        if level == len(_OPERATORS):
            return self.unary()
        left = self.expression(level + 1)
        while self.peek() in _OPERATORS[level]:
            left = (self.take(), left, self.expression(level + 1))
        return left

    def unary(self):
        if self.peek() in ("-", "!", "~"):
            operator = self.take()
            return ({"-": "negate"}.get(operator, operator), self.unary())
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
        if kind == "string":
            bits = text.strip('"')
            if not bits or set(bits) - {"0", "1", "_"}:
                _fail(line, f"not a bit string: {text}")
            return ("number", int(bits.replace("_", ""), 2))
        if kind == "number":
            value = float(text) if re.search(r"[.eE]", text) else int(text)
            unit = self.peek()
            if unit == "dt" or unit in _UNITS:
                self.take()
                if unit == "dt":
                    return ("dt", value)
                return ("number", _Duration(value * _UNITS[unit]))
            return ("number", value)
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


def _bounded(line: int, operator: str, value):
    """Integers can grow without end, for instance in a loop."""
    if isinstance(value, int) and value.bit_length() > _MAX_EXPONENT:
        _fail(line, f"the result of {operator!r} is too large")
    return value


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


def _durations(line: int, operator: str, a, b):
    both = isinstance(a, _Duration) and isinstance(b, _Duration)
    plain = b if isinstance(a, _Duration) else a
    scaled = not both and isinstance(plain, int | float)
    if operator in ("+", "-") and both:
        return _Duration(a + b if operator == "+" else a - b)
    if operator == "*" and scaled:
        return _Duration(float(a) * float(b))
    if operator == "/" and both:
        return float(a) / float(b)
    if operator == "/" and scaled and isinstance(a, _Duration):
        return _Duration(float(a) / b)
    _fail(line, f"a duration cannot be used with {operator!r} like this")


def _cast(line: int, kind: str, value):
    """``value`` as the OpenQASM type ``kind``; the type decides how ``/`` works."""
    if kind == "duration":
        if not isinstance(value, _Duration):
            _fail(line, "expected a duration such as 100ns")
        return value
    if isinstance(value, _Duration):
        _fail(line, "a duration cannot be used as a number")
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


class _Duration(float):
    """A time in seconds."""


@dataclass
class _Bits:
    """A bit register: which classical bits of the circuit it holds."""

    indices: list[int]


@dataclass
class _Array:
    values: list
    kind: str


@dataclass
class _Runtime:
    """A value known only when the circuit runs: it depends on a measurement."""

    expression: tuple
    width: int | None = None  # of a bit register; None for a whole number


class _Return(Exception):
    def __init__(self, value) -> None:
        self.value = value


def _as_expression(value) -> tuple:
    return value.expression if isinstance(value, _Runtime) else ("const", value)


class _Reader:
    def __init__(self) -> None:
        self.gates: list[tuple] = []
        self.n_qubits = 0
        self.n_inputs = 0
        self.definitions: dict[str, tuple] = {}
        self.subroutines: dict[str, tuple] = {}
        self.standard = False
        self.depth = 0
        self.constants: dict = {}
        self.dt: float | None = None
        self.n_bits = 0
        # Names that existed outside the current measurement-dependent block.
        self.outside: set | None = None
        self.physical = 0  # one more than the highest "$n" qubit used

    def evaluate(self, line: int, node, scope: dict):
        kind = node[0]
        if kind == "number":
            return node[1]
        if kind == "dt":
            if self.dt is None:
                _fail(line, "the unit dt needs from_openqasm3(..., dt=seconds)")
            return _Duration(node[1] * self.dt)
        if kind == "name":
            name = node[1]
            if name in scope:
                value = scope[name]
                if isinstance(value, _Bits):
                    return self.read(value.indices)
                if not isinstance(value, list | _Array):
                    return value
            elif name in _CONSTANTS:
                return _CONSTANTS[name]
            _fail(line, f"unknown name {name!r}")
        if kind == "index":
            return self.element(line, node, scope)
        if kind in ("negate", "!", "~"):
            value = self.evaluate(line, node[1], scope)
            if isinstance(value, _Runtime):
                if kind == "~" and value.width is None:
                    return _Runtime(("-", ("const", -1), value.expression))
                if kind == "~":
                    mask = ("const", 2**value.width - 1)
                    return _Runtime(("^", value.expression, mask), value.width)
                kind = "neg" if kind == "negate" else "!"
                return _Runtime((kind, value.expression), value.width)
            if isinstance(value, Parameter) and kind != "negate":
                _fail(line, "a parameter can only be scaled and shifted")
            if kind == "~":
                return ~int(value)
            return -value if kind == "negate" else int(not value)
        if kind == "function":
            return self.function(line, node[1], node[2], scope)
        if len(node) != 3:
            _fail(line, f"{kind!r} cannot be used in an expression")
        a = self.evaluate(line, node[1], scope)
        b = self.evaluate(line, node[2], scope)
        return self.combine(line, kind, a, b)

    def combine(self, line: int, operator: str, a, b):
        if isinstance(a, _Duration) or isinstance(b, _Duration):
            return _durations(line, operator, a, b)
        if isinstance(a, _Runtime) or isinstance(b, _Runtime):
            if isinstance(a, Parameter) or isinstance(b, Parameter):
                _fail(line, "an input parameter cannot meet a measurement result")
            widths = [v.width for v in (a, b) if isinstance(v, _Runtime)]
            width = None if None in widths else max(widths)
            return _Runtime((operator, _as_expression(a), _as_expression(b)), width)
        integers = isinstance(a, int) and isinstance(b, int)
        if (operator in ("**", "<<") and integers and b > _MAX_EXPONENT) or (
            operator == "**" and integers and a.bit_length() > 64
        ):
            _fail(line, f"the result of {operator!r} is too large")
        symbolic = isinstance(a, Parameter) or isinstance(b, Parameter)
        if symbolic or operator in ("+", "-", "*", "/", "%", "**"):
            if symbolic and operator not in ("+", "-", "*", "/"):
                _fail(line, "a parameter can only be scaled and shifted")
            return _bounded(line, operator, _arithmetic(line, operator, a, b))
        return _bounded(line, operator, BINARY[operator](a, b))

    def read(self, indices: list[int]) -> _Runtime:
        if len(indices) == 1:
            return _Runtime(("bit", indices[0]), 1)
        return _Runtime(("bits", tuple(indices)), len(indices))

    def element(self, line: int, node, scope: dict):
        """``name[index]`` of an array or a bit register."""
        container = scope.get(node[1])
        if isinstance(container, _Bits):
            return self.read(self.pick(line, node, scope, container.indices))
        if isinstance(container, _Array):
            values = self.pick(line, node, scope, container.values)
            if len(values) != 1:
                _fail(line, "take one element of an array at a time")
            return values[0]
        _fail(line, f"unknown name {node[1]!r}")

    def function(self, line: int, name: str, nodes: list, scope: dict):
        if name in self.subroutines:
            value = self.call_subroutine(line, scope, name, nodes)
            if value is None:
                _fail(line, f"{name!r} returns nothing")
            return value
        if name == "sizeof" and nodes and nodes[0][0] == "name":
            array = scope.get(nodes[0][1])
            if isinstance(array, _Array | _Bits):
                held = array.values if isinstance(array, _Array) else array.indices
                return len(held)
        arguments = [self.evaluate(line, a, scope) for a in nodes]
        if len(arguments) == 1 and name in (*_TYPES, "popcount"):
            value = arguments[0]
            if isinstance(value, _Runtime):
                if name in ("float", "angle"):
                    _fail(line, "a measurement result cannot become an angle")
                if name == "bool":
                    return _Runtime(("!=", value.expression, ("const", 0)), 1)
                if name == "popcount":
                    return _Runtime(("popcount", value.expression))
                width = {"int": None, "uint": 32}.get(name, value.width)
                return _Runtime(value.expression, width)
            if name == "popcount":
                return int(value).bit_count()
            return _cast(line, name, value)
        if name not in _FUNCTIONS:
            _fail(line, f"unknown function {name!r}")
        if any(isinstance(a, _Runtime) for a in arguments):
            _fail(line, f"{name!r} of a measurement result is not supported")
        if any(isinstance(a, Parameter) for a in arguments):
            _fail(line, "a parameter can only be scaled and shifted")
        return _FUNCTIONS[name](*arguments)

    def number(self, line: int, node, scope: dict):
        """A value that must be known when reading, such as an index."""
        value = self.evaluate(line, node, scope)
        if isinstance(value, _Runtime):
            _fail(line, "a measurement result cannot be used here")
        return value

    def pick(self, line: int, node, scope: dict, held: list) -> list:
        """The elements of ``held`` that ``name[index]`` stands for."""

        def one(value):
            if not -len(held) <= value < len(held):
                _fail(line, f"index {value} is out of range for {node[1]!r}")
            return held[value]

        index = node[2]
        if index[0] == "set":
            return [one(self.number(line, i, scope)) for i in index[1]]
        if index[0] == "range":
            picked = [one(i) for i in self.span(line, index[1], scope)]
            if not picked:
                _fail(line, f"the range of {node[1]!r} selects nothing")
            return picked
        return [one(self.number(line, index, scope))]

    def qubits(self, line: int, node, scope: dict) -> list[int]:
        """The qubits an operand stands for."""
        if node[0] == "name" and node[1].startswith("$"):
            if self.n_qubits:
                _fail(line, "physical qubits cannot be mixed with declared ones")
            number = int(node[1][1:])
            if number >= _MAX_SIZE:
                _fail(line, f"{node[1]!r} is above the size limit {_MAX_SIZE}")
            self.physical = max(self.physical, number + 1)
            return [number]
        if node[0] not in ("name", "index"):
            _fail(line, "expected a qubit")
        register = scope.get(node[1])
        if not isinstance(register, list):
            _fail(line, f"unknown qubit {node[1]!r}")
        if node[0] == "name":
            return register

        if node[0] == "name":
            return register
        return self.pick(line, node, scope, register)

    def span(self, line: int, parts: list, scope: dict) -> range:
        """``[start:stop]`` or ``[start:step:stop]``; the stop is included."""
        values = [self.number(line, p, scope) for p in parts]
        start, step, stop = values if len(values) == 3 else (values[0], 1, values[1])
        return range(start, stop + (1 if step > 0 else -1), step)

    def run(self, statements: list, scope: dict) -> None:
        for statement in statements:
            line, kind, *rest = statement
            handler = getattr(self, f"do_{kind}", None)
            if handler is None:  # a calibration inside a block
                _fail(line, f"{kind!r} cannot be used here")
            try:
                handler(line, scope, *rest)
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

    def size_of(self, line, size, scope, used: int) -> int:
        """The length of a new register, if the program stays readable."""
        count = 1 if size is None else self.number(line, size, scope)
        if not isinstance(count, int) or not 0 < count <= _MAX_SIZE - used:
            _fail(line, f"a register size must be 1 or more, at most {_MAX_SIZE}")
        return count

    def do_qubits(self, line, scope, name, size) -> None:
        if self.physical:
            _fail(line, "physical qubits cannot be mixed with declared ones")
        count = self.size_of(line, size, scope, self.n_qubits)
        scope[name] = list(range(self.n_qubits, self.n_qubits + count))
        self.n_qubits += count

    def do_alias(self, line, scope, name, parts) -> None:
        scope[name] = [q for part in parts for q in self.qubits(line, part, scope)]

    def do_input(self, line, scope, name) -> None:
        scope[name] = Parameter(self.n_inputs)
        self.n_inputs += 1

    def new_bits(self, count: int) -> list[int]:
        self.n_bits += count
        return list(range(self.n_bits - count, self.n_bits))

    def do_bits(self, line, scope, name, size, node) -> None:
        count = self.size_of(line, size, scope, self.n_bits)
        value = None
        if node is not None and node[0] != "measure":
            value = self.evaluate(line, node, scope)
        bits = self.new_bits(count)
        scope[name] = _Bits(bits)
        if node is not None and node[0] == "measure":
            self.measure(line, scope, node[1], bits)
        # A new bit is already 0, unless a loop can run this line again.
        elif node is not None and (
            isinstance(value, _Runtime) or value or self.outside is not None
        ):
            self.set_bits(line, bits, value)

    def set_bits(self, line, bits: list[int], value) -> None:
        if isinstance(value, Parameter):
            _fail(line, "an input parameter cannot become a bit")
        for position, bit in enumerate(bits):
            if not isinstance(value, _Runtime):
                expression = ("const", (int(value) >> position) & 1)
            elif len(bits) == 1:
                expression = value.expression
            else:
                shifted = (">>", value.expression, ("const", position))
                expression = ("&", shifted, ("const", 1))
            self.gates.append(("set", (), bit, expression))

    def measure(self, line, scope, operand, bits: list[int] | None) -> list[int]:
        qubits = self.qubits(line, operand, scope)
        bits = self.new_bits(len(qubits)) if bits is None else bits
        if len(bits) != len(qubits):
            _fail(line, f"measuring {len(qubits)} qubit(s) into {len(bits)} bit(s)")
        for q, bit in zip(qubits, bits, strict=True):
            self.gates.append(("measure", (q,), bit))
        return bits

    def target_bits(self, line, scope, target) -> list[int]:
        register = scope.get(target[1])
        if not isinstance(register, _Bits):
            _fail(line, f"{target[1]!r} is not a bit register")
        if target[0] == "name":
            return register.indices
        return self.pick(line, target, scope, register.indices)

    def do_measure(self, line, scope, operand, target) -> None:
        bits = None if target is None else self.target_bits(line, scope, target)
        self.measure(line, scope, operand, bits)

    def wires(self, line, scope, operands) -> tuple:
        if not operands:
            count = self.n_qubits or self.physical
            return tuple(range(count))
        qubits = [q for o in operands for q in self.qubits(line, o, scope)]
        return tuple(dict.fromkeys(qubits))

    def do_barrier(self, line, scope, operands) -> None:
        self.gates.append(("barrier", self.wires(line, scope, operands)))

    def do_delay(self, line, scope, length, operands) -> None:
        duration = self.number(line, length, scope)
        if not isinstance(duration, _Duration) or duration < 0:
            _fail(line, "delay needs a duration of 0 or more, such as 100ns")
        self.gates.append(("delay", self.wires(line, scope, operands), float(duration)))

    def do_box(self, line, scope, body) -> None:
        self.do_barrier(line, scope, [])
        self.run(body, dict(scope))
        self.do_barrier(line, scope, [])

    def do_reset(self, line, scope, operand) -> None:
        for q in self.qubits(line, operand, scope):
            self.gates.append(("reset", (q,)))

    def do_assign(self, line, scope, target, operator, node) -> None:
        name = target[1]
        if name not in scope:
            _fail(line, f"unknown name {name!r}")
        held = scope[name]
        if node[0] == "measure":
            self.measure(line, scope, node[1], self.target_bits(line, scope, target))
            return
        value = self.evaluate(line, node, scope)
        if operator != "=":
            old = self.evaluate(line, target, scope)
            value = self.combine(line, operator[:-1], old, value)
        if isinstance(held, _Bits):
            self.set_bits(line, self.target_bits(line, scope, target), value)
            return
        if isinstance(value, _Runtime) or (
            self.outside is not None and name in self.outside
        ):
            _fail(line, "a variable that depends on a measurement must be a bit")
        if isinstance(held, _Array):
            positions = self.pick(line, target, scope, list(range(len(held.values))))
            for i in positions:
                held.values[i] = _cast(line, held.kind, value)
            return
        if target[0] != "name" or isinstance(held, list):
            _fail(line, f"{name!r} cannot be assigned")
        kind = "float" if isinstance(held, float) else "int"
        if not (kind == "int" and isinstance(value, Parameter)):
            value = _cast(line, kind, value)
        scope[name] = value

    def do_declare(self, line, scope, name, constant, node, kind) -> None:
        value = self.evaluate(line, node, scope)
        if isinstance(value, _Runtime):
            _fail(line, "a variable that depends on a measurement must be a bit")
        if not (kind == "int" and isinstance(value, Parameter)):
            value = _cast(line, kind, value)
        scope[name] = value
        if constant and self.depth == 0:
            self.constants[name] = value

    def do_array(self, line, scope, name, kind, length, nodes) -> None:
        size = self.number(line, length, scope)
        if len(nodes) != size:
            _fail(line, f"array {name!r} needs {size} values, got {len(nodes)}")
        values = [_cast(line, kind, self.number(line, n, scope)) for n in nodes]
        scope[name] = _Array(values, kind)

    def block(self, line: int, statements: list, scope: dict) -> tuple:
        """The entries of a block that runs depending on a measurement."""
        saved, outside = self.gates, self.outside
        self.gates, self.outside = [], set(scope) | (outside or set())
        try:
            self.run(statements, dict(scope))
            return tuple(self.gates)
        except _Return:
            _fail(line, "return depending on a measurement is not supported")
        finally:
            self.gates, self.outside = saved, outside

    def do_if(self, line, scope, condition, then, other) -> None:
        value = self.evaluate(line, condition, scope)
        if not isinstance(value, _Runtime):
            self.run(then if value else other, scope)
            return
        self.gates.append(
            (
                "if",
                (),
                value.expression,
                self.block(line, then, scope),
                self.block(line, other, scope),
            )
        )

    def do_while(self, line, scope, condition, body) -> None:
        before = len(self.gates)
        value = self.evaluate(line, condition, scope)
        if isinstance(value, _Runtime):
            if len(self.gates) != before:
                _fail(line, "a while condition cannot itself measure or change qubits")
            entry = ("while", (), value.expression, self.block(line, body, scope))
            self.gates.append(entry)
            return
        for _ in range(_MAX_ROUNDS):
            if not value:
                return
            self.run(body, scope)
            value = self.number(line, condition, scope)
        _fail(line, f"the loop runs too many times (limit {_MAX_ROUNDS})")

    def do_switch(self, line, scope, subject, cases, default) -> None:
        value = self.evaluate(line, subject, scope)
        labels = [
            [self.number(line, label, scope) for label in nodes] for nodes, _ in cases
        ]
        if not isinstance(value, _Runtime):
            for wanted, (_, body) in zip(labels, cases, strict=True):
                if value in wanted:
                    self.run(body, scope)
                    return
            self.run(default, scope)
            return
        chain = self.block(line, default, scope)
        for wanted, (_, body) in reversed(list(zip(labels, cases, strict=True))):
            condition = None
            for label in wanted:
                test = ("==", value.expression, ("const", label))
                condition = test if condition is None else ("||", condition, test)
            chain = (("if", (), condition, self.block(line, body, scope), chain),)
        self.gates.extend(chain)

    def do_return(self, line, scope, node) -> None:
        if not self.depth:
            _fail(line, "return outside a subroutine")
        if node is None:
            raise _Return(None)
        if node[0] == "measure":
            raise _Return(self.read(self.measure(line, scope, node[1], None)))
        raise _Return(self.evaluate(line, node, scope))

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
        elif form == "set":
            values = [self.number(line, p, scope) for p in parts]
        else:
            array = scope.get(parts[1]) if parts[0] == "name" else None
            if not isinstance(array, _Array):
                _fail(line, "a for loop needs a range, a set or an array")
            values = list(array.values)
        if len(values) > _MAX_ROUNDS:
            _fail(line, f"the loop runs too many times (limit {_MAX_ROUNDS})")
        for value in values:
            scope[variable] = _cast(line, kind, value)
            self.run(body, scope)

    def do_call(self, line, scope, modifiers, name, arguments, operands) -> None:
        if name in self.subroutines:
            if modifiers:
                _fail(line, "a subroutine cannot take modifiers")
            self.call_subroutine(line, scope, name, arguments + operands)
            return
        values = [self.number(line, a, scope) for a in arguments]
        if any(isinstance(v, _Duration) for v in values):
            _fail(line, "a duration cannot be used as an angle")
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
            (1 if a is None else self.number(line, a, scope))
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
            gates = self.expand(line, name, values, wires[n_controls:])
            start = n_controls
            for (kind, argument), count in zip(
                reversed(modifiers), reversed(counts), strict=True
            ):
                if kind == "inv":
                    gates = _inverted(gates)
                elif kind == "pow":
                    gates = _power(line, gates, self.number(line, argument, scope))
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
        saved = self.gates, self.definitions
        self.gates, self.definitions = [], visible
        try:
            self.run(body, local)
            self.gates = [g for g in self.gates if g[0] != "barrier"]
            if any(gate[0] in DYNAMIC or gate[0] == "delay" for gate in self.gates):
                _fail(line, f"gate {name!r} may only hold gates")
            return self.gates
        finally:
            self.gates, self.definitions = saved

    def call_subroutine(self, line, scope, name, given):
        """Run a subroutine; the value it returns, or ``None``."""
        arguments, body, outer = self.subroutines[name]
        if len(given) != len(arguments):
            _fail(line, f"{name!r} takes {len(arguments)} argument(s)")
        local = dict(outer)
        for (kind, argument, size), node in zip(arguments, given, strict=True):
            if kind == "qubit":
                register = self.qubits(line, node, scope)
                expected = 1 if size is None else self.number(line, size, scope)
                if len(register) != expected:
                    _fail(line, f"{argument!r} needs {expected} qubit(s)")
                local[argument] = register
            else:
                local[argument] = _cast(line, kind, self.number(line, node, scope))
        self.depth += 1
        if self.depth > 100:
            _fail(line, f"{name!r} calls itself without end")
        try:
            self.run(body, local)
        except _Return as result:
            return result.value
        finally:
            self.depth -= 1
        return None


def from_openqasm3(text: str, dt: float | None = None) -> Circuit:
    """Read an OpenQASM 3 program into a :class:`Circuit`.

    ``input`` values become :class:`Parameter` objects in the order declared.
    Measurements at the very end are dropped, unless something earlier in the
    circuit already depends on a measurement.

    Args:
        text: The program.
        dt: Length in seconds of the time unit ``dt``, if the program uses it.

    Returns:
        The circuit; its gates contain no definitions or modifiers, and loops only
        where they depend on a measurement.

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
    reader.dt = dt
    try:
        reader.run(_Parser(text).program(), {})
    except RecursionError:
        raise ValueError("the program is nested too deeply") from None
    n_qubits = reader.n_qubits or reader.physical
    if not n_qubits:
        raise ValueError("the program declares no qubit")
    gates = reader.gates
    end = len(gates)
    while end and gates[end - 1][0] in ("measure", "set", "barrier"):
        end -= 1
    if not any(gate[0] in DYNAMIC for gate in gates[:end]):
        gates = gates[:end] + [g for g in gates[end:] if g[0] == "barrier"]
    circuit = Circuit(n_qubits, gates)
    if circuit.n_params < reader.n_inputs:
        # A declared input that no gate uses still takes a place in ``params``.
        unused = Parameter(reader.n_inputs - 1, scale=0.0)
        circuit = Circuit(n_qubits, [*gates, ("gphase", (), unused)])
    return circuit
