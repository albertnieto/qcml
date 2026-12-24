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

"""Read OpenQASM 3 programs with OpenPulse calibrations.

A part of the OpenPulse grammar is read: ``cal`` blocks with ``extern``
declarations, frames (``newframe``) and waveforms; ``defcal`` blocks with
``play``, ``delay``, ``barrier``, the four ``set``/``shift`` instructions and
calls of other calibrated gates; and the waveforms ``constant``, ``gaussian``,
``gaussian_square`` and ``drag``. Measurement pulses (``capture``), sample
arrays, control flow and frames made inside ``defcal`` are refused.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qcml.circuits import Circuit
from qcml.circuits.openqasm import (
    _TYPES,
    Parameter,
    _fail,
    _Parser,
    _Reader,
)
from qcml.pulse.schedule import (
    Frame,
    Schedule,
    constant,
    drag,
    gaussian,
    gaussian_square,
)

_MAX_CALLS = 100_000  # calibrations run while scheduling

_WAVEFORMS = {
    "constant": constant,
    "gaussian": gaussian,
    "gaussian_square": gaussian_square,
    "drag": drag,
}
_FRAME_CALLS = {
    "play": Schedule.play,
    "shift_phase": Schedule.shift_phase,
    "set_phase": Schedule.set_phase,
    "shift_frequency": Schedule.shift_frequency,
    "set_frequency": Schedule.set_frequency,
}


class _PulseParser(_Parser):
    def primary(self):
        node = super().primary()
        if node[0] == "number" and self.accept("im"):
            return ("number", 1j * node[1])
        return node

    def statement(self) -> tuple:
        line = self.line
        if self.accept("defcalgrammar"):
            grammar = self.take().strip('"')
            self.take(";")
            if grammar != "openpulse":
                _fail(line, f"only the grammar 'openpulse' is read, not {grammar!r}")
            return (line, "nothing")
        if self.accept("cal"):
            return (line, "cal", self.pulse_block())
        if self.accept("defcal"):
            name = self.take()
            arguments = []
            if self.accept("("):
                while not self.accept(")"):
                    if self.peek() in _TYPES:
                        self.take()
                        self.size()
                        arguments.append(("name", self.name()))
                    else:
                        arguments.append(("value", self.expression()))
                    self.accept(",")
            qubits = []
            while self.peek() not in ("{", "->"):
                qubits.append(self.name())
                self.accept(",")
            if self.peek() == "->":
                _fail(line, "a defcal that returns a measurement is not supported")
            return (line, "defcal", name, arguments, qubits, self.pulse_block())
        return super().statement()

    def pulse_block(self) -> list:
        self.take("{")
        statements = []
        while not self.accept("}"):
            statements.append(self.pulse_statement())
        return statements

    def pulse_statement(self) -> tuple:
        line = self.line
        if self.accept("extern"):
            while self.take() != ";":
                pass
            return (line, "nothing")
        if self.accept("delay"):
            self.take("[")
            length = self.expression()
            self.take("]")
            return (line, "delay", length, self.targets())
        if self.accept("barrier"):
            return (line, "barrier", self.targets())
        word = self.name()
        if word in ("frame", "waveform", "float", "complex", "duration", "const"):
            self.size()
            name = self.name()
            self.take("=")
            value = self.expression()
            self.take(";")
            return (line, "declare", word, name, value)
        if self.accept("="):
            value = self.expression()
            self.take(";")
            return (line, "declare", "frame", word, value)
        arguments = []
        if self.accept("("):
            while not self.accept(")"):
                arguments.append(self.expression())
                self.accept(",")
        if word in _FRAME_CALLS:
            self.take(";")
            return (line, "frame_call", word, arguments)
        if self.peek() == ";":
            _fail(line, f"{word!r} is not supported in a calibration")
        return (line, "gate", word, arguments, self.targets())

    def targets(self) -> list[str]:
        """Frame or qubit names up to the ``;``."""
        names = []
        while not self.accept(";"):
            names.append(self.name())
            self.accept(",")
        return names


@dataclass
class _Calibration:
    line: int
    arguments: list
    qubits: list[str]
    body: list


class PulseProgram:
    """A program read by :func:`read_openpulse`.

    Attributes:
        circuit: What the gates of the program do, ignoring the calibrations.
    """

    def __init__(self, circuit, reader, scope, statements, pulses) -> None:
        self.circuit: Circuit = circuit
        self._reader = reader
        self._scope = scope
        self._statements = statements
        self._frames, self._constants, self._calibrations = pulses

    def schedule(self) -> Schedule:
        """The pulses of the whole program, gate by gate.

        Each gate runs its ``defcal``; it starts when the frames it uses and
        earlier gates on its qubits are done. Measurements at the end are left
        out.

        Raises:
            ValueError: If a gate has no ``defcal``, or the program has control
                flow, modifiers, ``input`` values or earlier measurements.
        """
        schedule = Schedule()
        self._calls = 0
        used: dict[int, set] = {}
        measured = False
        for statement in self._statements:
            line, kind, *rest = statement
            if kind in ("include", "gate", "qubits", "nothing", "declare", "bits"):
                continue
            if kind == "measure":
                measured = True
                continue
            if measured:
                _fail(line, "only measurements at the end can be scheduled")
            if kind == "call":
                modifiers, name, arguments, operands = rest
                if modifiers:
                    _fail(line, "a gate with modifiers cannot be scheduled")
                values = [self._number(line, a, self._scope) for a in arguments]
                registers = [
                    self._reader.qubits(line, o, self._scope) for o in operands
                ]
                for i in range(max(map(len, registers), default=1)):
                    wires = [r[i] if len(r) > 1 else r[0] for r in registers]
                    self._call(line, schedule, used, name, values, wires, ())
            elif kind in ("barrier", "delay"):
                operands = rest[-1]
                qubits = self._reader.wires(line, self._scope, operands)
                frames = self._frames_of(used, qubits)
                schedule.barrier(*frames)  # start when the qubits are free
                if kind == "delay":
                    length = self._number(line, rest[0], self._scope)
                    schedule.delay(float(length), *frames)
            else:
                _fail(line, "only straight programs of gates can be scheduled")
        return schedule

    def _number(self, line, node, scope):
        value = self._reader.number(line, node, scope)
        if isinstance(value, Parameter):
            _fail(line, "input values cannot be scheduled")
        return value

    def _frames_of(self, used: dict, qubits) -> list[Frame]:
        """Frames that gates on these qubits have used so far.

        Each qubit also has a frame without a port that only keeps its time, so
        that waiting counts before the first pulse.
        """
        names = sorted({name for q in qubits for name in used.get(q, ())})
        idle = [Frame(f"${q}", "", 0.0) for q in qubits]
        return [self._frames[name] for name in names] + idle

    def _find(self, line, name: str, values: list, wires: list) -> _Calibration:
        best, best_score = None, None
        for calibration in self._calibrations.get(name, []):
            if len(calibration.qubits) != len(wires) or len(
                calibration.arguments
            ) != len(values):
                continue
            fits = all(
                not q.startswith("$") or int(q[1:]) == w
                for q, w in zip(calibration.qubits, wires, strict=True)
            ) and all(
                kind == "name"
                or np.isclose(self._number(line, node, self._constants), value)
                for (kind, node), value in zip(
                    calibration.arguments, values, strict=True
                )
            )
            # Exact values count most, then named physical qubits.
            score = (
                sum(kind == "value" for kind, _ in calibration.arguments),
                sum(q.startswith("$") for q in calibration.qubits),
            )
            if fits and (best is None or score >= best_score):
                best, best_score = calibration, score
        if best is None:
            target = ", ".join(f"${w}" for w in wires)
            _fail(line, f"no defcal for {name!r} on {target}")
        return best

    def _call(self, line, schedule, used, name, values, wires, stack) -> None:
        self._calls += 1
        if self._calls > _MAX_CALLS:
            _fail(line, f"too many calibrations to run (limit {_MAX_CALLS})")
        calibration = self._find(line, name, values, wires)
        if any(c is calibration for c in stack):
            _fail(line, f"the defcal of {name!r} calls itself")
        scope = dict(self._constants)
        for (kind, node), value in zip(calibration.arguments, values, strict=True):
            if kind == "name":
                scope[node] = value
        own = set()
        for _, kind, *rest in calibration.body:
            if kind == "frame_call":
                own.add(self._frame(line, rest[1]).name)
            elif kind in ("delay", "barrier"):
                own.update(t for t in rest[-1] if t in self._frames)
        # A calibration starts when its frames and its qubits are free.
        earlier = self._frames_of(used, wires)
        for q in wires:
            used.setdefault(q, set()).update(own)
        schedule.barrier(*earlier, *(self._frames[n] for n in sorted(own)))

        local = dict(zip(calibration.qubits, wires, strict=True))

        def qubit(line, label: str) -> int:
            if label in local:
                return local[label]
            if label.startswith("$"):
                return int(label[1:])
            _fail(line, f"unknown qubit or frame {label!r}")

        def frames(line, targets) -> list[Frame]:
            out = []
            for target in targets:
                if target in self._frames:
                    out.append(self._frames[target])
                else:
                    out += self._frames_of(used, [qubit(line, target)])
            return out

        for line, kind, *rest in calibration.body:
            if kind == "frame_call":
                call, arguments = rest
                frame = self._frame(line, arguments)
                if len(arguments) != 2:
                    _fail(line, f"{call!r} takes a frame and one value")
                if call == "play":
                    value = self._waveform(line, arguments[1], scope)
                else:
                    value = float(np.real(self._number(line, arguments[1], scope)))
                _FRAME_CALLS[call](schedule, frame, value)
            elif kind == "delay":
                length = float(self._number(line, rest[0], scope))
                schedule.delay(length, *frames(line, rest[1]))
            elif kind == "barrier":
                schedule.barrier(*frames(line, rest[0]))
            elif kind == "gate":
                inner, arguments, targets = rest
                self._call(
                    line,
                    schedule,
                    used,
                    inner,
                    [self._number(line, a, scope) for a in arguments],
                    [qubit(line, t) for t in targets],
                    (*stack, calibration),
                )
            elif kind == "declare":
                if rest[0] == "frame":
                    _fail(line, "declare frames in a cal block")
                scope[rest[1]] = self._value(line, rest[0], rest[2], scope)

    def _frame(self, line, arguments) -> Frame:
        if not arguments or arguments[0][0] != "name":
            _fail(line, "the first argument must be a frame")
        name = arguments[0][1]
        if name not in self._frames:
            _fail(line, f"unknown frame {name!r}")
        return self._frames[name]

    def _waveform(self, line, node, scope):
        if node[0] == "name" and node[1] in scope:
            return scope[node[1]]
        if node[0] != "function" or node[1] not in _WAVEFORMS:
            _fail(line, f"expected a waveform: {', '.join(_WAVEFORMS)}")
        values = [self._number(line, a, scope) for a in node[2]]
        try:
            return _WAVEFORMS[node[1]](*values)
        except TypeError:
            _fail(line, f"wrong number of values for {node[1]!r}")

    def _value(self, line, kind, node, scope):
        if kind == "waveform":
            return self._waveform(line, node, scope)
        return self._number(line, node, scope)


def read_openpulse(text: str, dt: float | None = None) -> PulseProgram:
    """Read an OpenQASM 3 program with ``defcal`` calibrations.

    Gates used in the program must be known OpenQASM gates (``stdgates.inc`` or a
    ``gate`` definition), so that :attr:`PulseProgram.circuit` can say what they
    do; the ``defcal`` blocks say how they are played.

    Args:
        text: The program.
        dt: Length in seconds of the time unit ``dt``, if the program uses it.

    Raises:
        ValueError: For anything that cannot be read, naming the line.
    """
    try:
        statements = _PulseParser(text).program()
    except RecursionError:
        raise ValueError("the program is nested too deeply") from None
    main = [s for s in statements if s[1] not in ("cal", "defcal")]
    reader = _Reader()
    reader.dt = dt
    scope: dict = {}
    reader.run(main, scope)
    n_qubits = reader.n_qubits or reader.physical
    if not n_qubits:
        raise ValueError("the program uses no qubit")
    gates = reader.gates
    while gates and gates[-1][0] == "measure":
        gates = gates[:-1]
    program = PulseProgram(Circuit(n_qubits, gates), reader, scope, main, ({}, {}, {}))
    constants = dict(reader.constants)
    program._constants = constants
    for line, kind, *rest in statements:
        if kind == "defcal":
            name, arguments, qubits, body = rest
            program._calibrations.setdefault(name, []).append(
                _Calibration(line, arguments, qubits, body)
            )
        elif kind == "cal":
            for inner_line, inner, *parts in rest[0]:
                if inner == "nothing":
                    continue
                if inner != "declare":
                    _fail(inner_line, "a cal block may only declare things")
                word, name, node = parts
                if word == "frame":
                    program._frames[name] = _new_frame(
                        program, inner_line, name, node, constants
                    )
                else:
                    constants[name] = program._value(inner_line, word, node, constants)
    return program


def _new_frame(program, line, name, node, scope) -> Frame:
    if node[0] != "function" or node[1] != "newframe" or len(node[2]) != 3:
        _fail(line, "expected newframe(port, frequency, phase)")
    port, frequency, phase = node[2]
    if port[0] != "name":
        _fail(line, "the first value of newframe is a port")
    return Frame(
        name,
        port[1],
        float(program._number(line, frequency, scope)),
        float(program._number(line, phase, scope)),
    )
