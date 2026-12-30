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

"""qcml's own simulator, written in Rust (the folder ``rust``).

It needs no other library. Gradients come from the *adjoint method*: after one run of
the circuit it goes backwards through the gates once and finds the slopes of all
parameters on the way (T. Jones and J. Gacon, "Efficient calculation of gradients in
classical simulations of variational quantum algorithms", 2020, arXiv:2009.02823).

This file turns a circuit into arrays: one number for each gate's kind, its qubits
and its angle. Gates that the Rust code does not know are sent as small matrices.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np

from qcml import _native
from qcml.backends.base import (
    Backend,
    Objective,
    WeightedForm,
    _check_weighted,
    _check_words,
    _one_set,
    _pauli_action,
)
from qcml.circuits import Circuit, Parameter
from qcml.circuits.decompose import rewrite
from qcml.circuits.ir import batch_size, rows
from qcml.circuits.matrices import gate_matrix

# The numbers of the gates in rust/src/state.rs; up to "crz" they have an angle.
_KINDS = {
    name: number
    for number, name in enumerate(
        ["rx", "ry", "rz", "rzz", "p", "cp", "crz", "h", "x", "z", "cx", "cz", "ccx"]
        + ["swap"]
    )
}
_MATRIX = 14
_LARGEST_MATRIX = 5  # gates with controls on more qubits are written as small gates
_AT_ONCE = 1 << 22  # numbers in the states that a batch of gradients holds
_PHASES = {"s": np.pi / 2, "t": np.pi / 4}


class _Program(NamedTuple):
    """A circuit for the Rust code. ``angles`` and ``phases`` keep what varies."""

    kinds: np.ndarray
    qubits: np.ndarray
    matrices: list
    angles: list  # one per gate
    phases: list  # (factor, angle): their sum is the global phase


def _translate(gates, n: int, varies: Callable[[Any], bool]) -> _Program | None:
    """``gates`` for the Rust code, or ``None`` if a whole matrix varies.

    Values for which ``varies`` is true (a trained parameter, or one value for each
    row of a batch) are passed on as they are.
    """
    kinds: list = []
    wires: list = []
    matrices: list = []
    angles: list = []
    phases: list = []
    todo = list(reversed(gates))
    while todo:
        name, qubits, *values = todo.pop()
        if name in ("delay", "barrier"):
            continue
        if name == "gphase":
            phases.append((1.0, values[0]))
        elif name in _KINDS:
            # Rust counts the qubits from the least significant bit.
            on = [n - 1 - q for q in qubits]
            kinds.append(_KINDS[name])
            wires.append(on + [0] * (3 - len(on)))
            angles.append(values[0] if values else 0.0)
        elif name in _PHASES:
            todo.append(("p", qubits, _PHASES[name]))
        elif name == "pauli_rot":
            todo += reversed(_pauli_rotation(qubits, *values))
        elif _matrices_vary(name, values):
            return None
        elif any(varies(v) for v in values):
            todo += reversed(_with_angles(name, qubits, values))
        elif name == "controlled" and len(qubits) > _LARGEST_MATRIX:
            todo += reversed(rewrite(name, qubits, tuple(values)))
        else:
            matrix = np.asarray(gate_matrix(name, len(qubits), values), dtype=complex)
            pair = np.array([matrix, matrix.conj().T], order="C")
            kinds.append(_MATRIX)
            wires.append([len(matrices), 0, 0])
            matrices.append((pair, [n - 1 - q for q in qubits]))
            angles.append(0.0)
    return _Program(
        np.array(kinds, dtype=np.uint8),
        np.array(wires, dtype=np.uint32).reshape(-1),
        matrices,
        angles,
        phases,
    )


def _matrices_vary(name: str, values: list) -> bool:
    if name == "controlled":
        return _matrices_vary(values[1], values[2:])
    whole = name in ("unitary", "amplitudes")
    return whole and batch_size(name, tuple(values)) is not None


def _with_angles(name: str, qubits: tuple, values: list) -> list:
    """A gate as gates with one angle each, which are parts of the given ones."""
    if name in ("rxx", "ryy"):
        return _pauli_rotation(qubits, *values, name[1:].upper())
    if name == "u":
        theta, phi, lam = values
        return [
            ("rz", qubits, lam),
            ("ry", qubits, theta),
            ("rz", qubits, phi),
            ("gphase", (), _times(phi, 0.5)),
            ("gphase", (), _times(lam, 0.5)),
        ]
    if name == "cu":  # each part of "u" with a control; its phase is on the control
        theta, phi, lam = values
        control, target = qubits
        half = _times(theta, 0.5)
        return [
            ("p", (control,), _times(phi, 0.5)),
            ("p", (control,), _times(lam, 0.5)),
            ("crz", qubits, lam),
            ("ry", (target,), half),
            ("cx", qubits),
            ("ry", (target,), -half),
            ("cx", qubits),
            ("crz", qubits, phi),
        ]
    return rewrite(name, qubits, tuple(values))


def _times(value, factor: float):
    if isinstance(value, Parameter):
        return Parameter(value.index, value.scale * factor, value.offset * factor)
    return factor * value


def _pauli_rotation(qubits, angle, word: str) -> list:
    """``exp(-i angle/2 word)`` around one ``rx``, ``ry``, ``rz`` or ``rzz``.

    X and Y are turned into Z, and all but two of the qubits are folded into the last
    but one with ``cx``.
    """
    pairs = [(q, letter) for q, letter in zip(qubits, word) if letter != "I"]
    if not pairs:
        return [("gphase", (), _times(angle, -0.5))]
    if len(pairs) == 1:
        [(qubit, letter)] = pairs
        return [("r" + letter.lower(), (qubit,), angle)]
    before, after = [], []
    for qubit, letter in pairs:
        if letter == "X":
            before.append(("h", (qubit,)))
            after.append(("h", (qubit,)))
        elif letter == "Y":
            before.append(("rx", (qubit,), np.pi / 2))
            after.append(("rx", (qubit,), -np.pi / 2))
    wires = [q for q, _ in pairs]
    chain = [("cx", pair) for pair in zip(wires[:-2], wires[1:-1])]
    turn = ("rzz", tuple(wires[-2:]), angle)
    return [*before, *chain, turn, *reversed(chain), *after]


def _start(gates, n: int) -> tuple[np.ndarray | None, list]:
    """The start state, ``None`` for all qubits 0, and the gates after it."""
    gates = list(gates)
    if not gates or gates[0][0] != "amplitudes":  # allowed only as the first gate
        return None, gates
    _, qubits, values = gates[0]
    values = np.asarray(values, dtype=complex)
    if values.ndim != 1:  # one start state for each row of a batch
        return None, gates
    index = [slice(None) if q in qubits else 0 for q in range(n)]
    start = np.zeros((2,) * n, dtype=complex)
    block = values.reshape((2,) * len(qubits)).transpose(np.argsort(qubits))
    start[tuple(index)] = block / np.linalg.norm(values)
    return start.reshape(1, -1), gates[1:]


class _Trained:
    """A circuit whose gradients are wanted, prepared for many calls."""

    def __init__(self, circuit: Circuit) -> None:
        self.n = circuit.n_qubits
        self.start, gates = _start(circuit.gates, self.n)
        self.program = _translate(gates, self.n, lambda v: isinstance(v, Parameter))
        angles = self.program.angles
        self.trained = [k for k, a in enumerate(angles) if isinstance(a, Parameter)]
        sources = [angles[k] for k in self.trained]
        self.index = np.array([s.index for s in sources], dtype=np.int64)
        self.scale = np.array([s.scale for s in sources], dtype=float)
        self.offset = np.array([s.offset for s in sources], dtype=float)
        self.fixed = np.array(
            [0.0 if isinstance(a, Parameter) else a for a in angles], dtype=float
        )

    def run(self, params: np.ndarray, start=None) -> tuple[np.ndarray, np.ndarray]:
        """Angles and final states (without the global phase) for rows of parameters.

        ``start``: a start state for each row, instead of the circuit's own.
        """
        start = self.start if start is None else np.ascontiguousarray(start, complex)
        angles = np.empty((len(params), len(self.fixed)))
        angles[:] = self.fixed
        angles[:, self.trained] = params[:, self.index] * self.scale + self.offset
        kinds, qubits, matrices, *_ = self.program
        return angles, _native.states(self.n, kinds, qubits, matrices, angles, start)

    def full_states(self, params: np.ndarray) -> np.ndarray:
        """Final states for rows of parameters, with the global phase."""
        states = self.run(params)[1]
        if self.program.phases:
            phase = np.zeros(len(params))
            for factor, value in self.program.phases:
                if isinstance(value, Parameter):
                    value = params[:, value.index] * value.scale + value.offset
                phase += factor * value
            states *= np.exp(1j * phase)[:, None]
        return states

    def slopes(self, angles, states, cotangents, n_params: int, wanted=None):
        """The gradient for each row. Overwrites ``states`` and ``cotangents``."""
        slots = np.full(len(self.fixed), -1, dtype=np.int64)
        slots[self.trained] = np.arange(len(self.trained))
        if wanted is not None:
            # not "i not in wanted": for a NumPy integer a range is searched one by one
            left_out = ~np.isin(self.index, np.fromiter(wanted, np.int64))
            slots[np.array(self.trained, dtype=int)[left_out]] = -1
        kinds, qubits, matrices, *_ = self.program
        by_gate = _native.slopes(
            states,
            np.ascontiguousarray(cotangents, dtype=complex),
            *(kinds, qubits, matrices, angles, slots, len(self.trained)),
        )
        gradient = np.zeros((len(states), n_params))
        np.add.at(gradient.T, self.index, (by_gate * self.scale).T)
        return gradient


def _cannot_change(value) -> bool:
    """Whether a gate value stays the same, so that what was made from it can be kept."""
    if isinstance(value, tuple):
        return all(map(_cannot_change, value))
    return value is None or isinstance(value, (int, float, complex, str, Parameter))


def _prepared(circuit: Circuit) -> _Trained | None:
    """``circuit`` prepared for the Rust code, made once and kept with the circuit.

    ``None`` if a gate holds an array: the caller may change it, or it has one value
    for each row of a batch.
    """
    try:
        return circuit.__dict__["_prepared"]
    except KeyError:
        fixed = all(_cannot_change(v) for gate in circuit.gates for v in gate[2:])
        prepared = _Trained(circuit) if fixed else None
        object.__setattr__(circuit, "_prepared", prepared)
        return prepared


def _outcomes(n: int, qubits) -> np.ndarray:
    """For every basis state, the result of measuring ``qubits`` in that order."""
    index, outcome = np.arange(1 << n), 0
    for q in qubits:
        outcome = 2 * outcome + ((index >> (n - 1 - q)) & 1)
    return outcome


class _Operator:
    """``O psi``, where ``O`` is the weighted sum of what is measured in each row."""

    def __init__(self, n: int, measured) -> None:
        self.outcomes = []  # the column of each basis state's weight
        self.diagonal: dict = {}  # column: values
        self.columns, moving = [], []  # words that flip a qubit, and their columns
        column = 0
        for kind, what in measured:
            if kind == "probabilities":
                self.outcomes.append(_outcomes(n, what) + column)
                column += 2 ** len(what)
                continue
            _check_words(what, n)
            for word, coefficient in what:
                if "X" in word or "Y" in word:
                    self.columns.append(column)
                    moving.append((word, coefficient))
                else:
                    values = coefficient * _pauli_action(word)[1].real
                    self.diagonal[column] = self.diagonal.get(column, 0) + values
            column += 1
        self.moving = _masks(moving)

    def __call__(self, states: np.ndarray, weights: np.ndarray) -> np.ndarray:
        if self.outcomes or self.diagonal:
            total = np.zeros(states.shape)
            for columns in self.outcomes:
                total += weights[:, columns]
            for column, values in self.diagonal.items():
                total += weights[:, column, None] * values
            out = total * states
        else:
            out = np.zeros(states.shape, dtype=complex)
        if self.columns:
            picked = np.ascontiguousarray(weights[:, self.columns])
            _native.add_words(out, states, picked, *self.moving)
        return out


def _bits(word: str, letters: str) -> int:
    return int("".join("01"[letter in letters] for letter in word), 2)


class QcmlBackend(Backend):
    """State vectors, gradients and noise from qcml's own compiled code."""

    name = "qcml"

    def state(self, circuit: Circuit, params=None) -> np.ndarray:
        """See :meth:`Backend.state`."""
        circuit.require_static()
        try:
            params = np.asarray(circuit.check_params(params), dtype=float)
        except TypeError as error:
            raise TypeError(
                "this backend takes numbers. Inside jax.jit, jax.vmap or jax.grad use "
                'get_backend("pennylane"); for gradients there is also '
                "Backend.gradient, which needs no JAX"
            ) from error
        prepared = _prepared(circuit)
        if prepared is not None:
            states = prepared.full_states(np.atleast_2d(params))
            return states if params.ndim == 2 else states[0]
        gates = circuit.resolved(params)
        n = circuit.n_qubits
        sizes = {batch_size(gate[0], tuple(gate[2:])) for gate in gates} - {None}
        if params.ndim == 2:
            sizes.add(len(params))
        if len(sizes) < 2:  # otherwise ``rows`` explains the error
            start, rest = _start(gates, n)
            if not rest or rest[0][0] != "amplitudes":
                program = _translate(rest, n, lambda v: np.ndim(v) == 1)
                if program is not None:
                    states = _run(program, n, start, *(sizes or (1,)))
                    return states if sizes else states[0]
        batch, _ = rows(gates, params)
        return np.stack([self.state(Circuit(n, one)) for one in batch])

    def objective(self, circuit: Circuit, of_state: Callable) -> Objective:
        """See :meth:`Backend.objective`.

        A :class:`~qcml.backends.base.WeightedForm` gets its gradient from one run
        forwards and one backwards, other functions from the parameter shift rule.
        """
        if not isinstance(of_state, WeightedForm):
            return super().objective(circuit, of_state)
        circuit.require_static()
        prepared = _prepared(circuit) or _Trained(circuit)
        operator = _Operator(circuit.n_qubits, [("expectation", of_state.observable)])
        one = np.ones((1, 1))

        def run(params):
            params = _one_set(circuit, params)
            angles, states = prepared.run(params[None])
            cotangent = operator(states, one)
            for weight, other in of_state.overlaps:
                cotangent[0] += weight * np.vdot(other, states[0]) * other
            energy = float(np.vdot(states[0], cotangent[0]).real)
            return energy, angles, states, cotangent

        def value(params) -> float:
            return run(params)[0]

        def value_and_grad(params) -> tuple[float, np.ndarray]:
            energy, angles, states, cotangent = run(params)
            slopes = prepared.slopes(angles, states, cotangent, circuit.n_params)
            return energy, slopes[0]

        return Objective(value, value_and_grad)

    def expectation(
        self, circuit: Circuit, observable, params=None, noise=None, shots=None, seed=0
    ):
        """See :meth:`Backend.expectation`."""
        if noise is not None or shots is not None or circuit.is_dynamic:
            return super().expectation(circuit, observable, params, noise, shots, seed)
        states = self.state(circuit, params)
        values = averages(np.atleast_2d(states), list(observable), circuit.n_qubits)
        return values if states.ndim == 2 else values[0]

    def measured_values(self, circuit: Circuit, params, measured) -> np.ndarray:
        """See :meth:`Backend.measured_values`. Runs the circuit once."""
        kinds = {kind for kind, _ in measured}
        if circuit.is_dynamic or not kinds <= {"expectation", "probabilities"}:
            return super().measured_values(circuit, params, measured)
        n = circuit.n_qubits
        states = self.state(circuit, params).reshape(len(params), -1)
        chances = states.real**2 + states.imag**2
        columns = []
        for kind, what in measured:
            if kind == "expectation":
                columns.append(averages(states, what, n)[:, None])
            else:
                sums = np.zeros((len(states), 2 ** len(what)))
                np.add.at(sums.T, _outcomes(n, what), chances.T)
                columns.append(sums)
        return np.concatenate(columns, axis=1)

    def weighted_gradient(
        self, circuit: Circuit, params, measured, weights, wanted=None
    ) -> np.ndarray:
        """See :meth:`Backend.weighted_gradient`.

        One run forwards and one backwards for each row, however many parameters.
        """
        if circuit.is_dynamic or any(
            batch_size(gate[0], tuple(gate[2:])) for gate in circuit.gates
        ):
            return super().weighted_gradient(circuit, params, measured, weights, wanted)
        params, weights, wanted = _check_weighted(
            circuit, params, measured, weights, wanted
        )
        prepared = _prepared(circuit) or _Trained(circuit)
        operator = _Operator(circuit.n_qubits, measured)
        gradient = np.zeros_like(params)
        step = max(1, _AT_ONCE >> circuit.n_qubits)
        for first in range(0, len(params), step):
            piece = slice(first, first + step)
            angles, states = prepared.run(params[piece])
            cotangents = operator(states, weights[piece])
            gradient[piece] = prepared.slopes(
                angles, states, cotangents, params.shape[1], wanted
            )
        return gradient


class Trainable:
    """Results of a circuit and their slopes, prepared once for many steps of training.

    ``measured`` is as in :meth:`~qcml.backends.Backend.measured_values`, with
    expectation values only.
    """

    def __init__(self, circuit: Circuit, measured) -> None:
        self.n_params = circuit.n_params
        self.prepared = _prepared(circuit) or _Trained(circuit)
        self.operator = _Operator(circuit.n_qubits, measured)
        self.observables = [what for _, what in measured]

    def _values(self, states) -> np.ndarray:
        n = self.prepared.n
        return np.stack([averages(states, what, n) for what in self.observables], 1)

    def values(self, params, start=None) -> np.ndarray:
        """Shape ``(rows, n_measured)``, for one circuit run per row of ``params``.

        ``start``: a start state for each row, instead of all qubits 0.
        """
        return self._values(self.prepared.run(params, start)[1])

    def gradient(self, params, weigh: Callable, wanted=None, start=None) -> np.ndarray:
        """Slopes of a loss for each row, from one run forwards and one backwards.

        ``weigh`` gets the values and returns the slope of the loss for each.
        """
        angles, states = self.prepared.run(params, start)
        cotangents = self.operator(states, weigh(self._values(states)))
        return self.prepared.slopes(angles, states, cotangents, self.n_params, wanted)


def averages(states: np.ndarray, observable, n: int) -> np.ndarray:
    """The expectation value of ``observable`` in each row of ``states``."""
    coefficients = np.array([c for _, c in observable], dtype=float)
    return word_means(states, [word for word, _ in observable], n) @ coefficients


def word_means(states: np.ndarray, words, n: int) -> np.ndarray:
    """The mean of each Pauli word in each row of ``states``, shape ``(rows, words)``."""
    _check_words([(word, 1.0) for word in words], n)
    return _native.word_means(states, *_masks([(word, 1.0) for word in words]))


def _masks(terms) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each word as the qubits it flips, the qubits that give a sign, and a factor."""
    return (
        np.array([_bits(word, "XY") for word, _ in terms], dtype=np.int64),
        np.array([_bits(word, "YZ") for word, _ in terms], dtype=np.int64),
        np.array([c * (-1j) ** word.count("Y") for word, c in terms], dtype=complex),
    )


def _run(program: _Program, n: int, start, count: int) -> np.ndarray:
    angles = np.zeros((count, len(program.angles)))
    for k, value in enumerate(program.angles):
        angles[:, k] = value
    kinds, qubits, matrices, _, phases = program
    states = _native.states(n, kinds, qubits, matrices, angles, start)
    if phases:
        phase = np.zeros(count)
        for factor, value in phases:
            phase += factor * np.asarray(value, dtype=float)
        states *= np.exp(1j * phase)[:, None]
    return states
