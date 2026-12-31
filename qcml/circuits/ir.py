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

"""A circuit as plain data: the format every backend reads.

A gate is a tuple ``(name, qubits, *values)``. Qubit 0 is the most significant
bit of a basis state, and a rotation by ``t`` about ``P`` is ``exp(-i t P / 2)``.

Besides gates, a circuit may measure and react to the result. These entries are
called *dynamic*: ``("measure", (q,), bit)``, ``("reset", (q,))``,
``("set", (), bit, expression)``, ``("if", (), expression, then, else)`` and
``("while", (), expression, body)``, see :mod:`qcml.circuits.classical`.
``("delay", qubits, seconds)`` and ``("barrier", qubits)`` change no state; a
delay loses information when there is noise, and both keep gates from being
merged across them.
"""

from __future__ import annotations

import operator
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np

from qcml._validation import check_count
from qcml.circuits.classical import bits_used

__all__ = ["GATES", "Circuit", "Parameter"]

# name -> (number of qubits, number of values); None means "checked separately".
GATES: dict[str, tuple[int | None, int | None]] = {
    "h": (1, 0),
    "x": (1, 0),
    "y": (1, 0),
    "z": (1, 0),
    "s": (1, 0),
    "t": (1, 0),
    "rx": (1, 1),
    "ry": (1, 1),
    "rz": (1, 1),
    "p": (1, 1),
    "u": (1, 3),
    "cx": (2, 0),
    "cz": (2, 0),
    "swap": (2, 0),
    "ccx": (3, 0),
    "crz": (2, 1),
    "cp": (2, 1),
    "cu": (2, 3),
    "rxx": (2, 1),
    "ryy": (2, 1),
    "rzz": (2, 1),
    "gphase": (0, 1),
    "pauli_rot": (None, 2),
    "unitary": (None, 1),
    "amplitudes": (None, 1),
    "controlled": (None, None),
    "delay": (None, 1),
    "barrier": (None, 0),
    "measure": (1, 1),
    "reset": (1, 0),
    "set": (0, 2),
    "if": (0, 3),
    "while": (0, 2),
}
DYNAMIC = frozenset({"measure", "reset", "set", "if", "while"})

_SELF_INVERSE = frozenset({"h", "x", "y", "z", "cx", "cz", "swap", "ccx"})
_NEGATE = frozenset({"rx", "ry", "rz", "p", "crz", "cp", "rxx", "ryy", "rzz", "gphase"})


@dataclass(frozen=True)
class Parameter:
    """Value number ``index``, given when the circuit runs.

    The gate receives ``scale * params[index] + offset``.
    """

    index: int
    scale: float = 1.0
    offset: float = 0.0

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError(f"Parameter index must not be negative, got {self.index}")

    def __neg__(self) -> Parameter:
        return Parameter(self.index, -self.scale, -self.offset)

    def value(self, params) -> Any:
        """The gate value for ``params`` of shape ``(..., n_params)``."""
        picked = params[..., self.index]
        if self.scale == 1.0 and self.offset == 0.0:
            return picked
        return self.scale * picked + self.offset


# How many axes one value of a gate has; more axes mean a batch of values.
_VALUE_NDIM = {"unitary": 2, "amplitudes": 1}


def batch_size(name: str, values: tuple) -> int | None:
    """How many circuits the values of one gate stand for, or ``None``."""
    if name == "controlled":
        return batch_size(values[1], values[2:])
    if name == "pauli_rot":
        values = values[:1]
    for value in values:
        if np.ndim(value) > _VALUE_NDIM.get(name, 0):
            return len(value)
    return None


def _row(gate: tuple, i: int) -> tuple:
    """Gate number ``i`` of a batch: batched values are indexed, others kept."""
    name, qubits, *values = gate
    if name in ("if", "while"):
        blocks = [tuple(_row(g, i) for g in block) for block in values[1:]]
        return (name, qubits, values[0], *blocks)
    if name in DYNAMIC or batch_size(name, tuple(values)) is None:
        return gate
    inner, start = (values[1], 2) if name == "controlled" else (name, 0)
    for k in range(start, len(values)):
        if batch_size(inner, (values[k],)) is not None:
            values[k] = values[k][i]
    return (name, qubits, *values)


def rows(gates: list, params) -> tuple[list[list], bool]:
    """Resolved gates split into one list per batch row.

    Returns:
        The lists, and whether there is a batch at all.

    Raises:
        ValueError: If two batches have different sizes.
    """
    sizes = {
        batch_size(gate[0], tuple(gate[2:]))
        for gate in walk(gates)
        if gate[0] not in DYNAMIC
    }
    sizes.discard(None)
    if np.ndim(params) == 2:
        sizes.add(len(params))
    if not sizes:
        return [gates], False
    if len(sizes) > 1:
        raise ValueError(f"batches of different sizes: {sorted(sizes)}")
    return [[_row(g, i) for g in gates] for i in range(sizes.pop())], True


def _numbers(value) -> np.ndarray | None:
    """``value`` as a NumPy array, or ``None`` inside ``jax.jit`` and friends."""
    try:
        return np.asarray(value)
    except TypeError:  # a JAX tracer has a shape but no numbers yet
        return None


def _check_matrix(matrix, n_qubits: int) -> None:
    numbers = _numbers(matrix)
    shape = np.shape(matrix) if numbers is None else numbers.shape
    dim = 2**n_qubits
    error = ValueError(f"the matrix on {n_qubits} qubits is not unitary")
    if len(shape) not in (2, 3) or shape[-2:] != (dim, dim):
        raise error
    if numbers is not None and not np.allclose(
        numbers @ numbers.conj().swapaxes(-1, -2), np.eye(dim), atol=1e-8
    ):
        raise error


def _check_angle(name: str, value) -> None:
    """A number, a batch of numbers or a :class:`Parameter`, and finite."""
    if isinstance(value, Parameter):
        return
    numbers = _numbers(value)
    if numbers is None:  # traced by JAX: there are no numbers to check yet
        return
    if numbers.dtype.kind not in "iufc" or not np.all(np.isfinite(numbers)):
        raise ValueError(f"{name!r} needs finite numbers, got {value!r}")


def _qubits(name: str, qubits) -> tuple:
    """``qubits`` as a tuple of integers."""
    if isinstance(qubits, str) or not isinstance(qubits, Iterable):
        raise ValueError(
            f"{name!r}: give the qubits as a tuple, for example (0,), got {qubits!r}"
        )
    try:
        return tuple(operator.index(q) for q in qubits)
    except TypeError:
        raise ValueError(
            f"{name!r}: qubit numbers must be integers, got {qubits!r}"
        ) from None


def _check_values(name: str, qubits: tuple, values: tuple) -> None:
    n_qubits, n_values = GATES[name]
    if n_qubits is not None and len(qubits) != n_qubits:
        raise ValueError(f"{name!r} acts on {n_qubits} qubits, got {len(qubits)}")
    if n_values is not None and len(values) != n_values:
        raise ValueError(f"{name!r} takes {n_values} value(s), got {len(values)}")
    if name in _NEGATE or name in ("u", "cu"):
        for value in values:
            _check_angle(name, value)
    elif name in ("pauli_rot", "delay"):
        _check_angle(name, values[0])
    if name == "pauli_rot":
        word = values[1]
        if len(word) != len(qubits) or set(word) - set("IXYZ"):
            raise ValueError(f"Pauli word {word!r} does not fit {len(qubits)} qubits")
    elif name == "unitary":
        _check_matrix(values[0], len(qubits))
    elif name == "amplitudes":
        numbers = _numbers(values[0])
        shape = np.shape(values[0]) if numbers is None else numbers.shape
        if (
            len(shape) not in (1, 2)
            or shape[-1] != 2 ** len(qubits)
            or (
                numbers is not None
                and not np.allclose(np.linalg.norm(numbers, axis=-1), 1.0, atol=1e-8)
            )
        ):
            raise ValueError(
                f"amplitudes on {len(qubits)} qubits must be a normalised vector"
            )
    elif name in ("delay", "barrier"):
        if not qubits:
            raise ValueError(f"{name!r} needs at least one qubit")
        if name == "delay" and not values[0] >= 0:
            raise ValueError(f"delay needs a duration of 0 or more, got {values[0]!r}")
    elif name == "measure":
        if int(values[0]) != values[0] or values[0] < 0:
            raise ValueError(f"the classical bit must be 0 or more, got {values[0]!r}")
    elif name == "set":
        bits_used(("bit", values[0]))
        bits_used(values[1])
    elif name in ("if", "while"):
        bits_used(values[0])
    elif name == "controlled":
        n_controls, inner, *rest = values
        if inner not in GATES or inner in (
            "controlled",
            "amplitudes",
            "delay",
            "barrier",
            *DYNAMIC,
        ):
            raise ValueError(f"unknown gate to control: {inner!r}")
        if not 1 <= n_controls <= len(qubits):
            raise ValueError("'controlled' needs at least one control qubit")
        _check_values(inner, qubits[n_controls:], tuple(rest))


def _same(a, b) -> bool:
    """``a == b`` for gate parts, which may hold arrays."""
    if isinstance(a, tuple) or isinstance(b, tuple):
        return (
            isinstance(a, tuple)
            and isinstance(b, tuple)
            and len(a) == len(b)
            and all(map(_same, a, b))
        )
    if isinstance(a, str | Parameter) or isinstance(b, str | Parameter):
        return type(a) is type(b) and a == b
    return np.array_equal(np.asarray(a), np.asarray(b))


def _negated(value):
    return -np.asarray(value) if isinstance(value, list | tuple) else -value


def _inverse(name: str, qubits: tuple, values: tuple) -> tuple:
    if name in _SELF_INVERSE or name in ("delay", "barrier"):
        return (name, qubits, *values)
    if name in _NEGATE:
        return (name, qubits, _negated(values[0]))
    if name in ("s", "t"):
        return ("p", qubits, -np.pi / (2 if name == "s" else 4))
    if name in ("u", "cu"):
        theta, phi, lam = values
        return (name, qubits, _negated(theta), _negated(lam), _negated(phi))
    if name == "pauli_rot":
        return (name, qubits, _negated(values[0]), values[1])
    if name == "unitary":
        matrix = values[0]
        matrix = matrix if hasattr(matrix, "shape") else np.asarray(matrix)
        return (name, qubits, matrix.conj().swapaxes(-1, -2))
    if name == "controlled":
        n_controls, inner, *rest = values
        inner_name, _, *inverted = _inverse(inner, qubits[n_controls:], tuple(rest))
        return (name, qubits, n_controls, inner_name, *inverted)
    raise ValueError(f"{name!r} has no inverse")


def _checked(gates, n_qubits: int, top: bool) -> tuple:
    """The gates, checked and with blocks of ``if`` and ``while`` as tuples."""
    checked = []
    gates = list(gates)  # keeps every gate alive, so that no two share an id
    done = {}  # a repeated layer holds the same gate objects again
    for position, gate in enumerate(gates):
        if id(gate) in done:
            checked.append(done[id(gate)])
            continue
        name, qubits, *values = gate
        if name not in GATES:
            raise ValueError(f"unknown gate {name!r}")
        qubits = _qubits(name, qubits)
        if len(set(qubits)) != len(qubits):
            raise ValueError(f"{name!r} repeats a qubit: {qubits}")
        if any(q < 0 or q >= n_qubits for q in qubits):
            raise ValueError(f"{name!r} uses qubits {qubits} outside 0..{n_qubits - 1}")
        if name == "amplitudes" and (position or not top):
            raise ValueError("'amplitudes' must be the first gate")
        _check_values(name, qubits, tuple(values))
        if name in ("if", "while"):
            values[1:] = [_checked(block, n_qubits, False) for block in values[1:]]
        checked.append((name, qubits, *values))
        if isinstance(gate, tuple) and name != "amplitudes":
            done[id(gate)] = checked[-1]
    return tuple(checked)


def walk(gates):
    """Every gate, also those inside ``if`` and ``while`` blocks."""
    for gate in gates:
        yield gate
        if gate[0] in ("if", "while"):
            for block in gate[3:]:
                yield from walk(block)


def _resolve(gates, params) -> list:
    out = []
    for gate in gates:
        if gate[0] in ("if", "while"):
            blocks = [tuple(_resolve(block, params)) for block in gate[3:]]
            out.append((*gate[:3], *blocks))
        else:
            values = (
                v.value(params) if isinstance(v, Parameter) else v for v in gate[2:]
            )
            out.append((gate[0], gate[1], *values))
    return out


@dataclass(frozen=True, eq=False)
class Circuit:
    """A quantum circuit on ``n_qubits`` qubits, starting from ``|0...0>``.

    Args:
        n_qubits: Number of qubits.
        gates: Tuples ``(name, qubits, *values)``, see :data:`GATES`. A value is
            a number, an array or a :class:`Parameter`.

    Raises:
        ValueError: If a gate is unknown or does not fit the circuit.

    Example:
        >>> from qcml.circuits import Circuit, Parameter
        >>> Circuit(2, [("ry", (0,), Parameter(0)), ("cx", (0, 1))]).n_params
        1
    """

    n_qubits: int
    gates: Sequence[tuple] = ()

    def __post_init__(self) -> None:
        check_count("n_qubits", self.n_qubits)
        checked = _checked(self.gates, self.n_qubits, True)
        object.__setattr__(self, "gates", checked)

    def __eq__(self, other) -> bool:
        if not isinstance(other, Circuit):
            return NotImplemented
        return (
            self.n_qubits == other.n_qubits
            and len(self.gates) == len(other.gates)
            and all(
                len(a) == len(b) and all(map(_same, a, b))
                for a, b in zip(self.gates, other.gates, strict=True)
            )
        )

    def __hash__(self) -> int:
        return hash((self.n_qubits, tuple(gate[:2] for gate in self.gates)))

    @cached_property
    def is_dynamic(self) -> bool:
        """Whether the circuit measures, resets or depends on a result."""
        return any(gate[0] in DYNAMIC for gate in self.gates)

    @property
    def n_bits(self) -> int:
        """Number of classical bits."""
        used = [-1]
        for gate in walk(self.gates):
            if gate[0] == "measure":
                used.append(int(gate[2]))
            elif gate[0] == "set":
                used += [gate[2], *bits_used(gate[3])]
            elif gate[0] in ("if", "while"):
                used += bits_used(gate[2])
        return max(used) + 1

    def require_static(self) -> None:
        """Raise ``ValueError`` if there is no single state vector."""
        if self.is_dynamic:
            raise ValueError(
                "a circuit with measurement has no state vector; use "
                "density_matrix, probabilities or expectation"
            )

    @cached_property
    def n_params(self) -> int:
        """How many values the circuit needs to run."""
        indices = [
            v.index
            for gate in walk(self.gates)
            for v in gate[2:]
            if isinstance(v, Parameter)
        ]
        return max(indices, default=-1) + 1

    def check_params(self, params):
        """``params`` as an array of shape ``(n_params,)`` or ``(batch, n_params)``.

        JAX arrays, also traced ones, are returned unchanged.
        """
        if params is None:
            params = np.zeros(0)
        elif not hasattr(params, "shape"):
            params = np.asarray(params, dtype=float)
        if params.ndim not in (1, 2) or params.shape[-1] != self.n_params:
            raise ValueError(
                f"the circuit needs {self.n_params} parameter(s), "
                f"got shape {params.shape}"
            )
        numbers = _numbers(params)
        if numbers is not None and not np.all(np.isfinite(numbers)):
            raise ValueError("the circuit parameters must be finite numbers")
        return params

    def resolved(self, params):
        """The gates with every :class:`Parameter` replaced by its value."""
        return _resolve(self.gates, self.check_params(params))

    def bind(self, params) -> Circuit:
        """A circuit without parameters, using the values in ``params``."""
        return Circuit(self.n_qubits, self.resolved(params))

    def inverse(self) -> Circuit:
        """The circuit that undoes this one.

        Raises:
            ValueError: If the circuit sets a start state with ``amplitudes``.
        """
        return Circuit(
            self.n_qubits,
            [_inverse(g[0], g[1], g[2:]) for g in reversed(self.gates)],
        )
