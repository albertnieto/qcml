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

"""Write a circuit with gate functions, and get an ordinary :class:`Circuit`."""

from __future__ import annotations

from collections.abc import Callable

from qcml.circuits.ir import GATES, Circuit


class _Recorder:
    """The ``ops`` object: each gate method appends one gate."""

    def __init__(self) -> None:
        self.gates: list[tuple] = []

    def controlled(self, name: str, *values, controls, targets) -> None:
        """Gate ``name`` on ``targets``, applied when all ``controls`` are 1."""
        qubits = (*controls, *targets)
        self.gates.append(("controlled", qubits, len(controls), name, *values))

    def __getattr__(self, name: str) -> Callable:
        if name not in GATES:
            raise AttributeError(f"unknown gate {name!r}")
        n_qubits, n_values = GATES[name]

        def gate(*arguments) -> None:
            if name == "pauli_rot":  # angle, word, then one qubit per letter
                values, qubits = arguments[:2], arguments[2:]
            elif name in ("unitary", "amplitudes"):
                values, qubits = arguments[:1], arguments[1:]
            else:
                values, qubits = arguments[:n_values], arguments[n_values:]
                if len(arguments) != n_values + n_qubits:
                    raise ValueError(
                        f"{name!r} takes {n_values} value(s) and then "
                        f"{n_qubits} qubit(s), got {len(arguments)} argument(s)"
                    )
            self.gates.append((name, tuple(qubits), *values))

        return gate


def record(build: Callable, n_qubits: int) -> Callable[..., Circuit]:
    """Turn a function of gate calls into a function that returns a circuit.

    Args:
        build: ``build(ops, *args)`` that calls gates on ``ops``. Values come
            first and qubits last, as in ``ops.ry(angle, qubit)`` and
            ``ops.cx(control, target)``. It only writes gates down, so it cannot
            use the result of a measurement.
        n_qubits: Number of qubits.

    Returns:
        A function with the remaining arguments of ``build``.

    Raises:
        ValueError: When called, if a gate does not fit.

    Example:
        >>> from qcml.circuits import record
        >>> def build(ops, angle):
        ...     ops.ry(angle, 0)
        ...     ops.cx(0, 1)
        >>> record(build, n_qubits=2)(0.5).gates
        (('ry', (0,), 0.5), ('cx', (0, 1)))
    """

    def make(*args, **kwargs) -> Circuit:
        ops = _Recorder()
        build(ops, *args, **kwargs)
        return Circuit(n_qubits, ops.gates)

    return make
