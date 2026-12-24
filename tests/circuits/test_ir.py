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

"""The backend-free circuit description."""

import subprocess
import sys

import numpy as np
import pytest

from qcml.circuits import Circuit, Parameter


def test_counts_parameters_and_binds_them():
    circuit = Circuit(2, [("ry", (0,), Parameter(1)), ("cx", (0, 1))])
    assert circuit.n_params == 2
    bound = circuit.bind([5.0, 0.3])
    assert bound.gates[0] == ("ry", (0,), 0.3)
    assert bound.n_params == 0


def test_scaled_parameter_binds_to_scale_times_value_plus_offset():
    circuit = Circuit(1, [("rz", (0,), Parameter(0, scale=-2.0, offset=1.0))])
    assert circuit.bind([0.5]).gates[0][2] == 0.0


@pytest.mark.parametrize(
    ("gates", "message"),
    [
        ([("nope", (0,))], "unknown gate"),
        ([("cx", (0,))], "acts on 2 qubits"),
        ([("cx", (1, 1))], "repeats a qubit"),
        ([("x", (2,))], "outside"),
        ([("x", (-1,))], "outside"),
        ([("rx", (0,))], "takes 1 value"),
        ([("x", (0,)), ("amplitudes", (0,), [1, 0])], "first gate"),
        ([("amplitudes", (0,), [1, 1])], "normalised"),
        ([("unitary", (0,), [[1, 1], [0, 1]])], "not unitary"),
        ([("pauli_rot", (0, 1), 0.1, "X")], "Pauli word"),
    ],
)
def test_rejects_invalid_gates(gates, message):
    with pytest.raises(ValueError, match=message):
        Circuit(2, gates)


def test_bind_with_too_few_values():
    with pytest.raises(ValueError, match="2 parameter"):
        Circuit(1, [("rx", (0,), Parameter(1))]).bind([0.1])


def test_inverse_reverses_gates_and_negates_angles():
    circuit = Circuit(2, [("s", (0,)), ("u", (1,), 0.1, 0.2, 0.3)])
    assert circuit.inverse().gates == (
        ("u", (1,), -0.1, -0.3, -0.2),
        ("p", (0,), -np.pi / 2),
    )


def test_import_loads_no_quantum_library():
    code = (
        "import sys, qcml.circuits; qcml.circuits.Circuit(1, [('h', (0,))]);"
        "print([m for m in ('pennylane', 'qiskit', 'torch', 'jax') if m in sys.modules])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "[]", out.stdout + out.stderr


def test_circuits_with_matrices_can_be_compared():
    def make(amplitude):
        return Circuit(
            1, [("amplitudes", (0,), amplitude), ("unitary", (0,), np.eye(2))]
        )

    assert make([1, 0]) == make(np.array([1.0, 0.0]))
    assert make([1, 0]) != make([0, 1])
    assert Circuit(1, [("x", (0,))]) != Circuit(2, [("x", (0,))])
    assert Circuit(1) != "circuit"
