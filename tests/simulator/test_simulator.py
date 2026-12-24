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

"""State-vector simulator: gates, circuits, backends and sampling."""

from __future__ import annotations

import math

import numpy as np
import pytest

from qcml.simulator import (
    GATES,
    QuantumCircuit,
    QuantumSimulator,
    current_backend,
    get_backend,
    set_backend,
)
from tests.conftest import array_backends


def state(sim) -> np.ndarray:
    s = sim.state
    return np.asarray(s.detach() if hasattr(s, "detach") else s)


# --------------------------------------------------------------------------- #
# Gates
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", sorted(GATES))
def test_every_gate_is_unitary(name):
    n_qubits, builder = GATES[name]
    kwargs = {"theta": 0.37} if name in {"RX", "RY", "RZ"} else {}
    U = np.asarray(builder(backend=get_backend("numpy"), **kwargs))
    assert U.shape == (2**n_qubits, 2**n_qubits)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(2**n_qubits), atol=1e-12)


def test_t_gate_squared_is_s_gate():
    bk = get_backend("numpy")
    T = np.asarray(GATES["T"][1](backend=bk))
    S = np.asarray(GATES["S"][1](backend=bk))
    np.testing.assert_allclose(T @ T, S, atol=1e-12)


# --------------------------------------------------------------------------- #
# Circuits
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("backend", array_backends())
def test_bell_state(backend):
    sim = QuantumSimulator(2, backend=backend)
    sim.run(QuantumCircuit(2).h(0).cnot(0, 1))
    expected = np.array([1, 0, 0, 1]) / math.sqrt(2)
    np.testing.assert_allclose(state(sim), expected, atol=1e-6)


@pytest.mark.parametrize("backend", array_backends())
def test_ghz_state_on_five_qubits(backend):
    circuit = QuantumCircuit(5).h(0)
    for q in range(4):
        circuit.cnot(q, q + 1)
    sim = QuantumSimulator(5, backend=backend)
    sim.run(circuit)
    probs = np.asarray(state(sim)) ** 2
    assert probs[0] == pytest.approx(0.5, abs=1e-6)
    assert probs[-1] == pytest.approx(0.5, abs=1e-6)


def test_qubit_zero_is_the_most_significant_bit():
    sim = QuantumSimulator(3)
    sim.run(QuantumCircuit(3).x(0))
    assert np.argmax(np.abs(state(sim))) == 0b100


def test_cnot_respects_control_and_target_order():
    sim = QuantumSimulator(2)
    sim.run(QuantumCircuit(2).x(1).cnot(1, 0))  # control is qubit 1
    assert np.argmax(np.abs(state(sim))) == 0b11


def test_matches_pennylane_on_a_random_circuit():
    qml = pytest.importorskip("pennylane")
    rng = np.random.default_rng(0)
    n = 4
    ops = {
        "h": qml.Hadamard, "x": qml.PauliX, "y": qml.PauliY, "z": qml.PauliZ,
        "s": qml.S, "t": qml.T, "rx": qml.RX, "ry": qml.RY, "rz": qml.RZ,
        "cnot": qml.CNOT, "cz": qml.CZ, "swap": qml.SWAP,
    }  # fmt: skip
    circuit, program = QuantumCircuit(n), []
    for _ in range(40):
        name = str(rng.choice(list(ops)))
        if name in {"cnot", "cz", "swap"}:
            wires = [int(w) for w in rng.choice(n, 2, replace=False)]
            getattr(circuit, name)(*wires)
            program.append((name, wires, ()))
        elif name in {"rx", "ry", "rz"}:
            wire, theta = int(rng.integers(n)), float(rng.uniform(0, 2 * np.pi))
            getattr(circuit, name)(wire, theta)
            program.append((name, [wire], (theta,)))
        else:
            wire = int(rng.integers(n))
            getattr(circuit, name)(wire)
            program.append((name, [wire], ()))

    @qml.qnode(qml.device("default.qubit", wires=n))
    def reference():
        for name, wires, args in program:
            ops[name](*args, wires=wires)
        return qml.state()

    sim = QuantumSimulator(n)
    sim.run(circuit)
    np.testing.assert_allclose(state(sim), np.asarray(reference()), atol=1e-10)


def test_custom_unitary():
    iswap = np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]])
    sim = QuantumSimulator(2)
    sim.run(QuantumCircuit(2).x(0).add_gate("ISWAP", [0, 1], {"matrix": iswap}))
    np.testing.assert_allclose(state(sim), [0, 1j, 0, 0], atol=1e-12)


def test_circuit_records_gates_and_supports_chaining():
    qc = QuantumCircuit(3).x(0).h(1).rx(2, 0.5)
    assert len(qc) == 3
    assert qc.gates[0] == {"name": "X", "targets": [0]}
    assert qc.gates[2] == {"name": "RX", "targets": [2], "params": {"theta": 0.5}}


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: QuantumCircuit(2).x(2), "out of range"),
        (lambda: QuantumCircuit(2).cnot(1, 1), "same qubit"),
        (lambda: QuantumCircuit(2).add_gate("FOO", [0]), "Unknown gate"),
        (lambda: QuantumCircuit(0), "at least one qubit"),
    ],
)
def test_invalid_circuits_raise(build, message):
    with pytest.raises(ValueError, match=message):
        build()


def test_running_a_circuit_of_the_wrong_size_raises():
    with pytest.raises(ValueError, match="qubits"):
        QuantumSimulator(2).run(QuantumCircuit(3))


# --------------------------------------------------------------------------- #
# Sampling and backends
# --------------------------------------------------------------------------- #
def test_measurement_follows_probabilities():
    sim = QuantumSimulator(2, seed=0)
    sim.run(QuantumCircuit(2).h(0).cnot(0, 1))
    counts = np.bincount(np.asarray(sim.measure_all(4000)), minlength=4)
    assert counts[1] == counts[2] == 0
    assert abs(counts[0] - 2000) < 200


@pytest.mark.parametrize("backend", array_backends())
def test_seeded_measurements_are_reproducible(backend):
    def sample():
        sim = QuantumSimulator(3, backend=backend, seed=42)
        sim.run(QuantumCircuit(3).h(0).h(1).h(2))
        s = sim.measure_all(50)
        return np.asarray(s.detach() if hasattr(s, "detach") else s)

    np.testing.assert_array_equal(sample(), sample())


def test_jax_backend_is_differentiable():
    jax = pytest.importorskip("jax")

    def prob_one(theta):
        sim = QuantumSimulator(1, backend="jax")
        sim.run(QuantumCircuit(1).ry(0, theta))
        return sim.get_probabilities()[1]

    # P(1) = sin^2(theta / 2)  =>  dP/dtheta = sin(theta) / 2
    theta = 0.8
    assert float(jax.grad(prob_one)(theta)) == pytest.approx(
        math.sin(theta) / 2, rel=1e-5
    )


def test_set_backend_changes_the_default():
    previous = current_backend()
    try:
        set_backend("jax")
        assert QuantumSimulator(1).backend.name == "jax"
    finally:
        set_backend(previous)


def test_unknown_backend_raises():
    with pytest.raises(ValueError, match="Unsupported simulator backend"):
        set_backend("cirq")


def test_import_warns_about_removal():
    import importlib

    import qcml.simulator

    with pytest.warns(FutureWarning, match="removed in qcml 1.0"):
        importlib.reload(qcml.simulator)
