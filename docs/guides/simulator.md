# Simulator

!!! warning "Deprecated"

    `qcml.simulator` will be removed in qcml 1.0 and gets no new features. Use
    [PennyLane](https://pennylane.ai) instead.

`qcml.simulator` is a small state-vector simulator for teaching and quick
tests. (The kernels and models use PennyLane, not this simulator.)

A circuit with `n` qubits is described by `2**n` complex numbers, one per
basis state. A gate changes these numbers. Memory and time double with each
qubit, so 25 qubits need about 0.5 GB.

```python
import numpy as np
from qcml.simulator import QuantumCircuit, QuantumSimulator

circuit = QuantumCircuit(3).h(0).cnot(0, 1).cnot(1, 2)  # a GHZ state
sim = QuantumSimulator(3, seed=7)
sim.run(circuit)

sim.get_probabilities()  # [0.5 0 0 0 0 0 0 0.5]
sim.measure_all(num_shots=1000)  # array of 1000 basis-state numbers: 0 or 7
sim.state  # the complex state vector
```

## Gates

Methods return the circuit, so calls can be chained.

| Method | Gate |
| --- | --- |
| `x(q)`, `y(q)`, `z(q)` | Pauli gates |
| `h(q)` | Hadamard |
| `s(q)`, `t(q)` | Phase gates (quarter and eighth turn) |
| `rx(q, theta)`, `ry(q, theta)`, `rz(q, theta)` | Rotations by angle `theta` (radians) |
| `cnot(control, target)`, `cz(control, target)` | Controlled gates |
| `swap(q1, q2)` | Swap two qubits |
| `add_gate(...)` | Your own unitary matrix |

## Qubit order

Qubit 0 is the **most significant** bit of the basis-state number, as in
PennyLane. In `|q0 q1 q2>`, the state `|100>` has number 4.

## Backends

```python
QuantumSimulator(3, backend="numpy")  # default
QuantumSimulator(3, backend="jax")
QuantumSimulator(3, backend="torch")  # needs qcml[torch]
```

An unknown backend raises `ValueError`. The simulator is checked against
PennyLane in the test suite.

## Measuring

`measure_all(num_shots)` samples basis states with the Born rule and does not
change the state. With `seed=` the samples are reproducible.
