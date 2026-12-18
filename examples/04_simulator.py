"""Build and simulate small circuits with qcml's state-vector simulator.

Run: python examples/04_simulator.py
"""

import numpy as np

from qcml.simulator import QuantumCircuit, QuantumSimulator

# Bell state (|00> + |11>) / sqrt(2): a Hadamard, then a CNOT.
bell = QuantumCircuit(2).h(0).cnot(0, 1)
sim = QuantumSimulator(2, seed=7)
sim.run(bell)
print("Bell state probabilities:", np.round(sim.get_probabilities(), 3))

# GHZ state on 3 qubits: only |000> and |111> can be measured.
ghz = QuantumCircuit(3).h(0).cnot(0, 1).cnot(1, 2)
sim = QuantumSimulator(3, seed=7)
sim.run(ghz)
shots = sim.measure_all(num_shots=1000)
values, counts = np.unique(shots, return_counts=True)
print("GHZ measurement counts:", {f"{v:03b}": int(c) for v, c in zip(values, counts)})
