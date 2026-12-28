"""Describe small circuits and simulate them.

Run: python examples/04_circuits.py
"""

import numpy as np

from qcml.backends import get_backend
from qcml.circuits import Circuit

backend = get_backend("pennylane")

# Bell state (|00> + |11>) / sqrt(2): a Hadamard, then a CNOT.
bell = Circuit(2, [("h", (0,)), ("cx", (0, 1))])
print("Bell state probabilities:", np.round(backend.probabilities(bell), 3))

# GHZ state on 3 qubits: only |000> and |111> can be measured.
ghz = Circuit(3, [("h", (0,)), ("cx", (0, 1)), ("cx", (1, 2))])
shots = backend.sample(ghz, shots=1000, seed=7)  # one row of bits per measurement
rows, counts = np.unique(shots, axis=0, return_counts=True)
print(
    "GHZ measurement counts:",
    {"".join(map(str, row)): int(count) for row, count in zip(rows, counts)},
)
