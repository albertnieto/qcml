"""Search, phase estimation and time evolution: algorithms with no training.

Run: python examples/08_search_and_phase.py
"""

import numpy as np
from scipy.linalg import expm

from qcml.algorithms import (
    amplitude_estimation,
    grover,
    phase_estimation,
    trotter_circuit,
)
from qcml.backends import get_backend
from qcml.circuits import Circuit
from qcml.problems import transverse_field_ising

# Grover search: find one wanted bit string among 2**5 = 32.
found = grover(5, ["10110"])
print(f"search: found {found.best_bits} with chance {found.probability:.3f}")
print(f"        using {found.iterations} repeats")

# Phase estimation: read the number 0.3 hidden in a gate, to 5 binary digits.
gate = Circuit(1, [("p", (0,), 2 * np.pi * 0.3)])
one = Circuit(1, [("x", (0,))])  # the state the gate multiplies by that phase
print("phase estimation:", phase_estimation(gate, 5, one).phase)

# Amplitude estimation: how likely is the answer "11"?
biased = Circuit(2, [("ry", (0,), 1.2), ("ry", (1,), 1.2)])
estimate = amplitude_estimation(biased, ["11"], n_phase_qubits=6).probability
exact_chance = np.sin(0.6) ** 4
# Known error limit with 6 binary digits (holds in at least 81% of runs).
limit = 2 * np.pi * np.sqrt(exact_chance * (1 - exact_chance)) / 2**6
limit += (np.pi / 2**6) ** 2
print(f"amplitude estimation: {estimate:.4f}, exact {exact_chance:.4f}")
print(f"                      error at most about {limit:.4f}")

# Time evolution of a chain of 3 spins for time 1: more steps, smaller error.
hamiltonian = transverse_field_ising(3, field=0.7)
exact = expm(-1j * hamiltonian.matrix())[:, 0]
backend = get_backend("pennylane")
for steps in (5, 10, 20):
    state = backend.state(trotter_circuit(hamiltonian, 1.0, steps=steps, order=2))
    error = np.linalg.norm(np.asarray(state) - exact)
    print(f"time evolution, {steps:2d} steps: error {error:.5f}")
