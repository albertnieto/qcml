"""Block encoding, QSVT and a quantum walk.

Run: python examples/09_matrix_methods.py
"""

import numpy as np
from numpy.polynomial import chebyshev

from qcml.algorithms import block_encode, coined_walk, qsp_phases, qsvt_circuit
from qcml.backends import get_backend

backend = get_backend("pennylane")

# Put a matrix inside a circuit. The matrix divided by alpha is one corner of it.
matrix = np.array([[0.9, 0.3], [0.3, -0.2]])
encoding = block_encode(matrix)
print(f"block encoding: alpha = {encoding.alpha:.4f}, qubits = 2")

# QSVT: apply the polynomial 0.5 T_1(x) + 0.3 T_3(x) to matrix / alpha.
coefficients = [0, 0.5, 0, 0.3]
circuit = qsvt_circuit(encoding, qsp_phases(coefficients))
# Qubits 0 and 1 are extra qubits, so the first two amplitudes hold the answer
# for the start state |0> of the system.
got = np.asarray(backend.state(circuit))[:2].real

values, vectors = np.linalg.eigh(matrix / encoding.alpha)
exact = (vectors * chebyshev.chebval(values, coefficients)) @ vectors.T
print("QSVT:  ", np.round(got, 6))
print("exact: ", np.round(exact[:, 0], 6))

# A quantum walk on a ring of 64 places spreads much faster than a random walk.
steps = 20
start = [("h", (0,)), ("s", (0,))]  # a coin start that favours no side
walk = coined_walk(6, steps, start=32, coin_state=start)
distance = np.arange(64) - 32
spread = np.sqrt(walk.probabilities @ distance**2)
print(f"after {steps} steps: quantum walk {spread:.1f} places,")
print(f"                random walk {np.sqrt(steps):.1f} places")
