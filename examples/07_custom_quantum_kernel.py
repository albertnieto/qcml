"""Build a quantum kernel from your own circuit, train it, and use it in an SVM.

You choose the circuit (embedding and trainable ansatz) and, for the projected kernel,
what is measured. Run: python examples/07_custom_quantum_kernel.py
"""

import numpy as np
import pennylane as qml
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from qcml.kernels import (
    fidelity_kernel,
    kernel_target_alignment,
    pauli_observables,
    projected_kernel,
    train_kernel_alignment,
)
from qcml.models import SVCCustom

X, y = make_circles(n_samples=80, noise=0.08, factor=0.4, random_state=0)
y = 2 * y - 1  # labels -1 and 1
X = MinMaxScaler((0, np.pi)).fit_transform(X)  # features become rotation angles
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=0, stratify=y
)


def circuit(x, wires, params):
    """Trainable rotations first, then the data, then one more trainable layer."""
    for w in wires:
        qml.RY(params[w], wires=w)
        qml.RZ(params[2 + w], wires=w)
    qml.AngleEmbedding(x, wires=wires, rotation="Y")
    qml.CNOT(wires=wires)  # entangle the two qubits
    for w in wires:
        qml.RY(x[w] * params[4 + w], wires=w)  # data re-uploaded with a trained weight


kernel = fidelity_kernel(circuit)

start = np.random.default_rng(1).uniform(0, 2 * np.pi, 6)
trained, history = train_kernel_alignment(
    kernel, X_train, y_train, start, steps=60, learning_rate=0.1
)
print(f"alignment on the training data: {history[0]:.3f} -> {history[-1]:.3f}")

for name, params in [("untrained", start), ("trained", trained)]:
    model = SVCCustom(kernel=kernel, kernel_params={"params": params}, C=10)
    model.fit(X_train, y_train)
    K_test = np.asarray(kernel.gram_matrix(X_test, X_test, params=params))
    print(
        f"{name:10s} test accuracy {model.score(X_test, y_test):.2f}, "
        f"test alignment {kernel_target_alignment(K_test, y_test, centered=True):.3f}"
    )

# Choose what is measured: here only the two-qubit correlators Z0 Z1 and X0 X1.
measured = [qml.PauliZ(0) @ qml.PauliZ(1), qml.PauliX(0) @ qml.PauliX(1)]
projected = projected_kernel(circuit, observables=measured, gamma=2.0)
model = SVCCustom(kernel=projected, kernel_params={"params": trained}, C=10)
print(
    f"projected kernel, measuring ZZ and XX: test accuracy "
    f"{model.fit(X_train, y_train).score(X_test, y_test):.2f}"
)
print(f"(all one-qubit Paulis would be {len(pauli_observables(2))} measurements)")
