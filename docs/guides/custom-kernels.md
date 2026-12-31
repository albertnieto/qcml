# Your own quantum kernel

**Short answer to "are the kernels fixed or can I change them?":** the kernels in
`qcml.kernels` (IQP, angle, amplitude, separable, projected) are *fixed* circuits. You can
change their settings (`repeats`, `rotation`, `gamma`, ...), but not the circuit. To
change the circuit itself, use the tools on this page: they take **your** circuit and
return a kernel that is as fast as the built-in ones (every data point is simulated once,
not once per pair).

| You want to change | How |
| --- | --- |
| The data embedding (which gates, in which order) | `fidelity_kernel(embedding)` |
| A trainable ansatz inside the circuit | give `embedding(x, wires, params)` and pass `params` |
| Train that ansatz on your data | `train_kernel_alignment(kernel, X, y, params)` |
| What is measured (projected kernels) | `projected_kernel(embedding, observables=[...])` |
| The number of qubits (extra qubits, entanglers) | `n_qubits=...` |
| The simulator | `dev_type="default.qubit"` (any PennyLane device) |

The code on this page needs `pip install "qcml[pennylane]"`.

## The circuit is a function

Your circuit is a Python function that applies [PennyLane](https://pennylane.ai) gates.
It gets one data point `x` and the list of qubits `wires`:

```python
import numpy as np
import pennylane as qml
from qcml.kernels import fidelity_kernel


def embedding(x, wires):
    qml.AngleEmbedding(x, wires=wires, rotation="Y")  # one feature per qubit
    qml.CNOT(wires=wires)  # entangle (2 qubits)


kernel = fidelity_kernel(embedding)
X = np.array([[0.1, 0.2], [0.8, 0.3], [1.5, 2.0]])
K = np.asarray(kernel.gram_matrix(X, X))  # K[i, j] = |<phi(x_j)|phi(x_i)>|^2

# some data to train on: two features, labels -1 and 1
X_train = np.random.default_rng(0).uniform(0, 3, size=(20, 2))
y_train = np.where(X_train[:, 0] > X_train[:, 1], 1, -1)
```

`fidelity_kernel` computes `k(x, x') = |⟨φ(x')|φ(x)⟩|²` for the state `|φ(x)⟩` that your
circuit prepares from `|0…0⟩`. It is always a valid kernel: symmetric, positive
semi-definite, `k(x, x) = 1`, values between 0 and 1. By default there is one qubit per
feature; give `n_qubits` for more.

Use the kernel anywhere a kernel is accepted:

```python
from qcml.models import SVCCustom

model = SVCCustom(kernel=kernel, C=10).fit(X_train, y_train)
```

Everything works with a JAX-based simulation, so use `jax.numpy` for any maths on `x` or on
trainable parameters.

## A trainable ansatz

Add a third argument `params`, and pass the values when you use the kernel:

```python
def circuit(x, wires, params):
    for w in wires:  # trainable gates BEFORE the data
        qml.RX(params[w], wires=w)
    qml.AngleEmbedding(x, wires=wires, rotation="Y")


kernel = fidelity_kernel(circuit)
K = kernel.gram_matrix(X, X, params=np.array([0.3, 1.2]))
```

!!! warning "Where the trainable gates go"
    In a **fidelity** kernel, gates applied *after the last data-dependent gate* cancel
    out: `|⟨φ(x')|V†V|φ(x)⟩|² = |⟨φ(x')|φ(x)⟩|²` for any fixed `V`. Training them changes
    nothing, and the training loop will show a flat alignment. Put trainable gates
    before the data gates or between data-encoding layers. The same happens when the
    trainable gate is a rotation about the same axis as the data rotation and acts
    right before it (`RY(θ)` then `RY(x)` is `RY(θ + x)`: `θ` cancels in
    `x - x'`), which is why the example uses `RX` before a `Y` embedding. (In a *projected* kernel, a
    trailing gate matters only if the measured observables are incomplete: with X, Y and Z on every qubit a one-qubit rotation just permutes the three values, so the kernel does not change; with, say, only Z it does.)

## Training the ansatz

`train_kernel_alignment` maximises the **kernel-target alignment** with your labels
(see [Compare kernels](kernel-analysis.md)) by gradient ascent. The gradient is exact (it
comes from JAX through the simulation), and each step simulates every training point once.

```python
from qcml.kernels import train_kernel_alignment

start_params = np.array([0.3, 1.2])
params, history = train_kernel_alignment(
    kernel, X_train, y_train, start_params, steps=60, learning_rate=0.1
)
```

`history` has the alignment before each step, so you can see whether it learns. Use
only the training data for this, as for any fitting.

## Choosing what is measured: projected kernels

A projected kernel measures observables on the embedded state and compares the numbers
with a Gaussian: `k(x, x') = exp(-γ Σ_o (⟨o⟩ₓ − ⟨o⟩ₓ')²)`. By default `projected_kernel`
measures every one-qubit X, Y and Z, as Huang et al. do. Choose your own:

```python
from qcml.kernels import projected_kernel, pauli_observables

measured = [qml.PauliZ(0) @ qml.PauliZ(1), qml.PauliX(0) @ qml.PauliX(1)]
kernel = projected_kernel(circuit, observables=measured, gamma=2.0)
K = kernel.gram_matrix(X, X, params=params)  # `params`: the trained ones, from above

# or: only Z on every qubit, plus neighbouring Z Z correlators
kernel = projected_kernel(
    circuit, observables=lambda n: pauli_observables(n, "Z", pairs=True)
)
```

`kernel.features(X, params=...)` returns the measured values of every data point, so you can look at
what the kernel sees. Without `gamma`, the bandwidth is chosen from the data
(`1 / (n_features · Var[features])` of the second data set) like
`qcml.kernels.projected_quantum_kernel`; a single pair of points then needs an explicit
`gamma`.

## Check: it contains the built-in kernels

With the same circuit, the custom kernels give the **same numbers** as the built-in ones
(this is tested to 10 decimal places):

```python
fidelity_kernel(lambda x, wires: qml.IQPEmbedding(x, wires=wires, n_repeats=2))
#   == iqp_embedding_kernel with repeats=2
projected_kernel(lambda x, wires: qml.IQPEmbedding(x, wires=wires, n_repeats=2))
#   == projected_quantum_kernel with embedding="IQP"
```

## A complete example

`examples/07_custom_quantum_kernel.py` builds an entangling circuit with trainable
rotations, trains it on the `make_circles` data (80 points, 2 qubits), and uses it in an
SVM. A real run (about 9 seconds):

```text
alignment on the training data: 0.207 -> 0.491
untrained  test accuracy 0.84, test alignment 0.271
trained    test accuracy 1.00, test alignment 0.532
projected kernel, measuring ZZ and XX: test accuracy 0.84
```

Training raised the alignment on the training data, and it also rose on the test data
(0.271 to 0.532), which is the sign that the circuit learned something that carries over.
This is one seed on 80 points, so read it as an illustration of the workflow, not as a
benchmark. For a fair comparison over many seeds, use
[`run_benchmark`](compare-models.md).

## Limits

- Simulation cost grows as `2^n_qubits` in memory: 10 to 14 qubits is comfortable on a
  laptop.
- Shot noise and hardware noise are not modelled: the kernels are exact overlaps.
- The circuit must be differentiable by JAX for `train_kernel_alignment` (standard
  PennyLane gates are).
