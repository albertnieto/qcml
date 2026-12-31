# Data encodings

To use a quantum computer on your data, the numbers must first be written into
the qubits. The circuit that does this is the **data encoding**. It decides a
lot about what a quantum model can learn, so it is worth trying several.

An encoding in qcml is an object you can give to kernels and models.

```python
import numpy as np

from qcml.encoding import AngleEncoding

encoding = AngleEncoding()
x = np.array([0.3, -0.5])

print(encoding.circuit(x).gates)  # the circuit for this data point
print(encoding(x, [0.7, 0.2]))  # how alike two points are, from 0 to 1
```

The last line is a **quantum kernel**: the chance that the two circuits give the
same state.

## Ready-made encodings

| Class | What it does |
| --- | --- |
| `AngleEncoding` | Each feature turns one qubit. Simple and cheap. |
| `IQPEncoding` | Also links every pair of features. |
| `HardwareEfficientEncoding` | Turns and `CNOT` gates in layers; suits real machines. |
| `ChebyshevEncoding` | Gives polynomials; inputs between -1 and 1. |

`n_qubits=` can be larger than the number of features: features are then
repeated, which lets a model follow more complicated shapes.

## Use it in a model

```python
from qcml.encoding import HardwareEfficientEncoding
from qcml.models import QuantumKernelRidge, SVCCustom

X = np.random.default_rng(0).uniform(-1, 1, (20, 2))
labels = (X[:, 0] > X[:, 1]).astype(int)

classifier = SVCCustom(kernel=HardwareEfficientEncoding()).fit(X, labels)
regressor = QuantumKernelRidge(kernel=AngleEncoding(n_qubits=4)).fit(X, X[:, 0])
```

`QuantumNeuralNetworkRegressor(encoding=...)` takes one too. The classifiers
taken from the XanaduAI benchmarks keep their own circuits, so that their
results stay comparable.

A kernel model that scales data for you (`QuantumKernelRidge`, `QuantumSVR`,
`QuantumGaussianProcess`) turns each feature into the range -π/2 to π/2 first.
With `ChebyshevEncoding` use `SVCCustom` or `KernelRidgeCustom` instead, and
scale your data to between -1 and 1 yourself.

## Derivatives

A **derivative** says how much an output changes when an input changes a little.
Encodings give exact ones:

```python
# the average of Z on the first qubit, and its change with each feature
observable = [("ZI", 1.0)]
print(encoding.expectation(x, observable))
print(encoding.expectation_derivative(x, observable))

print(encoding.state_derivative(x).shape)  # (features, amplitudes)
print(encoding.kernel_derivative([x], [[0.7, 0.2]]))
```

`expectation_derivative` also works on a
[real computer](real-hardware.md). The other two need the state, so they only
work on a simulator.

## Write your own

Define `gates`: the list of gates for one data point. Use `jax.numpy` for any
maths on the data, so that the derivatives can be worked out.

This example needs `pip install "qcml[jax]"`.

```python
import jax.numpy as jnp

from qcml.encoding import Encoding


class SineEncoding(Encoding):
    def gates(self, x):
        return [
            ("ry", (0,), jnp.sin(x[0])),
            ("ry", (1,), x[1] ** 2),
            ("cx", (0, 1)),
        ]


mine = SineEncoding()
print(mine.gram_matrix(X[:3], X[:3]).round(3))
```

Inside your own PennyLane circuit, call `mine.apply(x)`.
