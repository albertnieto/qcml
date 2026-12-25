# Quantum machine learning methods

Each method here follows a published paper.

## Born machine: a model that creates new data

A **generative model** learns what a set of examples looks like and then makes
new ones. A **Born machine** (Liu and Wang,
[arXiv:1804.04168](https://arxiv.org/abs/1804.04168)) does this with a quantum
circuit: every measurement of the circuit gives a string of 0s and 1s. Training
changes the circuit until the strings come up about as often as in the data.

```python
import numpy as np

from qcml.algorithms import QuantumCircuitBornMachine

# "bars and stripes": the 2 x 2 images with only rows or only columns filled
data = np.array(
    [
        [0, 0, 0, 0],
        [1, 1, 0, 0],
        [0, 0, 1, 1],
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [1, 1, 1, 1],
    ]
)

model = QuantumCircuitBornMachine(depth=4, max_iterations=300).fit(data)
print(model.loss_history_[-1])  # close to 0
print(model.sample(5, random_state=1))  # five new images
```

The **loss** is the maximum mean discrepancy: a number that is 0 only when the
model and the data have the same probabilities. The gradient (the direction in
which to change the circuit) is computed exactly from the circuit.

| Setting | Meaning |
| --- | --- |
| `depth` | Number of layers of `cx` gates. More layers can learn more. |
| `pairs` | Which qubits are linked. By default a Chow-Liu tree: it links the bits that depend on each other most in the data. |
| `bandwidths` | Widths of the Gaussian kernels in the loss. |
| `optimizer` | `"L-BFGS-B"` for exact gradients, `"adam"` for noisy ones. |
| `shots` | Train from this many samples per step, as a real computer would. |

It is simulated exactly, for at most 12 bits.

## Quantum autoencoder: compressing quantum data

An **autoencoder** squeezes data into fewer numbers and then rebuilds it. The
quantum version (Romero, Olson and Aspuru-Guzik,
[arXiv:1612.02806](https://arxiv.org/abs/1612.02806)) squeezes quantum states
into fewer qubits. A circuit is trained until the qubits to be thrown away
always read 0; running it backwards then rebuilds the state.

```python
import numpy as np

from qcml.algorithms import QuantumAutoencoder

# 6 states of 4 qubits that are all mixes of |1100> and |0011>
angles = np.linspace(0.1, 1.2, 6)
states = np.zeros((6, 16))
states[:, 0b1100] = np.cos(angles)
states[:, 0b0011] = -np.sin(angles)

model = QuantumAutoencoder(n_latent=1, max_iterations=60).fit(states)
print(model.cost_)  # close to 1: nothing is lost
print(model.encode(states).shape)  # (6, 2, 2): one qubit is left of four
print(model.fidelities(states).min())  # close to 1: rebuilt correctly
```

The **fidelity** says how alike two states are: 1 means the same. `encode`
returns density matrices (the description of a qubit that may be partly
unknown), and `decode` rebuilds from them. `model="A"` or `"B"` picks one of the
paper's two circuits. States of up to 8 qubits are simulated.

## Checking a circuit before training it

Three numbers tell you something about a circuit with adjustable values before
you spend time training it.

```python
from qcml.algorithms import (
    entangling_capability,
    expressibility,
    gradient_variance,
    hardware_efficient,
    random_layered_circuit,
)

circuit = hardware_efficient(3, layers=2)
print(expressibility(circuit))  # lower: reaches more kinds of states
print(entangling_capability(circuit))  # 0 to 1: how much it links the qubits

for n in (2, 4, 6):
    mean, variance = gradient_variance(
        lambda rng, n=n: random_layered_circuit(n, 10 * n, seed=rng),
        [("ZZ" + "I" * (n - 2), 1.0)],
    )
    print(n, variance)  # falls quickly as qubits are added
```

- **Expressibility** (Sim, Johnson and Aspuru-Guzik,
  [arXiv:1905.10876](https://arxiv.org/abs/1905.10876)) compares the states the
  circuit makes with completely random states. 0 means no difference. Compare
  circuits with the same `n_pairs` and `bins`.
- **Entangling capability** (same paper) is the average amount of entanglement
  (how strongly the qubits depend on each other) in those states.
- **Gradient variance** tests for a **barren plateau** (McClean et al.,
  [arXiv:1803.11173](https://arxiv.org/abs/1803.11173)): the gradient, which
  tells the training where to go, becomes almost 0 everywhere. If the variance
  shrinks by a fixed factor for each added qubit, large versions of the circuit
  will be very hard to train.
