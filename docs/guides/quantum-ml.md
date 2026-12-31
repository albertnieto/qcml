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

## Which waves can the model draw? The Fourier spectrum

When data enters a circuit as a rotation angle, the model's output is a sum of
waves (sines and cosines) of the data. The circuit fixes **which frequencies**
(how fast the waves wiggle) are possible; training only changes how strong each
one is ([Schuld, Sweke and Meyer](https://arxiv.org/abs/2008.08605)). A model
cannot learn a pattern that wiggles faster than its highest frequency.

```python
from qcml.algorithms.spectrum import fourier_coefficients, frequencies
from qcml.backends import get_backend
from qcml.circuits import Circuit, Parameter

circuit = Circuit(
    1,
    [
        ("rx", (0,), Parameter(0)),  # the data
        ("ry", (0,), Parameter(1)),  # a trained angle
        ("rx", (0,), Parameter(0)),  # the data again
    ],
)
print(frequencies(circuit, inputs=[0])[0])  # -2 -1 0 1 2


def model(x):
    params = [x[0], 0.8]
    return float(get_backend().expectation(circuit, [("Z", 1.0)], params))


print(fourier_coefficients(model, n_inputs=1, degree=2).round(3))
```

## Will it be hard to train? The Lie algebra

The trained gates of a circuit can only move the state in certain directions.
Counting them all, including those reached by combining gates, gives the
dimension of the **dynamical Lie algebra**. If it grows exponentially with the
number of qubits, training signals usually become too small to use (a *barren
plateau*, see [Ragone and others](https://arxiv.org/abs/2309.09342)).

```python
from qcml.algorithms import hardware_efficient
from qcml.algorithms.spectrum import lie_algebra_dimension

for qubits in (2, 3, 4):
    print(qubits, lie_algebra_dimension(hardware_efficient(qubits, layers=3)))
    # 15, 63, 255: that is 4**qubits - 1, everything. Hard to train when large.

# rotations of each qubit and links between neighbours only: grows slowly
print(lie_algebra_dimension(["XII", "IXI", "IIX", "ZZI", "IZZ"]))  # 15
```

It works for up to 6 qubits, which is enough to see how the number grows.
The largest cases can take about a minute.

## Effective dimension: how many settings actually matter

The example in this section needs `pip install "qcml[pennylane]"`.

A model has adjustable numbers (its *parameters*). Some may do nothing, or do the
same as others. The **effective dimension** (Abbas and others, 2021) counts the
directions that really change what the model says. It is built from the *Fisher
information*, which measures how strongly the outputs react to each parameter.

Give it a function that returns the chance of each outcome, written with JAX:

```python
import numpy as np
import pennylane as qml

from qcml.algorithms.diagnostics import effective_dimension, fisher_information


@qml.qnode(qml.device("default.qubit", wires=2), interface="jax")
def model(theta, x):
    qml.AngleEmbedding(x, wires=[0, 1])
    qml.RY(theta[0], wires=0)
    qml.RY(theta[1], wires=1)
    qml.CNOT(wires=[0, 1])
    qml.RY(theta[2], wires=0)
    qml.RZ(theta[3], wires=0)  # right before measuring: it does nothing
    return qml.probs(wires=[0, 1])


data = np.random.default_rng(0).uniform(-1, 1, (20, 2))
print(fisher_information(model, [0.3, 0.4, 0.5, 0.6], data).round(2))
print(effective_dimension(model, data, n_params=4, n_data=10_000))
```

The last row of the first output is zero: the fourth parameter does nothing.

- `n_params=` averages over random parameter values. `params=` uses values you
  give, for example trained ones.
- The result depends on `n_data`, the number of data points you would train on.
  Compare models with the same `n_data`, and divide by the number of parameters.
- A larger value does **not** by itself mean better predictions.

## Classical surrogates: can a normal computer copy the model?

A circuit that receives its inputs as rotation angles can only compute a sum of
a few waves: cosines and sines of the inputs, with whole-number **frequencies**
(how fast each wave repeats). A **surrogate** is a classical model that uses the
same waves.

```python
import numpy as np

from qcml.algorithms import RandomFourierSurrogate, fourier_surrogate
from qcml.backends import get_backend
from qcml.circuits import Circuit, Parameter

# a "trained" model: the two parameters are the inputs x1 and x2
circuit = Circuit(
    2,
    [
        ("ry", (0,), 0.3),
        ("rx", (0,), Parameter(0)),
        ("rx", (1,), Parameter(1)),
        ("cx", (0, 1)),
        ("ry", (1,), 1.1),
    ],
)
observable = [("ZZ", 1.0)]

copy = fourier_surrogate(circuit, observable)
X = np.random.default_rng(0).uniform(0, 2 * np.pi, (20, 2))
quantum = get_backend().expectation(circuit, observable, X)
print(np.abs(copy.predict(X) - quantum).max())  # close to 0: an exact copy

# learn from data with a random part of the frequencies
learned = RandomFourierSurrogate((1, 1), n_frequencies=20).fit(X, quantum)
print(learned.score(X, quantum))
```

- `fourier_surrogate` (Schreiber, Eisert and Meyer,
  [arXiv:2206.11740](https://arxiv.org/abs/2206.11740)) runs the quantum model
  on a grid of points and gets every coefficient. The grid grows exponentially
  with the number of inputs.
- `RandomFourierSurrogate` (Landman et al.,
  [arXiv:2210.13200](https://arxiv.org/abs/2210.13200)) uses only some of the
  frequencies, so it also works with many inputs.
- `FourierSurrogate` trains a classical model on all of them from your data. It
  is a strong opponent for a quantum model in a benchmark.

See also `qcml.kernels.geometric_difference`, which asks a similar question
about quantum kernels.

## Quantum reservoir computing: only the last step is trained

A **reservoir** is a fixed, random system that is fed a sequence of numbers, one
at a time. It keeps a fading memory of the past. Only a simple weighted sum of
what is measured on it is trained, so training is one quick least-squares fit
(Fujii and Nakajima, [arXiv:1602.08159](https://arxiv.org/abs/1602.08159)).

```python
import numpy as np

from qcml.algorithms import QuantumReservoir
from qcml.algorithms.reservoir import narma, nmse

s = np.random.default_rng(0).uniform(0, 0.2, 2000)
target = narma(s, order=10)  # a standard test: it needs memory of 10 steps

model = QuantumReservoir(n_qubits=5, virtual_nodes=5, washout=200)
model.fit(s[:1500] / 0.2, target[:1500])  # inputs must be between 0 and 1
prediction = model.predict(s / 0.2)  # runs through the whole sequence again
print(nmse(target[1500:], prediction[1500:]))  # 0 is perfect
```

`virtual_nodes` is how often the reservoir is measured during one step: more
gives more numbers to learn from. The first `washout` steps are not used,
because the reservoir has not yet forgotten how it started. It is an ideal
simulation: no noise and no measurement errors.
