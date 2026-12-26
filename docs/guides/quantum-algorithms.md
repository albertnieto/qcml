# Time evolution, phase estimation and search

The [variational algorithms](algorithms.md) adjust a circuit until a cost is
low. The algorithms on this page adjust nothing: the circuit is built from the
problem and run once.

A *unitary* is the table of numbers (a matrix) that describes what a circuit
does to the state of the qubits. All circuits here run on every
[backend](circuits.md). qcml simulates them, so keep problems small.

## Time evolution

A system with energy description `H` (a `PauliSum`, also called a
*Hamiltonian*) changes over a time `t` by the unitary `exp(-i H t)`. A circuit
can only approximate it when the terms of `H` do not *commute* (when the order
in which they act matters).

**Trotter** (a *product formula*) applies the terms one after another in many
small steps. A higher `order` is more accurate per step and uses more gates.

```python
import numpy as np
from scipy.linalg import expm

from qcml.algorithms import qdrift_circuit, trotter_circuit
from qcml.backends import get_backend
from qcml.problems import transverse_field_ising

hamiltonian = transverse_field_ising(3, field=0.7)
exact = expm(-1j * hamiltonian.matrix())[:, 0]  # t = 1, starting from |000>
backend = get_backend("pennylane")

for order in (1, 2, 4):
    state = backend.state(trotter_circuit(hamiltonian, 1.0, steps=10, order=order))
    print(order, np.linalg.norm(np.asarray(state) - exact))  # smaller and smaller
```

**qDRIFT** picks terms at random, large terms more often. Its gate count does
not grow with the number of terms, so it is useful when there are very many
small ones. One circuit is one random choice; average the results of several.

```python
states = [
    np.asarray(backend.state(qdrift_circuit(hamiltonian, 1.0, 300, seed=seed)))
    for seed in range(20)
]
chances = np.mean(np.abs(states) ** 2, axis=0)
print(np.abs(chances - np.abs(exact) ** 2).max())  # small
```

## Phase estimation

A unitary `U` has special states, its *eigenstates*, that it only multiplies by a
number `exp(2 pi i phi)`. **Phase estimation** reads `phi`, a number between 0
and 1, to a chosen number of binary digits (*bits*).

```python
from qcml.algorithms import phase_estimation
from qcml.circuits import Circuit

gate = Circuit(1, [("p", (0,), 2 * np.pi * 0.3)])  # phi = 0.3 for the state |1>
one = Circuit(1, [("x", (0,))])  # makes |1>
result = phase_estimation(gate, 5, one)
print(result.phase)  # 0.3125, the closest multiple of 1/32
```

`result.probabilities[m]` is the chance of the answer `m / 2**t`. With
`iterative=True` the same answer comes from one extra qubit that is measured and
reset once per bit, instead of `t` extra qubits:

```python
same = phase_estimation(gate, 5, one, iterative=True)
print(np.abs(same.probabilities - result.probabilities).max())  # 0 up to rounding
```

The unitary can be a circuit or a matrix. For example, the energies of a small
system are the phases of its time evolution:

```python
time = 0.5
evolution = expm(-1j * hamiltonian.matrix() * time)

# A circuit that makes the lowest state: a unitary whose first column is that state.
ground = np.linalg.eigh(hamiltonian.matrix())[1][:, 0]
rotate = np.linalg.qr(np.column_stack([ground, np.eye(8)[:, :7]]))[0]
rotate *= np.vdot(rotate[:, 0], ground)
prepare = Circuit(3, [("unitary", (0, 1, 2), rotate)])

found = phase_estimation(evolution, 6, prepare)
phase = (found.phase + 0.5) % 1 - 0.5  # read phases above 1/2 as negative
print(-2 * np.pi * phase / time, hamiltonian.ground_energy())  # close
```

## Search: amplitude amplification and Grover

Some circuit gives a wanted answer with a small chance `a`. **Amplitude
amplification** makes that chance close to 1 using about `1 / sqrt(a)` repeats,
where simply trying again would need about `1 / a`. **Grover's search** is the
case where all answers start out equally likely.

```python
from qcml.algorithms import amplitude_amplification, grover

found = grover(5, ["10110"])
print(found.best_bits, found.iterations, found.probability)  # 10110 4 0.999...

biased = Circuit(2, [("ry", (0,), 0.5), ("ry", (1,), 0.5)])
found = amplitude_amplification(biased, ["11"])
print(found.iterations, found.probability)
```

The number of repeats matters: after the best number the chance falls again.
Without `iterations`, qcml computes `a` by simulating the circuit. On real
hardware you would not know it; estimate it first.

## Amplitude estimation

**Amplitude estimation** measures that chance `a`. It runs phase estimation on
the amplification step, and its error falls like one over the number of repeats.

```python
from qcml.algorithms import amplitude_estimation

result = amplitude_estimation(biased, ["11"], n_phase_qubits=6)
print(result.probability, np.sin(0.25) ** 4)  # estimate and exact value
```

## Preparing a starting state

Many algorithms start from a special state instead of all zeros. These
functions return the circuit that builds it.

```python
from qcml.algorithms import (
    dicke_circuit,
    ghz_circuit,
    state_preparation_circuit,
    uniform_circuit,
    w_circuit,
)

ghz_circuit(4)  # all four qubits 0, or all four 1
w_circuit(4)  # exactly one qubit is 1, each with the same chance
dicke_circuit(4, 2)  # exactly two qubits are 1
uniform_circuit(5)  # the numbers 0 to 4, each with the same chance
state_preparation_circuit([1, 2j, 0, -1])  # any list of 2**n numbers
```

The first four need few gates. A general list of numbers needs about `2**n`
gates, so it only makes sense for a few qubits.

## Solving linear equations

The task: find the list of numbers `x` with `A x = b`, where `A` is a table of
numbers (a matrix). Both methods below make a quantum state shaped like `x`.
On hardware you could only measure averages of it; the simulator lets qcml
return all of `x`.

**HHL** (Harrow, Hassidim and Lloyd,
[arXiv:0811.3171](https://arxiv.org/abs/0811.3171)) trains nothing. It reads
the *eigenvalues* of `A` (the factors by which `A` stretches its special
directions) into extra "clock" qubits and divides by them. More clock qubits
give a more exact answer and a much longer circuit.

**VQLS** (Bravo-Prieto and others,
[arXiv:1909.05820](https://arxiv.org/abs/1909.05820)) trains a short circuit
until `A x` points the same way as `b`.

```python
import numpy as np

from qcml.algorithms import hhl, vqls

A = np.array([[1.5, 0.5], [0.5, 1.5]])
b = np.array([1.0, 0.0])

print(np.linalg.solve(A, b))  # the exact answer: 0.75 and -0.25
print(hhl(A, b, n_clock=8).solution.real)  # close to it
result = vqls(A, b)
print(result.solution.real)  # close to it
print(result.error_bound)  # a promise about how far off the state can be
```

Both are only useful in theory for now: preparing `b`, running the long HHL
circuit and reading `x` back are each hard on real hardware.

## Arithmetic and Shor's algorithm

A number can be stored in a row of qubits, one per binary digit. These circuits
do sums on such numbers:

```python
from qcml.algorithms import (
    cuccaro_adder_circuit,
    draper_adder_circuit,
    factor,
    order_finding,
)

print(cuccaro_adder_circuit(3).n_qubits)  # adds two 3-bit numbers
print(draper_adder_circuit(3, value=5).n_qubits)  # adds 5 to a 3-bit number

# The order of 7 modulo 15: the smallest r with 7**r = 1 (mod 15).
print(order_finding(7, 15, shots=10).order)  # 4

# Shor's algorithm: the order gives the factors.
print(factor(15, a=7))  # (3, 5)
```

Finding the factors of a large number is very hard for ordinary computers, and
much of today's internet security relies on that.
[Shor's algorithm](https://arxiv.org/abs/quant-ph/9508027) does it quickly on a
large quantum computer without errors. On a simulator it only works for tiny
numbers (factoring 21 already takes about half a minute). The circuits follow
[Beauregard](https://arxiv.org/abs/quant-ph/0205095),
[Draper](https://arxiv.org/abs/quant-ph/0008033) and
[Cuccaro and others](https://arxiv.org/abs/quant-ph/0410184).

## Papers

- Suzuki, *General theory of fractal path integrals* (1991): higher-order Trotter.
- Campbell, *Random compiler for fast Hamiltonian simulation* (2019): qDRIFT.
- Cleve, Ekert, Macchiavello and Mosca, *Quantum algorithms revisited* (1998):
  phase estimation.
- Griffiths and Niu (1996); Dobsicek et al. (2007): iterative phase estimation.
- Grover (1996): search.
- Brassard, Hoyer, Mosca and Tapp (2000): amplitude amplification and estimation.
- Baertschi and Eidenbenz, [Deterministic preparation of Dicke
  states](https://arxiv.org/abs/1904.07358).
- Shukla and Vedula, [An efficient quantum algorithm for preparation of uniform
  superposition states](https://arxiv.org/abs/2306.11747).
- Moettoenen and others, [Transformation of quantum states using uniformly
  controlled rotations](https://arxiv.org/abs/quant-ph/0407010).
