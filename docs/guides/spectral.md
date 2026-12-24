# Block encoding, QSVT and quantum walks

These methods act on a matrix through its **eigenvalues**: the numbers by which
it stretches its special directions. For a matrix that is not symmetric, the
matching numbers are called *singular values*.

## Block encoding: a matrix inside a circuit

A circuit can only do *unitary* things (it never changes the length of the state
vector). Most matrices are not unitary. A **block encoding** adds extra qubits so
that one corner of the circuit's matrix is `A / alpha`, where `alpha` is a number
that makes `A` small enough. If the extra qubits start as 0 and are measured as
0, the system has been multiplied by `A / alpha`.

```python
import numpy as np

from qcml.algorithms import block_encode
from qcml.operators import PauliSum

hamiltonian = PauliSum([("ZZ", 0.5), ("XI", 0.3), ("IX", 0.2)])
encoding = block_encode(hamiltonian)
print(encoding.alpha, encoding.n_ancillas, encoding.circuit.n_qubits)  # 1.0 2 4

matrix = np.array([[1.0, 2.0], [0.0, 1.0]])
print(block_encode(matrix).alpha)  # the largest singular value
```

A `PauliSum` is encoded as a weighted mix of its words. A matrix needs only one
extra qubit, but uses one large `unitary` gate. Real computers only have small
gates; `decompose` rewrites the circuit in them (see
[Preparing for hardware](hardware.md)):

```python
from qcml.circuits.decompose import decompose

small_gates = decompose(block_encode(matrix).circuit)
print(sorted({gate[0] for gate in small_gates.gates}))  # only small gates
```

## Qubitization

For a `PauliSum` or a symmetric matrix, `qubitization_walk` builds a circuit `W`
whose phases hold the eigenvalues: for each eigenvalue `E` it has the phases
`+-arccos(E / alpha)`. [Phase estimation](quantum-algorithms.md) can read them.

```python
from qcml.algorithms import phase_estimation, qubitization_walk

small = PauliSum([("Z", 0.6), ("X", 0.8)])  # its energies are -1 and 1
encoding_small = block_encode(small)
found = phase_estimation(qubitization_walk(encoding_small), 7)
print(encoding_small.alpha * np.cos(2 * np.pi * found.phase))  # close to 1 or -1
```

## QSVT: a polynomial of a matrix

**Quantum singular value transformation** applies a polynomial `P` to the
singular values of an encoded matrix. You give the polynomial in two steps:

1. `qsp_phases` turns the polynomial into a list of angles (*phases*).
2. `qsvt_circuit` builds the circuit from the encoding and the angles.

The polynomial is written with *Chebyshev polynomials* `T_k`: the list
`[0, 0.5, 0, 0.3]` means `0.5 T_1(x) + 0.3 T_3(x)`. It must use only even or only
odd `k`, and stay between -1 and 1 for `x` between -1 and 1.

For example, time evolution is `exp(-i H t) = cos(H t) - i sin(H t)`: one even
and one odd polynomial.

```python
from numpy.polynomial import chebyshev
from scipy.linalg import expm

from qcml.algorithms import qsp_phases, qsvt_circuit
from qcml.backends import get_backend

t = 1.3


def approximate(wave, degree):
    """0.9 * wave(t H), written for x = H / alpha."""
    c = chebyshev.chebinterpolate(lambda x: 0.9 * wave(t * encoding.alpha * x), degree)
    c[1 - degree % 2 :: 2] = 0  # keep only the matching parity
    return c


cos_circuit = qsvt_circuit(encoding, qsp_phases(approximate(np.cos, 12)))
sin_circuit = qsvt_circuit(encoding, qsp_phases(approximate(np.sin, 13)))

# Start in |00>: the first four amplitudes are those with all extra qubits 0.
backend = get_backend("pennylane")
cos_part = np.asarray(backend.state(cos_circuit))[:4]
sin_part = np.asarray(backend.state(sin_circuit))[:4]
evolved = (cos_part - 1j * sin_part) / 0.9

exact = expm(-1j * t * hamiltonian.matrix())[:, 0]
print(np.abs(evolved - exact).max())  # very small
```

`qsp_phases` raises a `ConvergenceWarning` if the angles are not exact. This
happens for polynomials that reach exactly -1 or 1; multiply by 0.9 or so.

## Quantum walks

A *random walk* moves between the nodes of a graph by chance. A **quantum walk**
moves all ways at once, and the ways can cancel or add up.

**Continuous time** (`continuous_walk`): the walker spreads according to the
graph's adjacency matrix (which nodes are linked).

```python
from qcml.algorithms import continuous_walk

ring = np.roll(np.eye(5), 1, axis=0) + np.roll(np.eye(5), -1, axis=0)
print(continuous_walk(ring, time=1.0, start=0).probabilities.round(3))
```

**Coined walk** (`coined_walk`): one extra qubit, the *coin*, decides the
direction on a ring of `2**n` places. After `t` steps the walker is typically
about `t` places away, while a random walk is only about `sqrt(t)` away.

```python
from qcml.algorithms import coined_walk

both_ways = [("h", (0,)), ("s", (0,))]  # a coin start that favours no side
walk = coined_walk(6, steps=20, start=32, coin_state=both_ways)
distance = np.arange(64) - 32
print(np.sqrt(walk.probabilities @ distance**2), np.sqrt(20))
```

**Szegedy walk** (`szegedy_walk_circuit`): the quantum version of a *Markov
chain*, a table of the chances of jumping from each place to each other place.
It is the building block of quantum speed-ups for searching with such chains.

```python
from qcml.algorithms import szegedy_walk_circuit

chain = np.array([[0.2, 0.8], [0.6, 0.4]])
print(szegedy_walk_circuit(chain).n_qubits)  # two registers of one qubit
```

## Papers

- Childs and Wiebe (2012): linear combination of unitaries.
- Low and Chuang, *Hamiltonian simulation by qubitization* (2019).
- Gilyen, Su, Low and Wiebe, *Quantum singular value transformation* (2019).
- Martyn, Rossi, Tan and Chuang, *Grand unification of quantum algorithms* (2021).
- Dong, Meng, Whaley and Lin, *Efficient phase-factor evaluation* (2021).
- Farhi and Gutmann (1998); Aharonov, Ambainis, Kempe and Vazirani (2001);
  Szegedy (2004): quantum walks.
