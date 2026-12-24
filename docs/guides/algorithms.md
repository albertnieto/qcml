# Variational algorithms

A **variational algorithm** runs a circuit that has adjustable values. A normal
computer (the *optimizer*) changes those values until a **cost** is as low as
possible. qcml has three of them:

| Algorithm | What it finds |
| --- | --- |
| VQE (variational quantum eigensolver) | the lowest energy of a system |
| QAOA (quantum approximate optimization algorithm) | a good answer to a "choose the best" problem |
| VQD (variational quantum deflation) | the lowest energy and the ones just above it |

They run on every [backend](circuits.md). qcml simulates the circuits, so keep
problems small (about 12 qubits or fewer).

## The cost: a sum of Pauli words

A *Pauli word* has one letter (`I`, `X`, `Y` or `Z`) per qubit; the leftmost
letter belongs to qubit 0. A `PauliSum` is a list of words with weights. In
physics it is called a *Hamiltonian*, and its values are **energies**.

```python
from qcml.operators import PauliSum

hamiltonian = PauliSum([("ZI", 1.0), ("IZ", 0.4), ("XX", 0.5)])
exact = hamiltonian.ground_energy()  # from the full matrix, small systems only
```

`qcml.problems` builds common ones:

```python
from qcml.problems import heisenberg, maxcut, qubo, transverse_field_ising

chain = transverse_field_ising(3, coupling=1.0, field=0.7)  # a spin model
other = heisenberg(3, field=0.3)  # another spin model
split = maxcut([(0, 1), (1, 2), (2, 3), (3, 0)])  # split a graph in two
bits = qubo([[-1.0, 2.0], [0.0, -1.0]])  # minimize x^T Q x over bits
```

There are also `ising` (your own fields and couplings) and `independent_set`
(the most graph nodes with no edge between them).

## VQE: the lowest energy

The **ansatz** is the circuit whose values get adjusted.
`hardware_efficient` is a general one.

```python
from qcml.algorithms import hardware_efficient, vqe

result = vqe(chain, hardware_efficient(3, layers=3), n_starts=4)
print(result.energy, chain.ground_energy())  # the two agree
print(result.params)
```

`result.energy` can never be lower than the true lowest energy. It is higher if
the ansatz cannot make the best state or the optimizer stops too early. An
optimizer can stop in a place that is low only compared with its surroundings, so
`vqe` starts several times (`n_starts`) and keeps the best. `seed` makes the
start points repeatable.

If the optimizer does not finish, you get a `ConvergenceWarning`.

## QAOA: choose the best answer

The cost must use only `I` and `Z`: each answer (a row of bits) then has one
cost. Bit 0 means `Z = +1`, bit 1 means `Z = -1`.

```python
from qcml.algorithms import qaoa

result = qaoa(split, layers=2, n_starts=4)
print(result.best_bits, result.best_cost)  # the best of 1000 sampled answers
print(result.energy)  # the average cost of the final state
```

More `layers` can give better answers and take longer. `result.probabilities`
holds the chance of every answer.

## VQD: energies above the lowest

VQD finds one level at a time and pushes the next one away from those already
found.

```python
from qcml.algorithms import vqd

small = transverse_field_ising(2, field=0.7)
result = vqd(small, hardware_efficient(2), k=3)
print(result.energies, small.eigenvalues()[:3])
```

## Optimizers

`method=` picks the optimizer:

| Method | Notes |
| --- | --- |
| `"L-BFGS-B"` (default), `"BFGS"`, `"SLSQP"` | use the gradient |
| `"gradient_descent"` | simple steps against the gradient; set `learning_rate` |
| `"COBYLA"`, `"Nelder-Mead"`, `"Powell"` | no gradient |
| `"rotosolve"` | no gradient; only if each value is used once, in a gate without controls |

The **gradient** says how the cost changes when each value changes. On PennyLane,
JAX computes it. On other backends qcml uses the *parameter shift rule*: it runs
the circuit again with one value moved, which gives the exact gradient.

You can also use the optimizers and gradients directly:

```python
from qcml.backends import get_backend
from qcml.optim import minimize

backend = get_backend("pennylane")
ansatz = hardware_efficient(2, layers=1)
cost = backend.objective(
    ansatz, lambda state: abs(state[0]) ** 2
)  # chance of measuring 00
found = minimize(
    cost.value,
    [0.5] * ansatz.n_params,
    jac=lambda x: cost.value_and_grad(x)[1],
)
gradient = backend.gradient(ansatz, [("ZZ", 1.0)], found.x)
```
