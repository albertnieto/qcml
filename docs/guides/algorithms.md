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

## Molecules: the energy of a chemical bond

VQE can find the lowest energy of a molecule. The electrons sit in *orbitals*
(places an electron can be). A *mapping* says how the qubits record which places
are filled. `hydrogen_integrals` computes the numbers that describe molecules
made of hydrogen atoms, and `molecule_integrals` (below) those of other
molecules.

```python
import numpy as np

from qcml.algorithms import (
    hydrogen_integrals,
    molecular_hamiltonian,
    uccsd_circuit,
    vqe,
)

# Two hydrogen atoms, 1.4 bohr apart (a bohr is 0.529 angstrom).
h2 = hydrogen_integrals([(0, 0, 0), (0, 0, 1.4)])
energy = molecular_hamiltonian(h2.one_body, h2.two_body, h2.nuclear_repulsion)
ansatz = uccsd_circuit(h2.n_electrons, energy.n_qubits)
result = vqe(energy, ansatz, initial_params=np.zeros(ansatz.n_params))
print(h2.hartree_fock_energy)  # about -1.1167: each electron on its own
print(result.energy)  # about -1.1373: the exact answer here
```

`uccsd_circuit` starts from the simple answer (*Hartree-Fock*) and adjusts how
one or two electrons jump to empty places (Romero and others,
[arXiv:1701.02691](https://arxiv.org/abs/1701.02691)). The mappings
`"jordan_wigner"`, `"parity"` and `"bravyi_kitaev"` give the same energies
(Seeley, Richard and Love, [arXiv:1208.5986](https://arxiv.org/abs/1208.5986)).

### Any small molecule

`molecule_integrals` takes the atoms and their places. Bigger atoms have many
electrons, which would need many qubits. An **active space** keeps only the
electrons and orbitals that matter for chemistry (the outer ones) and treats the
rest as fixed:

```python
from qcml.algorithms import molecular_hamiltonian
from qcml.algorithms.integrals import molecule_integrals
from qcml.algorithms.tapering import taper

lih = molecule_integrals(
    [("Li", (0, 0, 0)), ("H", (0, 0, 3.015))],  # positions in bohr
    active_electrons=2,
    active_orbitals=3,
)
full = molecular_hamiltonian(lih.one_body, lih.two_body, lih.nuclear_repulsion)
print(full.n_qubits)  # 6
```

**Tapering** removes qubits whose value is already fixed by a symmetry of the
molecule. The energies stay exactly the same
([Bravyi and others](https://arxiv.org/abs/1701.08213)):

```python
small = taper(full, occupied=[0, 1])  # the qubits filled in Hartree-Fock
print(small.hamiltonian.n_qubits)  # fewer than 6
print(small.hamiltonian.ground_energy(), full.ground_energy())
print(small.bits("110000"))  # the Hartree-Fock state on the small qubits
```

`taper` returns the levels of one *sector* (one set of values of the
symmetries), here that of the Hartree-Fock state. Without `occupied=` it tries
all sectors and takes the lowest.

The `"sto-3g"` basis (the simplest description of each atom's orbitals) is built
in for hydrogen to neon. For others install `pip install "qcml[chemistry]"` and
pass, for example, `basis="6-31g"`. This code is meant for small molecules; for
serious chemistry use a chemistry program such as PySCF and give its integrals
to `molecular_hamiltonian`.

## Energy levels without (much) training

Another way to find energies: let the quantum computer prepare a few useful
states, then solve the problem exactly among those states on an ordinary
computer. Three ways to choose the states:

- **Quantum Krylov**: let a simple state evolve in time, and keep it at several
  moments ([Stair and others](https://arxiv.org/abs/1911.05163)).
- **Subspace expansion**: move one or two electrons of a prepared state. This
  also gives higher energy levels
  ([McClean and others](https://arxiv.org/abs/1603.05681)).
- **QSCI**: measure a rough state many times and keep the bit strings that show
  up most ([Kanno and others](https://arxiv.org/abs/2302.11320)).

```python
from qcml.algorithms import (
    excitation_operators,
    hartree_fock_circuit,
    hydrogen_integrals,
    molecular_hamiltonian,
    qsci,
    quantum_krylov,
    subspace_expansion,
)

# Four hydrogen atoms in a row: 8 qubits.
atoms = [(0, 0, 1.4 * k) for k in range(4)]
h4 = hydrogen_integrals(atoms)
energy = molecular_hamiltonian(h4.one_body, h4.two_body, h4.nuclear_repulsion)
start = hartree_fock_circuit(4, 8)

print(energy.ground_energy())  # the exact answer
print(quantum_krylov(energy, start, n_steps=5, time_step=0.5).energies[0])

# The same ideas on two atoms (4 qubits).
h2 = hydrogen_integrals(atoms[:2])
small = molecular_hamiltonian(h2.one_body, h2.two_body, h2.nuclear_repulsion)
half = hartree_fock_circuit(2, 4)
print(subspace_expansion(small, half, excitation_operators(4, level=2)).energies)

from qcml.algorithms import uccsd_circuit

trial = uccsd_circuit(2, 4).bind([0.0, 0.0, 0.1])  # a rough guess
print(qsci(small, trial, n_configurations=2, shots=1000).energy)
```

The answers are never below the true lowest energy when the numbers are exact.
With measurement noise (`shots`), Krylov and subspace expansion can dip below
it; raising `threshold` makes them steadier
([Epperly and others](https://arxiv.org/abs/2110.07492)).

### Energies from noisy measurements (SQD)

On a real quantum computer, errors flip bits. A result can then show too many or
too few electrons, which is impossible for the molecule. QSCI throws such results
away. **SQD** (*sample-based quantum diagonalization*,
[Robledo-Moreno and others](https://arxiv.org/abs/2405.05068)) repairs them:

1. Solve the problem with the good results only. This tells how full each
   *orbital* (a place for electrons) is on average.
2. In each bad result, change just enough bits to get the right number of
   electrons. Bits that disagree with the averages are changed most often.
3. Solve again with all the results, and repeat.

```python
import numpy as np

from qcml.algorithms import hydrogen_integrals, sqd, state_preparation_circuit
from qcml.algorithms import molecular_hamiltonian
from qcml.backends import get_backend

h4 = hydrogen_integrals([(0, 0, 1.8 * k) for k in range(4)])
operator = molecular_hamiltonian(h4.one_body, h4.two_body, h4.nuclear_repulsion)
exact = np.linalg.eigh(operator.matrix())
circuit = state_preparation_circuit(exact[1][:, 0])  # stands in for a good guess

# Measure, then replace four results in five with random bits: heavy noise.
rng = np.random.default_rng(1)
samples = get_backend().sample(circuit, shots=40, seed=0)
noise = rng.integers(0, 2, size=samples.shape)
samples = np.where(rng.random((40, 1)) < 0.8, noise, samples)

inputs = (h4.one_body, h4.two_body, samples, 2, 2, h4.nuclear_repulsion)
batches = {"samples_per_batch": 3, "n_batches": 5}
print(exact[0][0])  # the exact answer
print(sqd(*inputs, iterations=1, **batches).energy)  # good results only
print(sqd(*inputs, iterations=5, **batches).energy)  # with repairs
```

`sqd` takes the numbers that describe the molecule (its *integrals*), the
measured bits, and how many electrons spin up and down. The bits can come from
any backend's `sample` or from a real machine: qubits 0, 2, 4, ... are the
orbitals with spin up, qubits 1, 3, 5, ... with spin down.

Repairs help on average, not every time: with other random numbers the two last
lines can be equal. The energy is never below the true one, however bad the measurements are. To see
how far it may be, pass `variance=True`: a variance of 0 means an exact answer.

Note that SQD does its hard work on the ordinary computer. If the quantum
computer returned only random bits, SQD would still give an energy, so compare
with random `samples` before you give credit to the quantum part.

## Optimizers

`method=` picks the optimizer:

| Method | Notes |
| --- | --- |
| `"L-BFGS-B"` (default), `"BFGS"`, `"SLSQP"` | use the gradient |
| `"gradient_descent"` | simple steps against the gradient; set `learning_rate` |
| `"COBYLA"`, `"Nelder-Mead"`, `"Powell"` | no gradient |
| `"rotosolve"` | no gradient; only if each value is used once, in a gate without controls |

The **gradient** says how the cost changes when each value changes. qcml's
own simulator, the default, goes backwards through the circuit once. On PennyLane, JAX
computes it. On other backends qcml uses the *parameter shift rule*: it runs the
circuit again with one value moved. All three give the exact gradient.

You can also use the optimizers and gradients directly:

```python
from qcml.backends import get_backend
from qcml.optim import minimize

backend = get_backend()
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

### Natural gradient and SPSA

The **gradient** says how the energy changes when each parameter changes a
little. Two other ways to train:

- `"natural_gradient"` also looks at how much the *state* changes, which is not
  the same as how much the numbers change
  ([Stokes and others](https://arxiv.org/abs/1909.02108)).
- `"spsa"` moves all parameters at once in a random direction, and needs only
  two energy measurements per step, however many parameters there are
  ([Spall](https://www.jhuapl.edu/SPSA/PDF-SPSA/Spall_Implementation_of_the_Simultaneous.PDF)).

```python
from qcml.algorithms import vqe
from qcml.problems import transverse_field_ising

energy = transverse_field_ising(2)
print(energy.ground_energy())  # the exact answer
print(vqe(energy, method="natural_gradient", max_iterations=1000).energy)
print(vqe(energy, method="spsa", max_iterations=400).energy)
```

`learning_rate` is the step size. The natural gradient keeps it fixed; SPSA
starts with it and takes smaller and smaller steps. If it is too large for the
number of parameters, SPSA does not settle: try a smaller one.

### Saving shots on real hardware

On a [real computer](real-hardware.md) every measurement costs *shots* (runs of
the circuit). Two methods are made for this.

**QNSPSA** is `"spsa"` that also learns how the state reacts to each parameter,
from four extra measurements per step
([Gacon and others](https://doi.org/10.22331/q-2021-10-20-567)):

```python
from qcml.backends import get_backend
from qcml.circuits import Circuit, Parameter
from qcml.optim import circuit_fidelity, icans, minimize

circuit = Circuit(
    2,
    [
        ("ry", (0,), Parameter(0)),
        ("ry", (1,), Parameter(1)),
        ("cx", (0, 1)),
    ],
)
observable = [("ZZ", -1.0), ("XI", -0.5)]
backend = get_backend()

found = minimize(
    lambda x: float(backend.expectation(circuit, observable, x)),
    [0.4, 1.1],
    method="qnspsa",
    fidelity=circuit_fidelity(circuit),
    learning_rate=0.05,
)
print(found.value)
```

**iCANS** chooses the number of shots itself: few at the start, when the
direction is clear, and more near the end
([Kübler and others](https://doi.org/10.22331/q-2020-05-11-263)). You give the
total you are willing to spend:

```python
result = icans(circuit, observable, [0.4, 1.1], total_shots=20_000)
print(result.shots_used, result.x)
print(result.shots_per_parameter)  # chosen for the last step
```

`backend=` takes a hardware backend. Each parameter must be used only once. On
hardware every word and parameter is its own job, so queues make this slow on
machines that you wait in line for.

## Growing the circuit: ADAPT-VQE

VQE uses a circuit you choose. ADAPT-VQE builds one instead: it adds, one at a
time, the operation that would lower the energy fastest.

```python
from qcml.algorithms import adapt_vqe
from qcml.problems import transverse_field_ising

chain = transverse_field_ising(3)
grown = adapt_vqe(chain)
print(grown.operators)  # the Pauli words it chose
print(grown.energy, chain.ground_energy())
```

A *Pauli word* such as `"XY"` names a rotation on those qubits. The default list
to choose from depends on whether the Hamiltonian has complex numbers; give
`pool=` for your own.

The method stops when no operation in the list lowers the energy further. That
does not guarantee the lowest energy: it can stop at a higher level. To check,
run it again from another start circuit (`initial=`) and keep the lower result.

## Several levels at once: SSVQE

VQD finds levels one after the other. SSVQE finds them together: one circuit acts
on several different start states.

```python
from qcml.algorithms import ssvqe

levels = ssvqe([("ZI", 1.0), ("IZ", 0.4), ("XX", 0.5)], k=3)
print(levels.energies)
```

## Following time with a circuit

The *Schroedinger equation* says how a quantum state changes in time. These two
functions change the values of a circuit so that its state follows it.

- `variational_real_time` follows the real change in time.
- `variational_imaginary_time` uses time multiplied by `i`. This is not
  something nature does, but the state moves towards the lowest energy.

```python
from qcml.algorithms import variational_imaginary_time
from qcml.circuits import Circuit, Parameter

one = Circuit(1, [("ry", (0,), Parameter(0))])
path = variational_imaginary_time([("Z", 1.0)], one, [1.5], time=3.0, steps=60)
print(path.energies[0], path.energies[-1])  # goes down towards -1
```

Both need the full state, so they work only in simulation. The result is only as
good as what the circuit can express.
