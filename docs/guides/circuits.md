# Circuits and backends

A **circuit** is a list of operations, called **gates**, on **qubits** (the
quantum version of bits). In qcml you can describe a circuit without saying which
library runs it. The library that runs it is the **backend**.

The quantum kernels and models of qcml can run on any backend too: give them
`backend=`. Without it they use their own fast PennyLane simulation.

## Describe a circuit

A gate is written as `(name, qubits, values...)`. `Parameter(0)` means "the first
number I will give when the circuit runs".

```python
from qcml.circuits import Circuit, Parameter

circuit = Circuit(2, [("h", (0,)), ("ry", (1,), Parameter(0)), ("cx", (0, 1))])
```

You can also call gates one by one. Values come first, qubits last:

```python
from qcml.circuits import Parameter, record


def build(ops, angle):
    ops.h(0)
    ops.ry(angle, 1)
    ops.cx(0, 1)


same = record(build, n_qubits=2)(Parameter(0))
assert same == circuit
```

## Run it

```python
from qcml.backends import get_backend

backend = get_backend()  # qcml's own; or "pennylane", "qiskit", "cirq", ...

state = backend.state(circuit, [0.3])
probabilities = backend.probabilities(circuit, [0.3], qubits=[0])
energy = backend.expectation(circuit, [("ZZ", 1.0), ("XI", 0.5)], [0.3])
bits = backend.sample(circuit, [0.3], shots=10, seed=0)
```

- `state` is the full list of complex numbers that describes the qubits.
- `probabilities` is the chance of each result when the chosen qubits are
  measured.
- `expectation` is the average value of a measurement, here described by *Pauli
  words*: one letter (`I`, `X`, `Y` or `Z`) per qubit, with a weight.
- `sample` simulates single measurements. Each row is one result.

**Order:** qubit 0 is the most significant bit and the leftmost letter of a Pauli
word. Every backend gives the same order.

To run the circuit for many values at once, give one row per run:

```python
import numpy as np

many = backend.state(circuit, np.array([[0.1], [0.2], [0.3]]))
assert many.shape == (3, 4)
```

`"qcml"`, the default, is the simulator inside qcml. It is written in Rust and needs
no other library. The others are extra installs:

| Name | Library | Install |
| --- | --- | --- |
| `"pennylane"` | PennyLane (also inside `jax.jit` and `jax.grad`) | `pip install "qcml[pennylane]"` |
| `"qiskit"` | Qiskit (IBM) | `pip install "qcml[qiskit]"` |
| `"cirq"` | Cirq (Google) | `pip install "qcml[cirq]"` |
| `"qutip"` | QuTiP, a physics library | `pip install "qcml[qutip]"` |
| `"qulacs"` | Qulacs, a fast simulator | `pip install "qcml[qulacs]"` |

All give the same numbers. qcml's own simulator finds all gradients by going
backwards through the circuit once (the *adjoint method*), and PennyLane gets them
from JAX. With the others, qcml uses the parameter-shift rule (two extra runs per
angle).

## Your own backend

A backend is what runs a circuit. You can add your own, for example a faster
simulator: subclass `Backend` and write one method, `state`, which returns the
amplitudes at the end of the circuit. Everything else (probabilities,
measurements, noise, gradients) is then available, and you can replace any of it
with something faster.

`state` must return `2**n` amplitudes (one row per set of parameters in a batch)
of length 1; anything else is an error. Test a new backend with `check_backend`.

```python
from qcml.backends import Backend, check_backend, get_backend, register_backend


class MyBackend(Backend):
    name = "mine"

    def state(self, circuit, params=None):
        # Your simulator goes here; this example just asks qcml's.
        return get_backend().state(circuit, params)


register_backend("mine", MyBackend)
check_backend("mine")  # raises an error if the numbers differ from PennyLane's
print(get_backend("mine").name)
```

A separate Python package can announce its backend when it is installed, so that
`get_backend("mine")` works without importing the package first. In its
`pyproject.toml`:

```toml
[project.entry-points."qcml.backends"]
mine = "mypackage.backend:MyBackend"
```

Your backend then works everywhere a built-in one does:

```python
import numpy as np

from qcml.bench import run_benchmark
from qcml.kernels import iqp_embedding_kernel
from qcml.models import VanillaQNN

X = np.random.default_rng(0).uniform(-1, 1, (12, 3))
y = np.array([-1, 1] * 6)

K = iqp_embedding_kernel(X, X, backend="mine")  # a kernel
VanillaQNN(max_steps=1, batch_size=4, backend="mine").fit(X, y)  # training
run_benchmark(
    ["IQPKernelClassifier"], ["moons"], seeds=[0], n_samples=20, backend="mine"
)  # a benchmark
```

Training needs the gradient of many circuits at once. qcml gets it from extra runs
of your backend, which is much slower than the built-in PennyLane way: see
[Models](models.md). If your simulator can compute gradients itself, for example by
going backwards through the circuit once (the *adjoint method*), replace the method
`weighted_gradient`; `check_backend` compares it with PennyLane too:

```python
class FastGradients(MyBackend):
    def weighted_gradient(self, circuit, params, measured, weights, wanted=None):
        # Your fast code goes here; this example calls qcml's version.
        return super().weighted_gradient(circuit, params, measured, weights, wanted)


check_backend(FastGradients())
```

A model of your own that only tells two classes apart
says so with scikit-learn's tag `classifier_tags.multi_class = False`; the
benchmark then trains one copy of it per class.

`available_backends()` lists the names. A backend is loaded only when you ask for
it, so a broken one does not affect the others, and none can take the name of a
built-in one.

Runs with noise or measurement use a *density matrix* (a table that also holds
uncertainty about the state). qcml decides which errors happen and when; the
heavy step, applying the matrices, is the method `apply_kraus`. By default
qcml's own compiled code does it, on every backend. A backend with another way,
for example on a GPU, replaces that one method, and `check_backend` compares the
results with PennyLane's.

```python
class FastNoise(MyBackend):
    def apply_kraus(self, rho, kraus, qubits):
        # Your fast code goes here; this example calls qcml's own.
        return super().apply_kraus(rho, kraus, qubits)


check_backend(FastNoise())
```

qcml collects the gates and errors between two measurements. To get them all in
one call, replace `apply_channels(rho, channels)` instead; `channels` is a list of
pairs `(kraus, qubits)`.

## Training with gradients

A gradient says how the result changes when a value changes:

```python
objective = get_backend().expectation_objective(circuit, [("ZZ", 1.0)])
value, slopes = objective.value_and_grad([0.3])
```

The PennyLane backend also works inside JAX. Use it when the circuit is one part of a
larger JAX calculation:

```python
import jax
import jax.numpy as jnp

in_jax = get_backend("pennylane")


def loss(params):
    return in_jax.expectation(circuit, [("ZZ", 1.0)], params)


value, gradient = jax.jit(jax.value_and_grad(loss))(jnp.array([0.3]))
```

The Qiskit backend returns numbers only, without gradients.

## Gates

| Gates | Values |
| --- | --- |
| `h x y z s t` | none |
| `rx ry rz p` | one angle |
| `u` | three angles |
| `cx cz swap ccx` | none |
| `crz cp` | one angle |
| `cu` | three angles |
| `rxx ryy rzz` | one angle |
| `gphase` (no qubits) | one angle |
| `pauli_rot` | an angle and a word such as `"XYZ"` |
| `unitary` | a matrix |
| `amplitudes` (first gate only) | the start state |
| `controlled` | number of control qubits, gate name, its values |
| `delay` (any number of qubits) | a time in seconds |
| `barrier` (any number of qubits) | none |

A rotation by angle `t` about `P` is `exp(-i t P / 2)`.

## Large Clifford circuits

The gates `h`, `s` and `cx`, and everything built from them (`x`, `y`, `z`, `cz`,
`swap`, rotations by multiples of a quarter turn), are called *Clifford* gates.
A circuit with only these gates can be simulated for thousands of qubits, with
`qcml.stabilizer`. It stores the state as a short list of rules (the
*stabilizers*) instead of all its numbers.

```python
from qcml.circuits import Circuit
from qcml.stabilizer import expectation, sample, simulate

gates = [("h", (0,))] + [("cx", (q, q + 1)) for q in range(299)]
large = Circuit(300, gates)

bits = sample(large, shots=1000, seed=0)  # one row per run, one column per qubit
print(bits[:, :3].mean(axis=0))  # about one half
print(expectation(large, [("Z" * 300, 1.0)]))  # 1.0

small = Circuit(2, [("h", (0,)), ("cx", (0, 1))])
print(simulate(small).stabilizers())  # ['+XX', '+ZZ']
```

Measurements and `if` work too; `bit_counts` counts the values of the classical
bits. Other gates, such as `t`, are refused, and there is no noise here.

## Matrix product states

`qcml.mps` stores a state as a chain of small arrays, one per qubit. The arrays
stay small while neighbouring parts of the state are only weakly *entangled*
(linked), so circuits on many qubits fit. Any gate is allowed.

```python
from qcml.circuits import Circuit
from qcml.mps import simulate

gates = [("ry", (q,), 0.3) for q in range(60)]
gates += [("rzz", (q, q + 1), 0.5) for q in range(59)]
state = simulate(Circuit(60, gates))

print(max(state.bond_dimensions))  # the size of the largest array
print(state.expectation("Z" + "I" * 59))
print(state.sample(shots=5, seed=0).shape)  # (5, 60)

rough = simulate(Circuit(60, gates), max_bond=1)
print(rough.truncation_error)  # how much was thrown away
```

`max_bond` limits the size of the arrays. Then the result is approximate, and
`truncation_error` tells how much: the squared distance to the exact state is at
most twice this number. There is no noise here.

## OpenQASM 3

[OpenQASM](https://openqasm.com) is a text format for circuits that many tools
read.

```python
from qcml.circuits import from_openqasm3, to_openqasm3

text = to_openqasm3(circuit.bind([0.3]))  # fill in the values first
print(text)

program = """
OPENQASM 3.0;
include "stdgates.inc";
input float theta;
qubit[3] q;
h q[0];
for int i in [0:1] { cx q[i], q[i + 1]; }
ry(2 * theta) q[2];
"""
loaded = from_openqasm3(program)
assert loaded.n_params == 1
```

What can be read:

- gates and gate definitions, `ctrl`, `negctrl`, `inv`, `pow`;
- constants, arithmetic, bit operations (`&`, `|`, `^`, `~`, `<<`, `>>`), bit
  strings, casts and arrays with one index;
- `for` loops, `def` subroutines (also ones that measure or return a value);
- parts of registers (`q[0:2]`, `q[{0, 2}]`), `let` names and `$0` qubits;
- `input` values, which become parameters (they can only be scaled and shifted);
- `measure` and `reset`, and `if`, `else`, `while` and `switch` that depend on a
  result (see [Measurement](measurement.md)).

Measurements at the very end are dropped when nothing before them depends on a
measurement, so such a program is an ordinary circuit.

As the OpenQASM rules say, dividing two whole numbers gives a whole number: `1 / 2`
is `0`, so write `1.0 / 2`.

Not read, with a `ValueError` that names the line:

- a measured value used as an angle, an index or a variable that is not a bit;
- `break`, `continue`, `end`, `extern`, `complex` and arrays with several
  indices;
- programs with more than 100,000 qubits or bits, or numbers too large to be
  meant, so that a text file cannot fill the memory.
- `stretch` and boxes with a set duration. `delay`, `barrier` and `box` are
  read; pulse calibrations are read by `qcml.pulse.read_openpulse` (see
  [Preparing for hardware](hardware.md)).

OpenQASM has no matrices, so `unitary` and `amplitudes` are written as the gates
that make them.

Files written by Qiskit may describe a state that differs from Qiskit's own by a
single overall factor of size 1 (the *global phase*). Measurement results are the
same.

## Drawing a circuit

To see what is in a circuit, draw it as text. Each horizontal line is a qubit,
time runs from left to right, and `●` marks a control: the gate joined to it
acts only when that qubit is 1.

```python
from qcml.circuits import Circuit, Parameter
from qcml.visualization import draw_circuit

circuit = Circuit(
    3,
    [
        ("h", (0,)),
        ("cx", (0, 1)),
        ("ry", (2,), Parameter(0)),
        ("cz", (0, 2)),
        ("measure", (0,), 0),
    ],
)
print(draw_circuit(circuit))
```

A long circuit continues below; `width` sets the longest line.
