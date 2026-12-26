# Measurement, noise and errors

To *measure* a qubit is to read it. The result is `0` or `1`, by chance, and the
qubit is left in the state that matches the result. This guide is about
everything that depends on that.

## Measure in the middle of a circuit

A circuit can store a result in a *classical bit* (an ordinary bit) and use it
later.

```python
from qcml.backends import get_backend
from qcml.circuits import Circuit

circuit = Circuit(
    2,
    [
        ("h", (0,)),
        ("measure", (0,), 0),  # read qubit 0 into classical bit 0
        ("if", (), ("bit", 0), [("x", (1,))], []),  # if it was 1, flip qubit 1
    ],
)
backend = get_backend("pennylane")
print(backend.probabilities(circuit))  # 0.5 for 00 and 0.5 for 11
print(backend.bit_probabilities(circuit))  # {'0': 0.5, '1': 0.5}
```

| Entry | Meaning |
| --- | --- |
| `("measure", (q,), bit)` | read qubit `q` into classical bit `bit` |
| `("reset", (q,))` | put qubit `q` back to `0` |
| `("set", (), bit, expression)` | compute a classical bit |
| `("if", (), expression, then, else)` | run one of two lists of gates |
| `("while", (), expression, gates)` | repeat while the expression is not 0 |

An expression is written as nested tuples: `("bit", 0)` is bit 0, `("bits", (0,
1))` is the whole number made of bits 0 and 1 (bit 0 is the lowest),
`("const", 3)` is a number, and `("==", a, b)`, `("!", a)` and so on combine
them.

Such a circuit has no *state vector* (one list of numbers that describes all
qubits), because the results are random. `probabilities`, `expectation` and
`sample` give the average over all results, and `density_matrix` gives the full
description of that average.

The same circuits can be written in OpenQASM 3 with `if`, `else`, `while`,
`switch` and `reset`, see [Circuits and backends](circuits.md#openqasm-3).

## Noise

Real quantum computers make errors. A `NoiseModel` adds them to the simulation.

```python
from qcml.noise import NoiseModel

noise = NoiseModel(
    depolarizing=0.01,  # after each gate, a random error with this chance
    amplitude_damping=0.02,  # a 1 falls to 0 with this chance
    readout=0.03,  # a measurement reports the wrong bit with this chance
)
bell = Circuit(2, [("h", (0,)), ("cx", (0, 1))])
print(backend.expectation(bell, [("ZZ", 1.0)], noise=noise))  # less than 1
```

Readout errors change what is measured (`probabilities`, `sample`, and
`expectation` with `shots`). They do not change an exact `expectation`.

Those errors are random. Two errors that are the same every time can be added
too: `two_qubit_zz` turns the two qubits a little too far after every two-qubit
gate, and `detuning` makes waiting qubits (`delay`) slowly turn.

### Your own errors, on chosen gates and qubits

An error is a *channel*: a list of matrices, called *Kraus operators*, that say
what can happen to a qubit. `Channel` takes any such list and refuses one that
is not physically possible. There are ready-made ones too: `pauli_channel`,
`depolarizing_channel`, `amplitude_damping_channel` and
`thermal_relaxation_channel`.

A `GateError` says where a channel happens. A channel on one qubit follows each
qubit of the gate; a channel on two qubits follows two-qubit gates.

```python
from qcml.noise import GateError, depolarizing_channel, pauli_channel

noise = NoiseModel(
    errors=[
        # a strong error on one pair only
        GateError(depolarizing_channel(0.05, n_qubits=2), gates=["cx"], qubits=[0, 1]),
        # a small flip after every h on qubit 0
        GateError(pauli_channel({"X": 0.01}), gates=["h"], qubits=[0]),
    ],
    readout=[0.02, (0.01, 0.06)],  # per qubit; a pair: read 1 for a 0, 0 for a 1
)
print(backend.probabilities(bell, noise=noise).round(3))
```

### Gates take time

Give `durations` and each gate takes that long. Qubits then relax (`t1`, the
time in which a `1` decays) and lose their phase (`t2`) while they are used and
while they wait for other qubits. Times can differ per qubit.

```python
noise = NoiseModel(
    t1=[100e-6, 60e-6],  # seconds, one per qubit
    t2=[80e-6, 50e-6],
    durations={"h": 35e-9, "cx": 300e-9, ("cx", (1, 0)): 400e-9, "measure": 1e-6},
)
print(backend.expectation(bell, [("ZZ", 1.0)], noise=noise))
```

Operations that are not listed take no time, such as `rz` on many devices.
Without `durations`, `t1` and `t2` act only during `delay`.

### Crosstalk and leakage

*Crosstalk* is a gate disturbing qubits it does not act on. Give a `GateError`
the other qubits in `on`:

```python
noise = NoiseModel(
    errors=[
        # each cx on qubits 0, 1 flips the phase of qubit 2 now and then
        GateError(pauli_channel({"Z": 0.02}), ["cx"], qubits=[0, 1], on=[2]),
    ]
)
```

*Leakage* is a qubit leaving its two states 0 and 1 for a higher one.
`leakage` is the chance per gate that this happens, `seepage` the chance that it
comes back. `qcml.leakage` simulates it with three states per qubit (up to 7
qubits). A leaked qubit is read as 1, and gates do nothing to it.

```python
from qcml.leakage import simulate_leakage

result = simulate_leakage(bell, NoiseModel(leakage=0.01, seepage=0.02))
print(result.leaked.round(4))  # the chance that each qubit has leaked
print(result.probabilities.round(3))
```

### Errors from the Lindblad equation

`lindblad_channel` solves the Lindblad equation (the usual description of a
qubit that loses information continuously) for a given time, and returns a
`Channel` for a `GateError`:

```python
from qcml.lindblad import lindblad_channel, relaxation_operators

during_cx = lindblad_channel(None, relaxation_operators(t1=80e-6), 300e-9)
noise = NoiseModel(errors=[GateError(during_cx, ["cx"])])
```

To solve it while pulses play, see [the hardware guide](hardware.md#pulses).

### The noise of a real chip

IBM publishes the measured errors of its chips. `noise_model_from_properties`
turns such a file (or `backend.properties().to_dict()` from Qiskit) into a
`NoiseModel`. A chip has only a few gates of its own, so the model refuses any
other gate. This small made-up chip has two qubits:

```python
from qcml.calibration import noise_model_from_properties


def number(name, value, unit=""):
    return {"name": name, "value": value, "unit": unit}


qubit = [number("T1", 100, "us"), number("T2", 80, "us"), number("readout_error", 0.02)]
chip = {
    "qubits": [qubit, qubit],
    "gates": [
        {
            "gate": name,
            "qubits": qubits,
            "parameters": [
                number("gate_error", error),
                number("gate_length", length, "ns"),
            ],
        }
        for name, qubits, error, length in [
            ("sx", [0], 0.0002, 40),
            ("cx", [0, 1], 0.008, 300),
        ]
    ],
}
noise = noise_model_from_properties(chip)
# sx is rx(pi/2); rz is free
native = Circuit(2, [("rx", (0,), 3.14159265 / 2), ("cx", (0, 1))])
print(get_backend("pennylane").probabilities(native, noise=noise).round(3))
```

### Learn the noise from measurements

`learn_gate_noise` finds the errors of a gate by running circuits: the gate many
times in a row, with random `x`, `y`, `z` gates around it. You give it a
function that runs a circuit and returns the chance of each result, from a real
device or, as here, from a simulator with a noise we know:

```python
from qcml.backends import get_backend
from qcml.noise_learning import learn_gate_noise

hidden = NoiseModel(errors=[GateError(pauli_channel({"IX": 0.02}), ["cx"])])
backend = get_backend("pennylane")


def run(circuit):
    return backend.probabilities(circuit, noise=hidden)


learned = learn_gate_noise("cx", run)
print(round(learned.rates["IX"], 4))  # the rate of the error we hid
model = NoiseModel(errors=[learned.error()])
```

Repeating a gate can only measure some errors in pairs. By default both halves
of a pair are taken to be equal, which is not true for every error;
`pairs="single_layer"` also runs the gate once and does not assume it, but then
errors in preparing the qubits count as errors of the gate.

### Noise for more qubits

The exact simulation of noise stores a *density matrix* and stops at 12 qubits.
`simulate_trajectories` instead runs the circuit many times, and at each error
picks at random what happens, with the right chances. Each run (a *trajectory*)
needs only a state vector, up to 24 qubits, or a matrix product state
(`method="mps"`) for more qubits that are not strongly linked.

```python
from qcml.trajectories import simulate_trajectories

chain = Circuit(30, [("h", (0,))] + [("cx", (q, q + 1)) for q in range(29)])
both_ends = "Z" + "I" * 28 + "Z"
result = simulate_trajectories(
    chain,
    NoiseModel(depolarizing=0.01),
    [(both_ends, 1.0)],
    trajectories=200,
    method="mps",
)
print(result.value, "+/-", result.standard_error)
print(result.samples.shape)  # one measurement of all qubits per run
```

The result is an average, so it has a statistical error: four times as many runs
halve it. When errors are very rare, use enough runs that some of them happen.

### Errors linked in time

The errors above forget the past. Real qubits also have *slow* noise: their
frequency wanders, so they turn a little, in a way that stays similar for a
while. `SlowNoise` has a size (`sigma`, in radians per second) and the time over
which it forgets (`correlation_time`; by default it stays fixed during a run).
It needs `simulate_trajectories`.

```python
from qcml.noise import SlowNoise

wait = Circuit(1, [("h", (0,)), ("delay", (0,), 2.0)])
echo = Circuit(
    1, [("h", (0,)), ("delay", (0,), 1.0), ("x", (0,)), ("delay", (0,), 1.0)]
)
noise = NoiseModel(slow=[SlowNoise(sigma=1.0)])
for circuit in (wait, echo):
    print(simulate_trajectories(circuit, noise, [("X", 1.0)]).value)
```

The second circuit flips the qubit half way (an *echo*), which undoes noise that
stayed the same, so it gives 1. `one_over_f_noise` builds the common `1/f` noise
from several of these. With `time_between_runs`, one run also remembers the one
before (*drift*).

## A limited number of runs

A real computer gives single results, and averages come from repeating the
circuit. Each repetition is a *shot*. Pass `shots` to estimate a value that way:

```python
observable = [("ZZ", 1.0), ("XX", 0.5), ("ZI", 0.2)]
print(backend.expectation(bell, observable, shots=1000, seed=0))
```

Words that can be read in the same run are grouped, so `ZZ` and `ZI` share their
shots:

```python
from qcml.measurement import group_qubit_wise

print([basis for basis, _ in group_qubit_wise(observable)])  # ['ZZ', 'XX']
```

The algorithms accept the same settings:

```python
from qcml.algorithms import hardware_efficient, vqe

hamiltonian = [("ZI", 1.0), ("IZ", 0.4), ("XX", 0.5)]
ansatz = hardware_efficient(2, layers=1, rotations=("ry",))
noisy = vqe(hamiltonian, ansatz, noise=NoiseModel(depolarizing=0.01))
sampled = vqe(hamiltonian, ansatz, shots=2000, max_iterations=200)
```

`vqd` takes `noise` and `shots` too. `qaoa` takes `noise` and `cost_shots` (its
`shots` is the number of final samples).

## Reducing errors

*Error mitigation* corrects results afterwards. It gives a better estimate, not
an exact value.

**Zero-noise extrapolation** runs the circuit with more noise on purpose (each
gate is undone and redone), then extends the trend back to no noise:

```python
from qcml.mitigation import zero_noise_extrapolation

noise = NoiseModel(depolarizing=0.02)


def run(circuit):
    return backend.expectation(circuit, [("ZZ", 1.0)], noise=noise)


print(run(bell))  # 0.947
print(zero_noise_extrapolation(run, bell))  # closer to 1
```

**Readout correction** undoes a known readout error:

```python
from qcml.mitigation import correct_readout

measured = backend.probabilities(bell, noise=NoiseModel(readout=0.08))
print(correct_readout(measured, 0.08))  # 0.5, 0, 0, 0.5
```

If you do not know the error, measure it first. `calibrate_readout` prepares
known states and counts the wrong answers:

```python
from qcml.mitigation import calibrate_readout

noise = NoiseModel(readout=0.08)


def measure(circuit):
    return backend.probabilities(circuit, noise=noise)


matrix = calibrate_readout(measure, n_qubits=2)
print(correct_readout(measure(bell), matrix))  # 0.5, 0, 0, 0.5
```

**Pauli twirling** fights an error that is the same every time. It runs many
random versions of the circuit that do the same thing, so that the error points
in a random direction each time and partly averages out:

```python
from qcml.mitigation import twirled_average

noise = NoiseModel(two_qubit_zz=0.3)
chain = Circuit(2, [("h", (0,))] + [("cx", (0, 1))] * 5)


def run(circuit):
    return backend.expectation(circuit, [("XX", 1.0)], noise=noise)


print(run(chain), twirled_average(run, chain, copies=100, seed=0))
```

**Dynamical decoupling** flips a waiting qubit back and forth, so that a slow
drift cancels itself:

```python
from qcml.mitigation import dynamical_decoupling

waiting = Circuit(1, [("h", (0,)), ("delay", (0,), 3.0), ("h", (0,))])
noise = NoiseModel(detuning=0.7)
for circuit in (waiting, dynamical_decoupling(waiting, "xy4")):
    print(backend.expectation(circuit, [("Z", 1.0)], noise=noise))  # then 1
```

**Probabilistic error cancellation** needs to know the noise exactly. It runs
random variants of the circuit and combines them with plus and minus signs; the
average is the value without noise. The price is many runs:

```python
from qcml.mitigation import probabilistic_error_cancellation

noise = NoiseModel(depolarizing=0.02)


def run(circuit):
    return backend.expectation(circuit, [("ZZ", 1.0)], noise=noise)


result = probabilistic_error_cancellation(run, bell, noise, samples=500, seed=0)
print(result.value, result.standard_error, result.overhead)
```

**Clifford data regression** learns what the noise does from similar circuits
that are easy to simulate exactly, and corrects your circuit with that:

```python
from qcml.mitigation import clifford_data_regression

gates = [("ry", (0,), 0.7), ("ry", (1,), 1.9), ("cx", (0, 1)), ("rz", (1,), 0.4)]
circuit = Circuit(2, gates + [("ry", (0,), 1.1)])
observable = [("ZI", 1.0), ("IZ", 1.0)]
noise = NoiseModel(depolarizing=0.05)


def run(c):
    return backend.expectation(c, observable, noise=noise)


def exact(c):
    return backend.expectation(c, observable)


print(run(circuit), clifford_data_regression(run, exact, circuit), exact(circuit))
```

It usually brings the value closer to the exact one, not always.

## How good is a device?

`qcml.device_tests` has three standard tests. Each one takes your function
`run(circuit)`, which returns the chance (or how often) each result was seen.

```python
from qcml.device_tests import (
    cross_entropy_benchmarking,
    quantum_volume,
    randomized_benchmarking,
)

noise = NoiseModel(depolarizing=0.01)


def run(circuit):
    return backend.probabilities(circuit, noise=noise)


# The average error of one gate from the "Clifford" set (h, s and their mixes).
print(randomized_benchmarking(run, n_qubits=1, sequences=10).error_per_clifford)

# How close the results of random circuits are to the perfect ones (1 is best).
print(cross_entropy_benchmarking(run, n_qubits=3, depth=8, circuits=10).fidelity)

# Does the device pass quantum volume 2**3 = 8?
print(quantum_volume(run, n_qubits=3, circuits=100, shots=1000).passed)
```

* *Randomized benchmarking* runs longer and longer random sequences that should
  end where they started, and measures how fast that stops working.
* *Cross-entropy benchmarking* checks whether a random circuit gives its likely
  results more often than its unlikely ones.
* *Quantum volume* asks for circuits as deep as they are wide: the *heavy*
  results, those more likely than the middle one, must appear more than two
  thirds of the time.

## Correcting errors

*Error correction* spreads one qubit over several. Small measurements, called
*checks*, are repeated; a check that reports 1 shows that an error is nearby.
The set of check results is the *syndrome*, and a *decoder* works out from it
which qubits to flip back.

`qcml.error_correction` has the repetition code (copies of one bit) and the
surface code (qubits on a square grid), with the *union-find* decoder:

```python
from qcml.error_correction import decode, logical_error_rate, surface_code, syndrome

code = surface_code(distance=3)
error = [0] * code.n_qubits
error[4] = 1  # one qubit is flipped
found = decode(code, syndrome(code, error, errors="x"), errors="x")
print(found.nonzero()[0])  # [4]

# How often the stored qubit is lost, for a small and a larger code.
for distance in (3, 7):
    rate, _ = logical_error_rate(surface_code(distance), p=0.03, shots=2000)
    print(distance, rate)
```

The *distance* is the smallest number of errors that can fool the code. Below an
error rate called the *threshold* (about 10 % here, about 2.5 % when the checks
can also report wrongly), a larger distance loses the qubit less often.

`syndrome_circuit` gives the circuit that measures the checks. It can be run with
`qcml.stabilizer`:

```python
from qcml.error_correction import syndrome_circuit
from qcml.stabilizer import bit_counts

circuit = syndrome_circuit(code, rounds=2)
print(circuit.n_qubits, len(bit_counts(circuit, shots=10, seed=0)))
```

`logical_error_rate` draws errors on the qubits and checks directly, not on the
gates of this circuit.

## Classical shadows

Measure every qubit in a random direction, many times. The records can estimate
many quantities afterwards, without new runs.

```python
from qcml.shadows import classical_shadows, estimate_pauli, reduced_density_matrix

shadows = classical_shadows(backend.state(bell), shots=20000, seed=0)[0]
print(estimate_pauli(shadows, "ZZ"))  # close to 1
print(estimate_pauli(shadows, "YY"))  # close to -1
print(reduced_density_matrix(shadows, [0]))  # the state of qubit 0 alone
```

The error grows fast with the number of letters that are not `I`, so shadows suit
quantities on a few qubits. The shadow kernel uses the same records.

## Tomography

*State tomography* rebuilds the whole state from measurements. The number of
runs grows very fast with the number of qubits, so it stops at 6.

```python
from qcml.tomography import fidelity, state_tomography

rho = state_tomography(backend, bell, shots=2000, seed=0)
print(fidelity(rho, backend.state(bell)))  # close to 1
```

## Limits

- Circuits with measurement or noise are simulated by qcml's own code with a
  *density matrix*, at most 12 qubits. PennyLane and Qiskit are not used for this
  part, so all backends give the same numbers.
- A `while` loop may run at most 1000 times.
- A value set by a measurement can choose what happens, but cannot be an angle.
- A parameter inside an `if` or `while` block has no gradient.
