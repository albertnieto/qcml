# Preparing circuits for hardware

A real quantum computer runs only a few kinds of gates, has few qubits and is
controlled by *pulses*: short signals. This guide covers each step.

## Rewrite a circuit

`decompose` rewrites any circuit with only three kinds of gates: the rotations
`rz` and `ry`, and `cx` (which flips one qubit when another is 1). The result
does exactly the same.

```python
from qcml.circuits import Circuit, decompose, resources, simplify

circuit = Circuit(3, [("h", (0,)), ("ccx", (0, 1, 2)), ("swap", (1, 2))])
rewritten = simplify(decompose(circuit))  # simplify removes needless gates

counted = resources(rewritten)
print(counted.counts)
print(counted.depth)  # steps needed when different qubits work at once
```

`decompose` uses more gates than needed. `simplify` removes some of them: gates
that cancel, also when other gates stand between them, and rotations that can be
added up.

## From a matrix to a circuit

A gate is described by a table of complex numbers, a *unitary matrix*.
`synthesize` turns any such matrix into gates.

```python
import numpy as np

from qcml.circuits import synthesize

swap = np.eye(4)[[0, 2, 1, 3]]
print(resources(synthesize(swap)).counts)
```

A two-qubit matrix uses at most three `cx` gates, which is the fewest possible
in general. The number of gates grows about four times with every extra qubit.

## Cut a circuit in two

If a computer is too small, some circuits can be run in two pieces. Each
two-qubit gate between the pieces is replaced by several one-qubit operations,
and the results are added up.

```python
from qcml.cutting import cut_expectation

circuit = Circuit(
    4,
    [
        ("ry", (0,), 0.4),
        ("cx", (0, 1)),
        ("cx", (2, 3)),
        ("rzz", (1, 2), 0.7),  # the gate between the two pieces
        ("ry", (3,), 1.1),
    ],
)
result = cut_expectation(circuit, [("ZZZZ", 1.0)], partition=[0, 1])
print(result.value, result.widths, result.sampling_overhead)
```

The price: on a real computer each cut needs more runs, by about the factor
`sampling_overhead`. Without `shots`, qcml computes the pieces exactly. With
`shots`, it estimates the value from that many random runs, as a real computer
would:

```python
noisy = cut_expectation(
    circuit, [("ZZZZ", 1.0)], partition=[0, 1], shots=20_000, seed=0
)
print(noisy.value)  # close to the exact value
```

A *wire*, the line of one qubit, can be cut too: the first part measures the
qubit and the second part starts with a new one. Give the qubit and the number of
the gate before which to cut.

```python
from qcml.cutting import cut_wires

chain = Circuit(3, [("h", (0,)), ("cx", (0, 1)), ("cx", (1, 2))])
result = cut_wires(chain, [("ZZZ", 1.0), ("XXX", 1.0)], cuts=[(1, 2)])
print(result.value, result.widths, result.sampling_overhead)
```

## Waiting

`delay` makes qubits wait, and `barrier` stops gates from being merged across it.
Waiting qubits lose information. `t1` is the time in which a qubit that is `1`
mostly falls to `0`; `t2` is the time in which a superposition is mostly lost.

```python
from qcml.backends import get_backend
from qcml.noise import NoiseModel

backend = get_backend("pennylane")
waiting = Circuit(1, [("x", (0,)), ("delay", (0,), 20e-6)])  # seconds
print(backend.probabilities(waiting, noise=NoiseModel(t1=50e-6, t2=30e-6)))
```

In OpenQASM 3 these are `delay[20us] q[0];`, `barrier q;` and `box { ... }`.

## Pulses

A qubit is controlled by waves. A *frame* is one such wave: it has a *port* (the
line it travels on), a frequency and a phase. A *waveform* says how strong the
wave is over time.

```python
from qcml.pulse import Device, Frame, Schedule, gaussian

device = Device([5.0e9], drives={"d0": 0}, rabi_rate=25e6)
frame = Frame("f", "d0", frequency=5.0e9)  # the qubit's own frequency

schedule = Schedule()
schedule.play(frame, gaussian(1.0, 80e-9, 16e-9))
print(np.abs(schedule.unitary(device)).round(3))
```

A real qubit also loses information while the pulse plays. The *Lindblad
equation* describes this continuously. `density_matrix` solves it: give it
*collapse operators*, one for each way of losing information, and the qubit each
acts on. `relaxation_operators` makes them from the two usual decay times, `t1`
and `t2`.

```python
from qcml.lindblad import relaxation_operators

collapse = [(c, 0) for c in relaxation_operators(t1=20e-6, t2=15e-6)]
rho = schedule.density_matrix(device, collapse)
print(rho.diagonal().real.round(4))  # chance of 0 and of 1
```

## Calibrations in OpenQASM 3

A `defcal` block says which pulses make a gate. `read_openpulse` reads such a
program. It gives both what the gates should do and the pulses that are sent.

```python
from qcml.pulse import read_openpulse

program = read_openpulse("""
OPENQASM 3.0;
include "stdgates.inc";
defcalgrammar "openpulse";
cal {
  extern port d0;
  frame q0 = newframe(d0, 5.0e9, 0.0);
}
defcal rz(angle theta) $0 { shift_phase(q0, -theta); }
defcal sx $0 { play(q0, constant(1.0, 10ns)); }

sx $0;
rz(0.5) $0;
sx $0;
""")
schedule = program.schedule()
print(schedule.duration)  # 2e-08 seconds
pulses = schedule.unitary(device)
ideal = backend.probabilities(program.circuit)
print(np.abs(pulses[:, 0]) ** 2, ideal)  # the same chances
```

The simulation is a simple model: two levels per qubit, no noise. It is meant to
check what a calibration does, not to predict a particular computer.

Read: frames, `play`, `delay`, `barrier`, `set_phase`, `shift_phase`,
`set_frequency`, `shift_frequency` and the waveforms `constant`, `gaussian`,
`gaussian_square` and `drag`. Not read: measurement pulses, lists of samples and
control flow.
