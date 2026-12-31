# Real quantum computers

So far the circuits were *simulated*: an ordinary computer calculated what a
quantum computer would do. qcml can also send them to a real one.

Two things are different on a real machine:

- You never see the **state** (the full list of numbers that describes the
  qubits). You only get **counts**: the circuit is run many times, each run is
  a **shot**, and you learn how often each result came out. So every number is
  an estimate, with some random error that gets smaller with more shots.
- You send a **job**, wait in a queue, and pay for the time.

## Try it without an account

`SimulatedDevice` behaves like a real machine but runs on your computer:

```python
from qcml.circuits import Circuit
from qcml.hardware import HardwareBackend, SimulatedDevice

backend = HardwareBackend(SimulatedDevice(seed=0), shots=1000)

bell = Circuit(2, [("h", (0,)), ("cx", (0, 1))])
print(backend.probabilities(bell))  # about half 00 and half 11
print(backend.expectation(bell, [("ZZ", 1.0)]))  # about 1
print(backend.shots_used)  # 2000: two jobs of 1000 shots
```

A `HardwareBackend` is used like any other [backend](circuits.md): in quantum
kernels, quantum models and benchmarks.

One limit: it does not run circuits that measure, reset or branch inside
(`measure`, `reset`, `set`, `if`, `while`).

```python
import numpy as np

from qcml import models
from qcml.kernels import quantum_kernels

X = np.random.default_rng(0).uniform(-1, 1, (10, 2))
y = np.array([-1, 1] * 5)

K = quantum_kernels.zz_feature_map_kernel.gram_matrix(X, X, backend=backend)

model = models.IQPKernelClassifier(backend=backend).fit(X, y)
```

A model sends one job for each batch of data points, not one per circuit, so
you wait in the queue less often. Training still needs many jobs: two extra
circuits for every trainable angle, for every data point.

`backend.state(...)` raises an error, because a real machine cannot give it.

## Limit what it may cost

```python
from qcml.hardware import BudgetError

careful = HardwareBackend(
    SimulatedDevice(),
    shots=100,
    max_total_shots=1_000,  # never send more than this in total
    confirm=lambda plan: plan.total_shots <= 500,  # or ask a person here
)
print(careful.plan(n_circuits=6))  # what 6 circuits would cost; sends nothing

try:
    quantum_kernels.zz_feature_map_kernel.gram_matrix(X, X, backend=careful)
except BudgetError as error:
    print(error)
```

- `max_total_shots` is 100 000 unless you change it. A job that would pass it is
  not sent.
- `confirm` is called before each job; returning `False` stops it.
- `plan.seconds` is a rough guess of the time on the machine, when the device
  gives one. It does not include the queue. Your provider's price list is what
  counts.
- A kernel matrix of `n` data points needs about `n * n / 2` circuits, so start
  small.
- Copies of a model share the backend and its limit. The limit holds within one
  Python program; benchmarks on a device therefore run without extra processes.

## Do not lose a job

Queues can take hours. With `job_file`, the job's number is written to a file
before waiting:

```python
backend = HardwareBackend(SimulatedDevice(), shots=100, job_file="jobs.json")
backend.probabilities(bell)
```

If your program stops, run it again: it collects the same job and does not pay
twice. The finished counts stay in the file, so the same circuit is **not
measured again** until you delete the file. (The simulated device forgets its
jobs when the program ends; real providers keep them.)

## IBM

```bash
pip install "qcml[ibm]"
```

You need an IBM Quantum account, saved once on your computer as described in
[IBM's instructions](https://quantum.cloud.ibm.com/docs/en/guides/cloud-setup).

<!-- skip: needs an account -->
```text
from qcml.hardware.ibm import IBMDevice

device = IBMDevice("ibm_brisbane")  # the name of a chip you may use
backend = HardwareBackend(device, shots=1024, job_file="jobs.json")
```

qcml uses Qiskit's compiler to rewrite your circuit for the chip: its own set of
gates, and only between qubits that are connected.

Without an account, IBM's **fake** chips imitate real ones, errors included:

```python
from qiskit_ibm_runtime.fake_provider import FakeManilaV2

from qcml.hardware.ibm import IBMDevice

fake = IBMDevice(FakeManilaV2())
noisy = HardwareBackend(fake, shots=1000, poll_seconds=0.1)
print(noisy.probabilities(bell))  # mostly 00 and 11, plus some errors
```

## Amazon Braket

Braket is Amazon's service; it reaches machines of several makers.

```bash
pip install "qcml[braket]"
```

Without an account, its simulator runs on your computer:

```python
from qcml.hardware.braket import BraketDevice

backend = HardwareBackend(BraketDevice(), shots=1000)
print(backend.probabilities(bell))
```

For a real machine you need an AWS account: pass
`BraketDevice(braket.aws.AwsDevice(arn))`, where the `arn` is the machine's
address shown in the AWS console.

## Reduce the errors

Real machines make mistakes. The [error mitigation](measurement.md) tools work
with a hardware backend. For example, to correct wrong readings:

```python
from qcml.mitigation import calibrate_readout, correct_readout

wrong_readings = calibrate_readout(backend.probabilities, 2)
print(correct_readout(backend.probabilities(bell), wrong_readings))
```

An `IBMDevice` can also give you the chip's measured errors as a
[noise model](measurement.md), so you can rehearse on your own computer:

```python
from qcml.backends import get_backend

noise = fake.noise_model([0, 1])  # the chip's qubits 0 and 1
# the noise model knows only the chip's own gates, such as x and cx
flip = Circuit(2, [("x", (0,)), ("cx", (0, 1))])
print(get_backend().probabilities(flip, noise=noise))  # mostly 11
```

## What has been tested

The IBM and Braket parts are tested with their simulators and fake chips. They
have **not yet been run on a real quantum computer**.
