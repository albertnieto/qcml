# Speed

You can choose two things that change how fast qcml runs:

- the **backend**: the library that simulates a circuit (`backend=`);
- for classical kernels, the **math library** that does the arithmetic:
  `"numpy"`, `"jax"` or `"torch"`.

Measure your own machine with the script in the repository:

```bash
python tools/speed.py --qubits 4 10
```

To compare several computers (Apple chip, Intel, Linux, a GPU) with the same workloads
and check that they compute the same numbers, see the
[cross-architecture benchmark](cross-architecture.md).

## What works

Every backend (also your own) works with quantum kernels, kernel models,
trained models and the benchmark. Classical kernels work with all three math
libraries. Quantum kernels and quantum models run on qcml's own simulator (only the
neural networks in `qcml.models` use JAX). They have no PyTorch version.

## Measured times

One run on a 4-core computer without a GPU, 4 qubits, 20 samples, in seconds.
These are repeated calls (the first call also compiles or imports). Treat them as
rough: on the same computer they changed by up to 1.5 times between runs.

| task | no backend or `"pennylane"` | `"qulacs"` | `"qiskit"` | `"cirq"` | `"qutip"` |
|---|---|---|---|---|---|
| kernel matrix | 0.001 | 0.009 | 0.054 | 0.080 | 0.121 |
| fit a kernel model | 0.014 | 0.026 | 0.104 | 0.154 | 0.264 |
| fit a trained model (2 steps) | 3.5 to 4.1 | 2.1 | 4.5 | 12 | 15 |

## What is compiled

The slowest loops of qcml are written in Rust, a compiled language. `pip` installs
them ready to use; there is nothing to switch on. One run on the same computer,
in milliseconds:

| task | qcml 0.4.1 (Python) | now |
|---|---|---|
| circuit with two kinds of noise, 4 qubits | 13 | 1.2 |
| the same, 8 qubits | 530 | 15 |
| the same, 10 qubits | 10900 | 110 |
| error rate of a surface code, distance 7, 500 trials | 62 | 2.4 |
| 1000 samples of a 100-qubit entangled state (`qcml.stabilizer`) | 118 | 1.3 |

The noisy circuit has four layers of `ry`, `rz` and a ring of `cx`, with
depolarizing noise and amplitude damping after every gate. The results are the
same as before, up to rounding.

Quantum kernels gain most from many qubits. Gates that only change phases (`rz`, `rzz`,
`cz`, ...) can be combined, so the simulator goes through the state once per layer and not
once per gate. The kernel matrix of 50 points with `zz_feature_map_kernel`, on one core, in
milliseconds, measured on a busy computer (the best of 75 runs, or of 21 from 14 qubits):

| qubits | one pass per gate | one pass per layer |
|---|---|---|
| 4 | 0.50 | 0.28 |
| 8 | 2.5 | 0.89 |
| 12 | 27 | 4.3 |
| 14 | 169 | 14 |
| 16 | 952 | 68 |

The default backend, `"qcml"`, is part of this. A circuit with layers of `ry`, `rz` and
a ring of `cx` (4 layers, 2 for 20 qubits), one run, in milliseconds:

| task | `"qcml"` | `"pennylane"` | `"qulacs"` |
|---|---|---|---|
| state, 4 qubits | 0.10 | 3.3 | 0.31 |
| state, 12 qubits | 0.55 | 11 | 2.6 |
| state, 20 qubits | 37 | 316 | 163 |
| energy and all gradients, 4 qubits | 0.04 | 0.20 | – |
| energy and all gradients, 12 qubits | 1.3 | 6.0 | – |

The gradients of PennyLane are measured after JAX has compiled them.

## Why some choices are slow

**Training on Qiskit, Cirq, QuTiP or Qulacs.** Without a backend, qcml gets all
gradients from one run of the circuit forwards and one backwards. These backends cannot do that, so each gradient needs two more circuit runs per trained
angle (the *parameter-shift rule*). `"qcml"`, and an added backend that has its own
gradients (`weighted_gradient`, see [Circuits](circuits.md)), do not need them.

qcml records a model's circuit once and afterwards only computes its angles, so
the time goes into running circuits, not into building them. Measured with
`VanillaQNN` on 4 qubits, batches of 8:

| training | without a backend | `"qulacs"` | `"qiskit"` |
|---|---|---|---|
| 20 steps | 0.04 s | 7 s | 31 s |
| 120 steps | 0.13 s | 39 s | – |

(Measured while other programs were running, so the last two are rather high.) With
`backend="pennylane"` both take about 10 seconds, mostly to compile. The simulators
differ: Qulacs is fast, Cirq and QuTiP take most of their time inside the
simulator. qcml warns when you train this way. A backend that only predicts, or
that runs a quantum kernel model, does not have this cost.

Some circuits cannot be recorded and are built again for every run: gates that
take a whole array (`AmplitudeEmbedding`, used by two models), sampling, and
hardware backends.

**Kernels on an added backend** send all data points in one call, as one circuit
with a table of angles. How fast that is depends on the simulator: some do all rows
at once, others one after the other.

## Faster repeated training with JAX

The code in this section needs `pip install "qcml[jax]"`.

This is for the neural networks and for models with `backend="pennylane"`: each `fit`
compiles its circuit again. JAX can save compiled code in a folder
and reuse it. In a measurement, a repeated `fit` went from 2.7 to 0.6 seconds.
It writes files, so qcml does not turn it on for you:

```python
import jax

jax.config.update("jax_compilation_cache_dir", "jax-cache")
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
```
