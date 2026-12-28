# Speed

You can choose two things that change how fast qcml runs:

- the **backend**: the library that simulates a circuit (`backend=`);
- for classical kernels, the **math library** that does the arithmetic:
  `"numpy"`, `"jax"` or `"torch"`.

Measure your own machine with the script in the repository:

```bash
python tools/speed.py --qubits 4 10
```

## What works

Every backend (also your own) works with quantum kernels, kernel models,
trained models and the benchmark. Classical kernels work with all three math
libraries. Quantum kernels and models always use JAX; they have no PyTorch
version.

## Measured times

One run on a 4-core computer without a GPU, 4 qubits, 20 samples, in seconds.
These are repeated calls (the first call also compiles or imports). Treat them as
rough: on the same computer they changed by up to 1.5 times between runs.

| task | no backend or `"pennylane"` | `"qulacs"` | `"qiskit"` | `"cirq"` | `"qutip"` |
|---|---|---|---|---|---|
| kernel matrix | 0.001 | 0.009 | 0.054 | 0.080 | 0.121 |
| fit a kernel model | 0.014 | 0.026 | 0.104 | 0.154 | 0.264 |
| fit a trained model (2 steps) | 2.6 to 3.6 | 4.5 | 6.1 | 12 | 16 |

## Why some choices are slow

**Training on any backend other than PennyLane.** Without a backend, JAX
compiles the whole circuit and gets all gradients in one pass. A backend cannot
be compiled that way, so:

1. each gradient needs two more circuit runs per trained angle (the
   *parameter-shift rule*);
2. the circuits run one at a time, and for each one PennyLane builds and
   converts a new circuit object. In a measured run of 5 training steps this
   took about half of the time; the simulator itself took about a tenth.

The difference grows with the number of angles and training steps (up to about
100 times). qcml warns when you train this way. A backend that only predicts, or
that runs a quantum kernel model, does not have this cost.

**Kernels on an added backend** run one circuit per data point. That is fast
enough for most data; the built-in path computes all points in one batch.

## Faster repeated training

Each `fit` compiles its circuit again. JAX can save compiled code in a folder
and reuse it. In a measurement, a repeated `fit` went from 2.7 to 0.6 seconds.
It writes files, so qcml does not turn it on for you:

```python
import jax

jax.config.update("jax_compilation_cache_dir", "jax-cache")
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
```
