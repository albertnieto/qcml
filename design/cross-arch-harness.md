# Cross-architecture benchmark harness: design

Status: **implemented in `qcml.bench.crossarch`** (this file explains why it is built
this way). Owner of this file: whoever changes the harness.

## Why

qcml is benchmarked on more than one kind of computer: Apple chips (with a Metal GPU),
Intel Macs, Linux on x86-64 and ARM, Windows, and machines with an NVIDIA GPU. The
numbers that the paper and the docs quote came from one Linux server, and the timing
script of the paper only ran there (`os.sched_setaffinity` exists on Linux only). Nobody
could say whether a difference between two machines came from the hardware, from a
different library version, or from a bug.

Two questions need an answer, every time, on every machine:

1. **Speed.** How long do the same operations take here?
2. **Agreement.** Do they give the same numbers here? (qcml is research software:
   numerical correctness matters more than speed.)

## Goals and non-goals

- **Goal:** one command that runs the same fixed workloads on any machine and writes one
  small file; a second command that merges the files of several machines into a table
  and fails if the numbers disagree.
- **Goal:** a result that can be trusted by a stranger: it says exactly what ran, with
  which library versions, how many threads, and what state the machine was in.
- **Goal:** safe to publish. No host name, user name, path or network address is stored.
- **Non-goal:** replace the paper experiments (`paper/experiments/`) or the model
  benchmark engine (`qcml.bench.run_benchmark`). Those answer *scientific* questions.
  This harness answers *engineering* ones, with small, fast, deterministic workloads.
- **Non-goal:** a leaderboard. Results are compared like with like (same size, same
  threads) and a machine is never ranked by a single number.

## Approach

### One process per case

Every case runs in a fresh Python process started by the runner.

- The thread settings (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
  `VECLIB_MAXIMUM_THREADS`, `RAYON_NUM_THREADS`, XLA flags) are read by a library when it
  is imported. The only reliable way to set them is in the environment of a new process.
- A case that crashes, hangs or runs out of memory is recorded as such and does not stop
  the others. A time limit per case is enforced by the runner.
- One case cannot warm caches or leave JIT state for the next one.
- On Linux the process is pinned to its first cores when it starts (`preexec_fn`),
  because the affinity of a thread is not inherited by threads that already exist.
  macOS and Windows have no such call; the result says `unpinned`.

### What is measured, and how

Each case has a *setup* (not timed) and a *run* (timed).

1. The first call is timed alone and reported as `first_seconds`. It includes compiling,
   loading and cold caches, which matter to a user.
2. `warmup` more calls are made and thrown away.
3. Up to `repeats` calls are timed with `time.perf_counter`, with the garbage collector
   off. The loop stops early when the total passes `budget` seconds, but not before three
   calls (one if even the first call was above the budget).
4. Reported: median, minimum, maximum, mean, standard deviation, median absolute
   deviation, inter-quartile range, and the ratio of CPU time to wall time. That ratio is
   how many cores were really busy: about 1 for `--threads 1`, and a sign of
   oversubscription if it is far above the thread setting.

The **median** is the headline number (robust to a disturbed repeat). The minimum is
kept because it is the least noisy estimate of what the machine can do.

Asynchronous libraries (JAX, PyTorch on a GPU) are synchronised inside the timed call,
otherwise only the launch would be timed.

### Correctness: digests

Every case returns a **digest**: a few numbers that summarise its result (a norm, a sum,
a gradient norm) and that do not depend on the order of equal eigenvalues or on the sign
of an eigenvector. `compare` checks that the digests of all machines agree within the
case's tolerance:

```
scaled difference = |a - b| / max(1, |a|, |b|)
```

The tolerance is a property of the case, fixed in the code: 1e-9 for float64 work, 1e-5
for libraries that may compute in float32, 1e-3 for GPU float32 work. A disagreement is
an error, not a footnote: `compare` exits with status 1.

### Cases

Names are dotted, so `--cases "sim.*"` selects a family.

| Case | What | Needs |
| --- | --- | --- |
| `blas.matmul` | `A @ B` in float64: how fast the linear-algebra library is | NumPy |
| `blas.eigvalsh` | eigenvalues of a symmetric matrix | NumPy |
| `kernel.rbf.numpy` | classical RBF Gram matrix | NumPy |
| `kernel.rbf.jax-cpu` | the same, JAX pinned to the CPU | JAX |
| `kernel.rbf.torch-cpu` | the same, PyTorch on the CPU | PyTorch |
| `sim.state.qcml` | state of a layered circuit on qcml's Rust simulator | built `qcml._native` |
| `sim.gradient.qcml` | energy and all gradients on the same simulator | built `qcml._native` |
| `quantum.kernel.zz` | quantum kernel Gram matrix, qcml's own simulator | compiled `qcml._native` |
| `accel.matmul.torch` | float32 matrix product on a CUDA or Metal (MPS) GPU | PyTorch with a GPU |
| `accel.matmul.jax` | the same through JAX on a GPU device | JAX with a GPU plugin |

A case whose requirement is missing is **skipped with a reason**, never dropped, so the
comparison table shows why a machine has no number.

Sizes: `tiny` (a few seconds in all; used by the tests and CI), `small` (default),
`medium`, `large`.

### Machine fingerprint

Recorded with every result: operating system and version, hardware architecture, the
architecture of the Python in use (they differ under Rosetta, and the result says so),
processor name, logical and physical cores, memory, instruction-set features that
matter (AVX2, AVX-512, FMA, NEON), the cgroup CPU quota in containers, the power source
(a laptop on battery is slower), the Linux frequency governor, Python, qcml (version,
commit, whether the Rust extension loaded), the versions of the numerical libraries, the
BLAS in use, the JAX devices and the PyTorch GPU flags.

### Files and resuming

`run` writes into one folder:

- `checkpoint.jsonl`: one line per finished case, flushed and synced at once. The first
  line is a header with the settings and the machine fingerprint.
- `result.json`: the final, shareable file, written atomically at the end.

`run --resume` continues where it stopped. It refuses when the settings differ from the
checkpoint (it would mix two experiments). Finished cases (`ok`, `skipped`) are kept;
`failed` and `timeout` cases are run again. Without `--resume`, an existing checkpoint is
an error, so a result is never overwritten by accident.

### Comparing machines

`compare FILE_OR_DIR ...` loads several `result.json` files and prints Markdown:

1. the machines (one row each);
2. warnings when the comparison is not like with like: other qcml commit, other library
   versions, other threads or size, a laptop on battery, a translated (Rosetta) Python;
3. timings per case and machine, with a speed factor against a baseline machine;
4. numerical agreement per case: the largest scaled difference of every digest, and
   PASS or FAIL.

`--format json` gives the same content for scripts. Exit status: 1 on any FAIL.

### Continuous integration

`.github/workflows/crossarch.yml` runs the `tiny` size on every platform that qcml has
wheels for (Linux x86-64 and ARM, Apple chip, Windows) and merges the results in a job
summary. It is started by hand and weekly, not on every push: timings on shared runners
are noisy, so CI checks that the harness works and that the numbers agree, and the
timings are kept as artifacts, not as a pass/fail gate.

## Alternatives that were considered

| Alternative | Why not |
| --- | --- |
| `pytest-benchmark` | Good for regression inside one machine's test run; it has no notion of a machine fingerprint, of process isolation or of a cross-machine agreement check, and it would make `pytest` a runtime dependency of a benchmark users run. |
| `asv` (airspeed velocity) | Built for the history of one project across commits on one machine, and heavy to set up (environments per commit). We need many machines at one commit. |
| Extend `tools/speed.py` | It prints one machine's table for people. It cannot be merged, resumed or checked for agreement. It stays as the quick look. |
| Put the cases in `paper/experiments/` | Those need the paper requirements (sQUlearn, Qiskit ML, ...) and run for hours. |

## Known limits

- Timings of tiny workloads on shared CI runners vary by tens of percent. Use `small` or
  larger, close other programs, and run on AC power.
- macOS and Windows cannot pin a process to cores from Python. Use `--threads 1` and
  read `cpu_to_wall` to see whether the run was disturbed.
- The Metal GPU is reached through PyTorch (`mps`) or the JAX Metal plugin. Neither has
  float64, so the `accel.*` cases use float32 and have their own tolerance.
- Intel macOS: current JAX releases have no wheels for it, so qcml's core install fails
  there. Cases that need only NumPy (and `qcml._native` built from source) still run when
  `qcml` can be imported.
- Peak memory is read from `resource.getrusage` and is missing on Windows.
