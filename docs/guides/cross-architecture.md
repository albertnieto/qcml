# Cross-architecture benchmark

A timing means little without the computer that produced it. qcml has a small
benchmark tool that runs **the same fixed workloads on any machine** (an Apple chip, an
Intel Mac, Linux on x86-64 or ARM, Windows, a computer with a GPU), writes one file per
machine, and then merges the files. It answers two questions:

1. **How fast** is each operation on this machine?
2. **Do all machines compute the same numbers?** They must, up to rounding. If they do
   not, `compare` says so and exits with an error.

It is made for engineering questions ("is the Rust simulator slower on Intel?", "does
the Metal GPU help?"). For scientific questions ("is a quantum kernel better than an
RBF kernel on this data?") use [the benchmark engine](benchmarking.md).

## Run it

Install qcml, then on each machine:

```bash
python -m qcml.bench.crossarch run --output benchmarks/crossarch/this-machine --size medium
```

It runs ten cases, one after the other, each in its own process, and prints one line per
case. Close other programs first, and plug in a laptop: a computer on battery is
slower, and the result records that. The result also records how busy the computer was
(the load per core). If it is above 0.25, the run prints a warning and `compare` repeats
it, because the timings then carry noise from other programs. With
`--wait-idle 600` the run waits up to ten minutes for the machine to become idle
before it starts.

The `result.json` of a run is small and is kept in the repository, in
`benchmarks/crossarch/<machine>/`, so that the numbers of a paper can be traced to the
machine that produced them. (`checkpoint.jsonl`, the file that lets an interrupted run
continue, is not kept.) Merge the results of all machines:

```bash
python -m qcml.bench.crossarch compare benchmarks/crossarch/*/result.json
```

The output is Markdown with four parts: the machines, warnings, the timings with a speed
factor against a baseline, and the agreement of the numbers. Use `--baseline LABEL` to
choose the baseline (the first file by default) and `--format json` for scripts.

## What is measured

| Case | What it measures | Needs |
| --- | --- | --- |
| `blas.matmul` | float64 matrix product: the linear-algebra library | NumPy |
| `blas.eigvalsh` | eigenvalues of a symmetric matrix | NumPy |
| `kernel.rbf.numpy` | classical RBF Gram matrix | NumPy |
| `kernel.rbf.jax-cpu` | the same with JAX, pinned to the CPU | JAX |
| `kernel.rbf.torch-cpu` | the same with PyTorch on the CPU | PyTorch |
| `sim.state.qcml` | state of a layered circuit, qcml's Rust simulator | compiled `qcml._native` |
| `sim.gradient.qcml` | energy and all gradients, same simulator | compiled `qcml._native` |
| `quantum.kernel.zz` | quantum kernel Gram matrix, qcml's own simulator | compiled `qcml._native` |
| `accel.matmul.torch` | float32 matrix product on a CUDA or Metal (MPS) GPU | PyTorch with a GPU |
| `accel.matmul.jax` | the same through a JAX GPU plugin | JAX with a GPU plugin |

`python -m qcml.bench.crossarch list` prints them. A case whose requirement is missing is
**skipped with its reason**, never silently dropped, so the table shows why a machine
has no number. `--cases "sim.*"` selects a family and `--exclude` leaves some out.

Each case reports:

- `first`: the first call alone. It includes compiling, loading and cold caches.
- `median`, `min`, `max`, `stdev`, `mad` and `iqr` of the timed calls, in seconds. The
  median is the headline number; the minimum is the best estimate of what the machine
  can do.
- `cpu_to_wall`: CPU time divided by wall time, which is about how many cores were busy.
  With `--threads 1` it should be close to 1. A much larger value means a library
  ignored the limit; a much smaller one means the machine was busy with something else.
- A rate (for example GFLOP/s), peak memory, and for the GPU cases the device.

## Threads and cores

The default is **one thread** per library (`--threads 1`): it makes machines comparable
whatever their core count. The limit is put in the environment of the new process
(`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`,
`RAYON_NUM_THREADS` and the XLA flags), because libraries read it when they start.

On Linux the process is also pinned to the first cores it may use. macOS and Windows
cannot do that from Python; the result says `pinned: false` and `compare` adds a warning.

`--threads 4` uses four, and `--threads all` leaves every library at its default (all
cores). Only compare machines that ran with the same setting; `compare` warns when they
differ.

## Do the machines agree?

Every case returns a *digest*: a few numbers that summarise its result (a norm, a sum,
the norm of a gradient). For two values \(a\) and \(b\) the scaled difference is

\[
\frac{|a - b|}{\max(1, |a|, |b|)},
\]

so a value close to zero is not judged by relative error alone. The largest difference
over all machines must be below the case's tolerance: \(10^{-9}\) for float64 work,
\(10^{-5}\) for classical kernels in JAX (which may compute in float32), and
\(10^{-3}\) for GPU float32 work. A difference above the tolerance is a **FAIL** and
`compare` exits with status 1. Only machines that ran a case with the same parameters
are compared.

## Resuming

Every finished case is written to `checkpoint.jsonl` in the output folder at once. If a
run is interrupted, continue it:

```bash
python -m qcml.bench.crossarch run --output results/this-machine --resume
```

Cases that finished (`ok` or `skipped`) are kept; `failed` and `timeout` ones run again.
`--resume` refuses to continue when the settings differ from the first run, because that
would mix two experiments. Without `--resume`, an existing checkpoint is an error, so a
result is never overwritten by accident.

A case that crashes or runs longer than `--timeout` (900 s by default) is recorded as
`failed` or `timeout`; the others still run, and `run` exits with status 1.

## What the result file contains, and what it does not

`result.json` holds the settings, the timings, the digests, and a description of the
machine: operating system and version, chip architecture (and whether Python runs under
Rosetta, which measures the translation and not the chip), processor name, cores and
memory, the instruction sets that matter (AVX2, AVX-512, FMA, NEON), the container CPU
quota, the power source, the Linux frequency governor, the versions of Python, qcml (and
its commit) and the numerical libraries, the BLAS that NumPy uses, the JAX devices and
the PyTorch GPU flags.

It holds **no host name, user name, network address or file path**, and only a short
list of environment variables (the thread limits, `XLA_FLAGS`, `JAX_PLATFORMS`,
`JAX_ENABLE_X64`). You can attach it to an issue. Print the machine description alone
with `python -m qcml.bench.crossarch machine`.

## Reading the results

- Compare like with like. Same qcml commit, same size, same threads. `compare` warns
  when they differ, and also when NumPy, JAX, PyTorch or SciPy have different versions
  (a gap can come from the library and not from the hardware).
- Short workloads (`--size tiny`) are for checking that the tool works. Their timings
  vary by tens of percent on a shared machine. Use `small` or larger for a measurement.
- A speed factor is `baseline time / this time`: above 1 means faster than the baseline.
- The first call is reported apart. A GPU or a JIT compiler pays a large cost once.

## GPUs

- **Metal (Apple GPUs):** through PyTorch (`mps`) or a JAX Metal plugin. Neither has
  64-bit floats, so the `accel.*` cases use float32 and have their own tolerance.
  Install `qcml[torch]`.
- **NVIDIA:** the same cases use a CUDA device when PyTorch or JAX can see one.
- Set `JAX_PLATFORMS` before running to choose the JAX platform. The `kernel.rbf.jax-cpu`
  case always uses the CPU, so it compares like with like.

## Intel Macs

Current JAX releases have no wheels for Intel macOS. JAX is an optional extra, so
`pip install qcml` works without it; the cases that need JAX (`kernel.rbf.jax-cpu`,
`accel.matmul.jax`) are skipped and say why, and all the others run. If Python on an
Apple chip is an Intel build, the result says `translated: true`; use an arm64 Python
instead.

## Continuous integration

The workflow `.github/workflows/crossarch.yml` runs the harness on Linux (x86-64 and
ARM), macOS (Apple chip) and Windows, merges the results in the job summary and fails if
the machines disagree on a number. Start it by hand (Actions, "Cross-architecture
benchmark") or wait for the weekly run. It does not gate pull requests: timings on shared
runners are noisy, and the agreement check is the part that must always hold.

## From Python

```python
from qcml.bench.crossarch import Settings, compare_results, load_results, run_suite

path = run_suite("results/here", Settings(size="tiny"), cases=["blas.matmul"])
print(compare_results(load_results([path])).to_markdown())
```

See the [API reference](../reference/bench.md) for `run_suite`, `measure`,
`compare_results` and `describe_machine`.
