# AGENTS.md

Guidance for AI coding agents (and humans) working in this repository.
Read it fully before changing code. Keep it up to date when you change how
the project is built, tested or organised.

## Project in one paragraph

`qcml` is the **Quantum Computational Methods Library**, in Python with its slowest loops in Rust. Its main use
is **benchmarking quantum vs. classical machine learning**, focused on kernel
methods. It provides backend-free circuits (run on PennyLane, Qiskit, Cirq, QuTiP or Qulacs, read and
written as OpenQASM 3), quantum algorithms (variational ones, time evolution,
phase estimation, search, QSVT, quantum walks), hardware preparation, classical
kernels
(NumPy / JAX / PyTorch), quantum kernels (PennyLane + JAX), scikit-learn
compatible quantum and classical classifiers, a grid-search benchmark engine,
and synthetic dataset generators. It is public,
published on PyPI as `qcml`, cited through Zenodo, and used for research:
**numerical correctness matters more than anything else.**

## When you finish a task

When you finish a task, send the user a push notification, if your tool can send
one: one line that says what is done and what needs a decision.

This file is the only one with instructions for agents. Do not add a second one
(`CLAUDE.md`, `GEMINI.md`, ...).

## Setup

Use [uv](https://docs.astral.sh/uv/). Python 3.11+ is required, and Rust
([rustup.rs](https://rustup.rs)) to install from the repository.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e . --group dev          # core + test + lint tools
uv pip install -e ".[torch]" --group dev # also the optional PyTorch backend
```

After a change in `rust/`, run `make native`: Python uses the compiled file
`qcml/_native*`, which does not change by itself.

Plain pip works too: `pip install -e . && pip install --group dev` (pip ≥ 25.1).

## Commands

| Task | Command |
| --- | --- |
| Fast tests (~40 s) | `pytest -m "not slow"` |
| All tests incl. model smoke tests (~4 min) | `pytest` |
| One file / one test | `pytest tests/kernels/test_classical_kernels.py -k rbf` |
| Coverage | `pytest --cov=qcml --cov-report=term-missing` |
| Lint | `ruff check .` |
| No stray files | `python tools/check_layout.py` |
| Lint and format Rust | `cd rust && cargo clippy --release && cargo fmt` |
| Format | `ruff format .` (check only: `ruff format --check .`) |
| Doctests (examples in docstrings) | `pytest --doctest-modules qcml/kernels/classical/*_kernel.py qcml/kernels/quantum_kernels.py qcml/utils/circuits.py qcml/utils/kernel.py qcml/bench/grid_search.py qcml/bench/benchmark.py qcml/bench/experiment.py qcml/bench/conditions.py qcml/bench/cost.py qcml/bench/shards.py qcml/bench/report.py qcml/bench/statistics.py qcml/bench/crossarch.py qcml/bench/machine.py qcml/metrics.py qcml/kernels/custom.py qcml/kernels/analysis.py qcml/kernels/combine.py qcml/kernels/bandwidth.py qcml/kernels/approximation.py qcml/kernels/multiple.py qcml/kernels/qiskit_kernels.py qcml/models/classical/kernel_models.py qcml/data/two_curves.py qcml/data/hidden_manifold.py qcml/data/linearly_separable.py qcml/data/bars_and_stripes.py qcml/data/classical.py qcml/data/spins.py qcml/data/registry.py qcml/data/real.py qcml/data/regression.py qcml/data/quantum.py qcml/data/quantum_states.py qcml/data/timeseries.py qcml/models/classical/svc.py qcml/models/generative.py qcml/models/quantum/kernel_regression.py qcml/models/quantum/regression.py qcml/circuits/ir.py qcml/circuits/recording.py qcml/circuits/openqasm.py qcml/backends/__init__.py qcml/backends/conformance.py qcml/backends/pennylane_device.py qcml/backends/recorded.py qcml/operators.py qcml/encoding.py qcml/problems.py qcml/instances.py qcml/hardness.py qcml/optim.py qcml/algorithms/ansatz.py qcml/algorithms/vqe.py qcml/algorithms/qaoa.py qcml/algorithms/vqd.py qcml/algorithms/adapt.py qcml/algorithms/ssvqe.py qcml/algorithms/variational_time.py qcml/noise.py qcml/measurement.py qcml/shadows.py qcml/mitigation.py qcml/hardware/device.py qcml/tomography.py qcml/circuits/decompose.py qcml/circuits/simplify.py qcml/circuits/synthesis.py qcml/cutting.py qcml/trajectories.py qcml/leakage.py qcml/lindblad.py qcml/calibration.py qcml/noise_learning.py qcml/device_tests.py qcml/error_correction.py qcml/stabilizer.py qcml/mps.py qcml/pulse/schedule.py qcml/algorithms/time_evolution.py qcml/algorithms/phase_estimation.py qcml/algorithms/amplitude.py qcml/algorithms/block_encoding.py qcml/algorithms/qsvt.py qcml/algorithms/walks.py qcml/algorithms/born_machine.py qcml/algorithms/autoencoder.py qcml/algorithms/diagnostics.py qcml/algorithms/surrogate.py qcml/algorithms/reservoir.py qcml/algorithms/state_preparation.py qcml/algorithms/chemistry.py qcml/algorithms/integrals.py qcml/algorithms/spectrum.py qcml/algorithms/tapering.py qcml/algorithms/linear_systems.py qcml/algorithms/subspace.py qcml/algorithms/sqd.py qcml/algorithms/arithmetic.py qcml/algorithms/differential.py qcml/algorithms/shor.py qcml/algorithms/natural_gradient.py qcml/visualization/circuit_drawing.py` |
| Build wheel + sdist | `uv build && uvx twine check dist/*` |
| Build the docs (fails on broken links) | `uv pip install -e . --group docs && mkdocs build --strict` |
| Run the examples | `pytest tests/test_examples.py` (they are marked slow) |
| All pre-commit hooks | `pre-commit run --all-files` |

The `Makefile` wraps these (`make test`, `make lint`, `make format`, …).
Before you say a change is done: **`ruff check .`, `ruff format --check .`
and `pytest -m "not slow"` must pass**. Run the full `pytest` when you touch
`qcml/models`, `qcml/utils/model.py` or `qcml/utils/circuits.py`.

## Repository map

```
qcml/
  circuits/               ir.py (Circuit), matrices.py, classical.py, recording.py, openqasm.py, decompose.py,
                          synthesis.py, two_qubit.py, simplify.py, resources.py; PennyLane encodings
                          and ansatze (loaded only when used)
  backends/               base.py (shared tasks), builtin.py (qcml's own simulator, the default),
                          one file per other backend, conformance.py (check_backend),
                          _matrix.py (shared by the backends that use qcml's matrices),
                          pennylane_device.py (runs the quantum models on any backend),
                          recorded.py (records a circuit once, to train it on a backend)
  qml/                    re-exports qcml.kernels and qcml.models
  _validation.py          shared input checks (kernels, model settings, generators)
  noise.py, lindblad.py, calibration.py, noise_learning.py, measurement.py, shadows.py, mitigation.py, tomography.py
                          measurement tools (backends/density.py simulates noise exactly,
                          trajectories.py with random runs, leakage.py with 3 levels)
  stabilizer.py, mps.py   Clifford circuits; matrix product states
  device_tests.py         randomized benchmarking, XEB, quantum volume
  error_correction.py     repetition and surface codes, union-find decoder
  hardware/               real quantum computers: backend.py (jobs, limits), device.py, ibm.py, braket.py
  cutting.py, pulse/      circuit cutting; pulse schedules and OpenPulse reading
  algorithms/             one file per method (use the backend interface only)
  encoding.py             data encodings as objects: circuit, kernel, derivatives
  operators.py            PauliSum; problems.py: spin and graph problems
  instances.py            hard-instance generators; hardness.py: measures of one instance
  qoblib.py               readers for the public QOBLIB instances; mqlib.py for MQLib files
  optim.py                optimizers (gradients come from Backend.objective)
  kernels/
    classical/            one file per kernel = dispatcher with `backend=` arg
      _backend.py         lazy loader: imports numpy/jax/torch sub-package on demand
      numpy/ jax/ torch/  one implementation per backend, same signature
    combine.py            sums and products of kernels; bandwidth.py: median heuristic
    approximation.py      Nystrom and random Fourier features for large data
    multiple.py           learned weighted sums of kernels
    quantum_kernels.py    quantum kernels on qcml's simulator, each with a .gram_matrix fast path
    _quantum_jax.py       the same circuits for JAX, loaded only for JAX data
    feature_maps.py       their circuits as qcml Circuits, run with backend=
  models/
    quantum/              quantum classifiers (most adapted from XanaduAI/qml-benchmarks)
    classical/            SVC/perceptron/MLP baselines and kernel variants
    __init__.py           public model list + thin sklearn wrappers with benchmark defaults
  bench/                  GridSearch, ParameterGrid, ModelEvaluator, checkpoints, grids/,
                          crossarch.py + machine.py (the same workloads on every machine,
                          merged and checked for agreement: python -m qcml.bench.crossarch)
  data/                   synthetic dataset generators; generate_*.py are scripts
                          that write to datasets/, which git ignores
  utils/                  kernel.py (Gram matrices), model.py (training loop, helpers),
                          circuits.py (broadcast helper), logging, plotting, GPU helpers
  scripts/                command-line scripts (not imported by the library)
benchmarks/               the reference experiment and its saved scores
rust/                     the compiled part, module qcml._native: apply.rs (a small matrix on a long
                          vector), density.rs (noise), decoder.rs (union-find), tableau.rs (stabilizers)
docs/                     MkDocs site: guides, tutorial, API reference (mkdocs.yml)
examples/                 runnable scripts, run by tests/test_examples.py and shown in the docs
tests/                    mirrors qcml/; conftest.py has shared fixtures
tools/                    developer scripts, not shipped in the wheel
design/                   plans and design notes
paper/                    the paper: text, experiments and their result files
```

## Where files go

The root folder is closed. It holds the folders of the map above, the project files that
are there now, and nothing else. `tools/check_layout.py` has the full list; pre-commit, CI and
`tests/test_layout.py` run it, and a pull request with a stray file fails.

- **Never add a folder or a file to the root** unless the maintainer asks for it. Then add it to
  the list in `tools/check_layout.py` and to the map above in the same commit.
- Data, results, logs and notebooks are made by scripts and stay out of git. The exceptions are
  `benchmarks/` and `paper/data/`.
- Scratch files go to a temporary folder outside the repository.
- A script writes only where the user says (`--output`) or to a folder that git ignores, and
  never when it is imported.
- Look at `git status` before each commit, and add files by name: no `git add -A` and no
  `git add .`.

## Rules that keep the library correct

1. **Kernels are pairwise and reduce over the last axis.** A kernel takes two
   vectors of shape `(n_features,)` and returns a scalar; two matrices give the
   Gram matrix `(n1, n2)`, which `SVC(kernel=...)` needs. Classical kernels use
   `sum(..., axis=-1)` (not `np.dot` / plain `sum`) so batched inputs
   `(..., n_features)` broadcast, and are wrapped in `check_inputs`, which lets
   users pass vectors and matrices only (qcml itself stacks arrays inside
   `allow_batches()` to build tables); quantum
   kernels go through `qcml.kernels._shapes.pairwise`.
2. **Every classical kernel exists in all three backends with the same
   signature and the same maths.** Add a test case in
   `tests/kernels/test_classical_kernels.py::REFERENCE_CASES` that checks the
   value against scikit-learn or a closed-form formula.
3. **Quantum kernels must be valid kernels**: symmetric, positive
   semi-definite, `K(x, x) = 1`, values in `[0, 1]`. Fidelity kernels return
   the overlap `|<phi(y)|phi(x)>|^2` (computed from state vectors, equal to
   `qml.probs(...)[0]` of the overlap circuit), never an expectation value.
   Any randomness inside a kernel must be seeded (see
   `projected_quantum_kernel(seed=...)`), and hyperparameters such as a
   bandwidth must not depend on the pair of points. Each quantum kernel has a
   `kernel.gram_matrix(X1, X2)` fast path; keep it and the pairwise form in
   sync (`test_pairwise_matches_gram_matrix`), and test new kernels against the
   overlap circuit in PennyLane and the formula in the paper they cite.
4. **Never import optional libraries at module import time** in code that
   core modules import. `torch`, `matplotlib`, `seaborn`, `qiskit`, `qutip`,
   `umap`, `pynvml`, … must stay optional (see the extras in
   `pyproject.toml`). `tests/kernels/test_classical_kernels.py` checks that
   `import qcml.kernels` does not load torch, jax or PennyLane.
5. **Models follow the scikit-learn estimator contract**: `__init__` only
   stores its arguments unchanged; anything learned goes in attributes ending
   in `_`; never create shared mutable objects (estimators, dicts you mutate)
   as default arguments — build them in `fit` (see `make_kernel_classifier`
   in `qcml/utils/model.py`). `sklearn.base.clone(model)` must work.
6. **Quantum models inherit `QuantumClassifier`**
   (`qcml/models/quantum/_base.py`). It accepts any labels, more than two
   classes, and handles input checks and pickling; a model implements `_fit`
   (labels `-1` and `1`) and `_predict_proba`, and lists compiled circuits in
   `_compiled`. Validate input with `raise ValueError(...)`, not `assert`
   (asserts vanish under `python -O`).
7. **Non-convergence is a warning, not an error.** `qcml.utils.model.train`
   emits `ConvergenceWarning` and returns the parameters, like scikit-learn.
8. **Reproducibility**: functions that use randomness accept a seed
   (`random_state`, `seed`) and use `np.random.default_rng(seed)` or JAX keys.
9. **Libraries don't configure logging.** Use `logger = logging.getLogger(__name__)`.
   Never call `logging.basicConfig` or `print` in library code (scripts and
   explicit display helpers are the exception).
10. **No star imports** (`from x import *`). They hid missing imports here before.
11. **Rust is for loops that a measurement shows to be slow**, not for rules or
   input checks. The same loop in plain Python goes to `tests/slow_versions.py`,
   and `tests/test_native.py` compares both. Results that use random numbers must
   not change: draw them in Python.

## Dependency facts and traps

- **JAX is pinned `<0.11`**: PennyLane ≤ 0.45 calls `jax.core.is_concrete`,
  which JAX 0.11 removed. Lift the pin only after checking a PennyLane release
  that works (run `tests/kernels/test_quantum_kernels.py` and the model tests).
- **PennyLane device names**: use `"default.qubit"`. `"default.qubit.jax"` was
  removed. `qml.broadcast` was removed too: use `qcml.utils.circuits.broadcast`.
  Set shots with `@qml.set_shots(n)` on the QNode, not on the device.
- **scikit-learn ≥ 1.9 deprecations**: `SVC(probability=...)` and
  `LogisticRegression(C=...)`. Use `make_kernel_classifier` (it predicts
  with the SVC decision and fits one slope for the probabilities) and `_PROBABILITY_DEFAULT` in the
  SVC wrappers. The test suite must stay free of `FutureWarning`s from qcml.
- Importing quantum kernels or quantum models enables JAX 64-bit mode
  (`jax_enable_x64`) globally. This matches the upstream benchmarks.
- Circuits, noise, algorithms and encodings must load without JAX and PennyLane
  (`tests/backends/test_builtin.py` checks it). Import them inside the function that
  needs them.
- Simulator qubit order: qubit 0 is the **most significant** bit (same as
  PennyLane).

## Documentation

- Studies (a question, what was run, what it does not show) go in `docs/research/`.
- Every user-visible change needs the docs updated: the guide in `docs/guides/`
  and the docstring. API pages are generated from docstrings (Google style), so
  write the docstring first.
- Code blocks in the guides must run. Numbers quoted in the docs must come from
  a real run (the scripts in `examples/` produce them).
- `mkdocs build --strict` must pass (CI checks it). Do not link to files outside
  `docs/` with relative paths; use the GitHub URL.
- Explain things in plain language for readers who are new to quantum computing
  or to machine learning: define a term the first time it is used.

## Code style

- Ruff handles linting and formatting (config in `pyproject.toml`), line
  length 88, target Python 3.11. Run `ruff format` instead of formatting by
  hand.
- Docstrings: Google style (`Args:`, `Returns:`, `Raises:`), and say *what the
  maths is* for kernels and models.
- New files start with the Apache 2.0 header used across the package (copy it
  from any file). Files adapted from XanaduAI/qml-benchmarks keep the
  `Copyright 2024 Xanadu Quantum Technologies Inc. / Modified by ...` header —
  do not remove it.
- Prefer modern typing (`list[int]`, `X | None`) with
  `from __future__ import annotations` in new modules.

## Tests

- Put tests next to the matching area under `tests/` and keep them fast;
  mark anything that trains a quantum model or takes more than a few seconds
  with `@pytest.mark.slow`.
- Mark PyTorch-only tests with `requires_torch` from `tests/conftest.py`
  (or use `array_backends()` to parametrise over backends).
- Write output only to `tmp_path`, never into the repository.
- A bug fix comes with a test that fails before the fix.

## Commits and pull requests

- Every commit names both the maintainer and the agent: the maintainer's git
  identity (as in the history) is the author, and the message ends with a
  `Co-Authored-By:` line for the agent. Never commit as the agent alone.
- Small, focused commits with an imperative subject line
  ("Fix rbf_kernel default gamma"). Explain *why* in the body.
- Add a line under `## [Unreleased]` in `CHANGELOG.md` for every user-visible
  change (Added / Changed / Fixed / Removed).
- Follow `.github/pull_request_template.md`. CI (lint, tests on 3.11–3.13,
  PyTorch backend, model tests, build) must be green.

## Things not to do

- Don't change numerical behaviour of a kernel or model silently — call it out
  in the changelog, it changes published benchmark results.
- Don't add heavy dependencies to the core `dependencies` list; use an extra.
- Don't commit datasets, results, checkpoints, logs or notebooks with outputs
  (see `.gitignore` and "Where files go"). The exceptions are `paper/data/`, `benchmarks/`, the reference results
  that `tools/check_reference.py` verifies (replace them only on purpose, and say
  so in the changelog), and `benchmarks/crossarch/<machine>/result.json`, the
  cross-architecture runs the paper cites (add one per machine; never edit one).
- Don't bump the version or publish releases unless asked; releases are made
  by pushing a `vX.Y.Z` tag (see `.github/workflows/release.yml`).

## Exact sources

Every implementation names the source it comes from, in its module or function docstring:
a paper with its version and the equation or algorithm number, or a repository with its
full commit, file and function. It says whether it follows the source exactly, or where
it differs and why. Code with no source says "own design"; a method taken from the
literature without reading the paper says so. Never write a reference from memory, and
read the code before writing how it differs.
