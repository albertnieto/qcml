# Backlog

Planned work, done one item at a time, top to bottom. Tick a box only when the
change has tests, docs and a `CHANGELOG.md` line, and CI is green. See `AGENTS.md`
for the rules every change follows.

The work after 1.0 is planned in two files: the
[roadmap to qcml 2.0](design/qcml-2.0-roadmap.md) and the
[backlog for version 2 of the paper](design/v2-backlog.md), with real hardware.

## 0.2.1

### 1. Cleanup

- [x] `qcml.simulator`: warn that it will be removed in 0.3 (point to PennyLane
      later); stop adding features to it.
- [x] RBF and Gaussian kernels: one shared implementation. Keep both names and both
      default `gamma` values, so no result changes.

### 2. Benchmark engine

- [x] Record each run's setup: library versions, seeds, settings, date.
- [x] Problems with more than two classes.
- [x] Regression (predicting numbers), with regression metrics and baselines.
- [x] Nested cross-validation (tune and score on separate data).
- [x] Statistics across many datasets (Friedman and Nemenyi tests) and a
      correction for making many comparisons.
- [x] Give every model the same tuning budget, and report it.
- [x] Feature scaling as a setting to tune (very important for quantum models).
- [x] Time limit per run; run in parallel; resume safely after a crash.
- [x] Learning curves (score against number of training samples).

### 3. Datasets

Every generator takes a seed and has a test and a docs entry.

- [x] One registry that lists all datasets with their size, classes and source.
- [x] From Xanadu's qml-benchmarks: spin blobs, 8 blobs, Ising.
- [x] Classical synthetic: moons, circles, XOR, spirals, checkerboard, Gaussian
      blobs and quantiles.
- [x] Small real datasets (scikit-learn: iris, wine, breast cancer, digits).
- [x] Larger real datasets through an optional loader (OpenML, Fashion-MNIST).
- [x] Regression datasets.
- [x] Quantum-designed: ad hoc data (Havlicek et al. 2019), data engineered with
      the geometric difference (Huang et al. 2021), discrete logarithm (Liu et
      al. 2021), quantum phases of matter.

### 4. Classical kernels

Every kernel works on NumPy, JAX and PyTorch (`AGENTS.md`, rule 2).

- [x] One value of `gamma` per feature (ARD).
- [x] Add and multiply kernels together.
- [x] More kernels: inverse multiquadric, Cauchy, exponential chi-squared,
      arc-cosine, spectral mixture.
- [x] Choose `gamma` from the data (median heuristic).
- [x] Faster approximations for large data: Nystrom, random Fourier features.
- [x] Kernel ridge regression, support vector regression, Gaussian processes.
- [x] Learn a weighted mix of kernels (multiple kernel learning).
- [x] Check and repair kernel matrices (centring, positive semi-definiteness).

### 5. Quantum kernels

- [x] More feature maps: Z, ZZ, Pauli, hardware-efficient.
- [x] Data scale ("bandwidth") as a normal setting of every quantum kernel.
- [x] Projected kernels with different measurements and qubit groups.
- [x] Covariant kernels (Glick et al.).
- [x] Kernel from classical shadows (Huang et al. 2020; used in an openQARP
      example).
- [x] Simulated measurement shots and hardware noise.
- [x] Warn when kernel values become almost all equal (exponential concentration).

### 6. Other libraries

All optional installs, never required.

- [x] Qiskit: kernels and feature maps, tested to match PennyLane.
- [x] openQARP (Apache 2.0, Fujitsu): take only models we lack, no engine.
      Checked 2026-12-24: it targets chemistry, physics and optimisation; its one
      machine-learning example is the projected quantum kernel, which we have.
      Nothing to add.

### 7. Models

- [x] Energy-based models from qml-benchmarks (restricted Boltzmann machine,
      deep EBM).
- [x] Compare our models with Xanadu's repository file by file for later fixes.
      Checked 2026-12-24: all differences are our fixes (listed in
      docs/guides/models.md); upstream has nothing we lack.
- [x] More classical baselines (random forest, gradient boosting, logistic
      regression, k-nearest neighbours), so quantum models face strong opponents.

## 0.3

- [x] Change the `qcml.simulator` warning: it is removed in 1.0, not in 0.3,
      because it has no replacement yet.

The rest of 0.3 and the later versions follow. 0.2.1 above is finished first.

## Rules from 0.3 on

- qcml means "Quantum Computational Methods Library". The package name stays
  `qcml`.
- The algorithms are qcml's own code. A third-party quantum library is used only
  as a **backend**: the library that runs a circuit (PennyLane, Qiskit or your own).
  Math libraries (NumPy, SciPy, JAX, scikit-learn) stay as they are.
- [openQARP](https://github.com/OpenQARP/openqarp) is a reference, never a
  dependency. We may read it and copy or adapt its code (Apache 2.0). A copied
  file keeps its copyright header, says what we changed, and we pass on the
  notices in its `NOTICE` file.
- Any other library plugs in as your own backend (`register_backend`); nothing
  in qcml needs it.
- A folder is created only when it has code in it.
- Every method is checked against a known exact answer or the formula in its
  paper. Moving old code must not change any result.

## 0.3 (continued): new base

- [x] New description in the README, docs and `pyproject.toml`.
- [x] Our own way to describe a circuit and what to measure, independent of any
      backend, as a gate list or with gate functions
      ([design](design/0.3-backend-layer.md)).
- [x] Read and write OpenQASM 3: everything that does not depend on a
      measurement result.
- [x] One backend interface, with PennyLane as the first backend.
- [x] A second backend (Qiskit), to prove the interface is not tied to
      PennyLane.
- [x] New folders `qcml.qml` and `qcml.backends`. Old imports keep working.
      (`qcml.algorithms` is created in 0.4, when it has code.)

Done when the same circuit gives the same numbers on both backends.

## 0.3 (continued): variational algorithms (a classical optimizer tunes a circuit)

Planned as 0.4, now part of 0.3 ([design](design/0.3-algorithms.md)). The later
version numbers stay as they are.

- [x] Shared optimizers: gradient descent, SciPy optimizers, Rotosolve.
- [x] Problem descriptions: sums of Pauli operators, spin models, graph problems.
- [x] VQE (lowest energy of a system).
- [x] QAOA (choose-the-best problems, such as splitting a graph).
- [x] VQD (energies above the lowest one).

Done when each one matches the exact answer on small problems and has a guide.

## 0.3 (continued): measurement (getting information out of a circuit)

Planned as 0.5, now part of 0.3 ([design](design/0.3-measurement.md)).

- [x] Group measurements that can be taken together.
- [x] Classical shadows: one shared implementation, also used by the shadow
      kernel.
- [x] Finite shots and noise for all algorithms (today only kernels have them).
- [x] Mid-circuit measurement and reset on every backend, and OpenQASM 3 `if`,
      `while` and `reset`.
- [x] Error mitigation: reduce the effect of noise (from papers; not seen in
      openQARP).
- [x] Tomography: rebuild a state from measurements (from papers; not seen in
      openQARP).
- [x] The rest of OpenQASM 3 that a simulator can compute: bit operations,
      arrays of numbers, bit strings and `def` subroutines that return a value.

## 0.3 (continued): algorithms without a training loop

Planned as 0.6, now part of 0.3.

- [x] Time evolution: Trotter and qDRIFT.
- [x] Quantum phase estimation, standard and iterative.
- [x] Amplitude amplification (including Grover) and amplitude estimation.

## 0.3 (continued): advanced variational algorithms

Planned as 0.7, now part of 0.3.

- [x] ADAPT-VQE (builds the circuit step by step).
- [x] SSVQE (several energies at once).
- [x] Variational imaginary and real time evolution.

## 0.3 (continued): spectral methods

Planned as 0.8, now part of 0.3.

- [x] Block encoding: put a matrix inside a circuit.
- [x] Qubitization.
- [x] Quantum singular value transformation (QSVT).
- [x] Quantum walks (from papers; not seen in openQARP).

## 0.3 (continued): preparing circuits for hardware

Planned as 0.9, now part of 0.3. ([design](design/0.3-hardware.md))

- [x] Gate decomposition and circuit simplification.
- [x] Unitary synthesis.
- [x] Circuit cutting.
- [x] Resource estimation: count qubits, gates and depth.
- [x] Hardware pulse and timing commands (OpenQASM 3 `defcal`, `delay`, `box`),
      with a design of how pulses are simulated.

## 0.3 (continued): methods from papers

Chosen by the user on 2026-12-25: everything below is part of 0.3.

Rules for every box:

- Before coding, download and read the paper. Record it in
  `design/0.3-papers.md`: title, link, and the equation or algorithm numbers used.
- Implement the method as the paper defines it. Where we cannot or do not follow
  it, write down the difference and the reason in the docs.
- Look for the authors' code. If there is some, read it and compare results.
  The algorithm stays our own code (see "Rules from 0.3 on"); check the licence
  before reusing anything.
- A test checks the paper's formula, an exact answer, or a number the paper
  reports.

### Quantum machine learning

- [x] Born machine (a model that creates new data).
- [x] Quantum autoencoder (compresses data).
- [x] Quantum reservoir computing (only the last step is trained).
- [x] Barren plateau and expressibility checks.
- [x] Tests of whether a classical computer can copy a quantum model
      (geometric difference and classical surrogates).

### Algorithms

- [x] Fermion-to-qubit mappings, molecule energies, UCCSD.
- [x] State preparation (uniform, GHZ, W, Dicke, any vector).
- [x] Linear systems: HHL and VQLS.
- [x] Energy levels from a subspace: Krylov, subspace expansion, QSCI, SQD.
- [x] Shor's algorithm and quantum arithmetic.
- [x] Quantum natural gradient and SPSA.
- [x] Circuit drawing (no paper: a display tool).

### Circuits, noise and hardware

- [x] Circuit cutting with shots, and wire cutting.
- [x] Write `unitary` and `amplitudes` to OpenQASM.
- [x] Fewer gates: three-CNOT two-qubit synthesis and stronger simplification.
- [x] Stabilizer (Clifford) simulator.
- [x] Matrix product state simulator.
- [x] More error mitigation: readout calibration, Pauli twirling, dynamical
      decoupling, probabilistic error cancellation, Clifford data regression.
- [x] Device tests: randomized benchmarking, cross-entropy benchmarking, quantum
      volume.
- [x] Error correction: repetition and surface codes with a decoder.

## 0.3 (continued): bring your own backend

Another installed package adds a backend; qcml never imports it or depends on
it. This also works for private packages. The same idea as the
`rde.backends` entry points of [RDE](https://github.com/albertnieto/rde).
Already true today: every algorithm in `qcml.algorithms` accepts your own
`Backend` object.

- [x] `register_backend`, and an entry point group `qcml.backends`, so that
      `get_backend("name")` finds installed backends. They load only when asked
      for, so a broken one does not affect the others; none can replace a
      built-in one.
- [x] A check that any backend can run on itself: the same numbers as PennyLane.
- [x] A backend can live in another package and announce itself. qcml's tests
      do not need it.

## 0.3 (continued): advanced noise simulation

Asked for by the user on 2026-12-26. Today one `NoiseModel` applies the same few
errors to every gate and qubit, and the exact simulation stops at 12 qubits.
The rules of "methods from papers" apply.

- [x] Any error you like: give a noise channel by its matrices (Kraus
      operators), and checks that it is a valid one.
- [x] Different errors for each qubit, each pair and each kind of gate.
- [x] Gates take time, so relaxation (T1, T2) also acts during gates and on
      qubits that wait.
- [x] Errors that affect neighbouring qubits (crosstalk), and qubits leaking to
      a third level.
- [x] Errors that are correlated in time (drift, slow noise).
- [x] Noise for more qubits: random trajectories (repeat a state-vector run
      with errors drawn at random) and noisy matrix product states.
- [x] Noise from the continuous-time equation of an open system (Lindblad),
      including for pulse schedules.
- [x] Noise models of real chips, read from their published calibration data.
- [x] Learn a noise model from measurements on a device.
- [x] A backend may simulate the noise itself (`Backend.apply_kraus`), so
      that fast backends can be used.

0.3 ends here (released as `v0.3.0`). What was planned for it and is not done is
below.

## After 0.3

Planned on 2026-12-26. The parts are done in this order, because each uses the
one before, and all of them are done end to end. Finishing them does **not** mean
releasing 1.0: then we audit and evaluate, and decide what comes next. The paper
in `paper/` is left as it is until then.

The rules of "Rules from 0.3 on" and "methods from papers" apply.

### 1. Every model and kernel runs on any backend

Today the quantum classifiers and the built-in quantum kernels call PennyLane
directly, so they cannot use another simulator or real hardware.

- [x] Quantum kernels go through the backend interface (`backend=`).
- [x] Quantum classifiers go through the backend interface, with gradients.
- [x] One benchmark tool: existing kernels and models run on any backend,
      without changing their results.

### 2. More simulators as backends

PennyLane and Qiskit are backends today. Each new one is an optional install and
must pass `check_backend`.

- [x] Cirq (Google).
- [x] QuTiP, the physics library; it also serves as a second opinion for the
      Lindblad and pulse simulations.
- [x] Qulacs (a fast simulator).

qcml's circuits use qubits only. Qudits (more than two levels) would change the
circuit description itself and are not planned yet.

### 3. Real quantum hardware

A device gives only measured counts, never the state, and answers after a wait.

- [x] A hardware kind of backend: send circuits as a job, with a number of shots,
      wait for it, read the counts; resume a job after a crash.
- [x] Rewrite circuits to a device's gates and qubit connections (at first with
      the provider's own compiler).
- [x] IBM devices, through `qiskit-ibm-runtime` (optional install).
- [x] A second provider, to prove the interface is not tied to IBM (for example
      Amazon Braket, which reaches several kinds of hardware).
- [x] Before sending: show circuits, shots and the estimated time, and stop at a
      limit set by the user, because device time costs money.
- [x] Error mitigation and the measured noise model of the device work with it.
- [x] Tests without an account (simulated devices).
- [ ] One run on a real device, recorded with its date and device. Needs an
      account of the user. Planned for version 2 of the paper: parts A to E of
      [design/v2-backlog.md](design/v2-backlog.md).

### 4. Features that other libraries have

Found by comparing the released packages of sQUlearn, Qiskit Machine Learning,
Qiboml and PennyLane with qcml on 2026-12-26.

- [x] Quantum regression (predict numbers): quantum neural network regressors,
      and ready quantum-kernel versions of SVR, kernel ridge and Gaussian
      processes. (sQUlearn)
- [x] Data encodings as objects that any model and kernel can take, with their
      derivatives. (sQUlearn, Qiskit)
- [x] Solve differential equations with quantum circuits and kernels. (sQUlearn)
- [x] Effective dimension of a quantum neural network: how much it can learn.
      (Qiskit Machine Learning)
- [x] Optimizers that save shots, such as QNSPSA and shot-adaptive ones; needed
      for hardware. (Qiskit, PennyLane, sQUlearn)
- [x] Chemistry for any molecule, not only hydrogen atoms: Hartree-Fock in a
      basis set, and qubit tapering. (PennyLane)
- [x] Frequencies a quantum model can express (Fourier spectrum). (PennyLane)
- [x] Lie algebra of an ansatz, which predicts barren plateaus. (PennyLane)

Not planned unless asked for: continuous-variable (light) and qutrit circuits,
tools for error-corrected computers, training of pulse shapes, and Keras or
TensorFlow layers (PyTorch layers exist).

### 5. A better and larger benchmark engine

Existing results must not change.

- [x] One file describes a whole experiment (datasets, models, settings,
      seeds), and running it again gives the same results.
- [x] Run on noisy simulators, with a limited number of shots and on hardware,
      and report how the scores change with the noise.
- [x] Report cost next to the score: time, memory, circuit runs, qubits and
      gates.
- [x] Smarter search of settings than trying every combination.
- [x] More datasets and tasks, including data that comes from quantum systems,
      and time series.
- [x] Spread one benchmark over several machines.
- [x] A results file with a fixed format, and a report with tables and plots.
- [x] Published reference results that anyone can check.

### 6. Audit and evaluation

- [x] Audit the whole library: correctness, names and arguments, docs, speed.
      Done: every documentation example runs (now tested), the API reference is
      complete, every model was checked against the scikit-learn rules, importing
      `qcml.bench` is about four times faster, and four bugs were fixed. Not done:
      a line-by-line review of the maths beyond what the tests compare. Left to
      decide for 1.0: a few arguments have unusual names (`n_iter` in the perceptrons).
- [x] Remove `qcml.simulator` (use `qcml.circuits` and `qcml.backends`).
- [x] Evaluate what is missing, and decide about 1.0 (2026-12-31: 1.0.0 is released with
      version 1 of the paper; what is missing is in the
      [roadmap to 2.0](design/qcml-2.0-roadmap.md)).
- [ ] Then polish, extend and improve the paper, including its comparison table.

## Speed: Rust for slow loops

Measured on 2026-12-30: which functions of qcml take the most time in its tests, without
the time inside other libraries.

- [x] Noise and mid-circuit measurement (`backends/density.py`).
- [x] The union-find decoder (`error_correction.py`).
- [x] The stabilizer simulator (`stabilizer.py`).
- [x] State vectors: a built-in simulator with gradients (`backends/builtin.py`), the
      default of every algorithm.
- [x] Random runs with noise (`trajectories.py`): the gates on a state vector run in Rust,
      2 to 2.6 times faster from 6 to 18 qubits, with the same samples for the same seed.
- [x] Matrix product states (`mps.py`): stay in Python. With a large bond most of the time
      (72 %) is the singular value decomposition, which is compiled already.
- [x] Noise with a third level (`leakage.py`): in Rust, with the Kraus matrices of a channel
      as one matrix. 6 qubits took 6 s and now take 0.5 s; 7 qubits 146 s and now 10 s.

### NumPy: needed everywhere, or can the whole flow be faster?

Measured on 2026-12-30 with the built-in simulator, 4 layers: how much of the time is
spent inside Rust. The rest is Python and NumPy, which prepare the arrays.

| qubits | one state | one gradient |
|---:|---:|---:|
| 4 | 3 % | 20 % |
| 8 | 7 % | 51 % |
| 12 | 47 % | 91 % |
| 16 | 96 % | 92 % |

So on small circuits, which most models and kernels use, the preparation costs more than
the simulation.

- [x] Measure the whole flow (2026-12-30, one processor, with `cProfile`, which makes the
      share of Python look larger than it is). Part of the time inside Rust: kernel matrix
      of 200 points 9 % (4 qubits) to 97 % (projected, 12 qubits); VQE 8 % (4 qubits) to
      81 % (12); `VanillaQNN` 38 % (4) to 72 % (8). NumPy: 2 to 20 %.
- [x] The random bits for the batches (`utils/random.py`) in Rust, and the number of
      parameters of a circuit counted once.
- [x] The tests that compare with JAX passed on 2026-12-30, on Linux and on an Intel Mac
      (JAX from conda-forge).
- [x] Times on a quiet Linux machine, one processor, after circuits are prepared once.
      Share of the time inside Rust for one state and one gradient: 4 qubits 11 and 15 %,
      8 qubits 31 and 44 %, 12 qubits 87 and 89 %, 16 qubits 99 and 98 %.
- [x] Prepare a circuit once and keep it (2026-12-30). It is kept in Python, with the
      `Circuit`: the cost was reading the gate list on every call, not building the Rust
      side. A state of 4 and 8 qubits takes 9 and 15 microseconds instead of 45 and 87.
      Circuits with an array in a gate (a start state, a matrix, a batch of values) are
      read each time, as before; most kernels are such circuits.
- [x] Move whole loops to Rust where the measurement says so. Kernel matrices: not moved,
      their time is in the state simulation (Rust) and in the product of the states
      (compiled BLAS). Training: moved (2026-12-30) for the five classifiers whose output
      is one word of Z letters (`rust/src/train.rs`): 1.1 to 4.6 times faster on one
      processor, 1.5 to 9.6 times on four, at 4 and 8 qubits, 200 steps of 100 points.
- [x] Training steps in Rust for the other circuit models, after measuring each
      (2026-12-31, four processors). Moved: `QuantumNeuralNetworkRegressor`, 2.3 to 4
      times faster. Not moved, at 4 and 8 features and 300 steps: the data-reuploading
      classifier (0.2 s, a third of it in Rust), the dressed circuit (0.2 to 0.5 s),
      `WeiNet` (0.1 s), `QuantumMetricLearner` (1.6 to 4.4 s, up to 58 % already in Rust)
      and `QuantumBoltzmannMachine`, whose time on 8 features is matrix decompositions in
      NumPy, not circuits.
- [x] Another library instead of NumPy: not tried. NumPy was 2 to 20 % of the flows
      measured, so it cannot make a whole flow clearly faster.
- [x] Decided (2026-12-30): NumPy stays for input, output and what remains in Python. Rust
      is used for loops over states and gates.

## JAX and PennyLane as optional installs

- [x] Circuits, noise, algorithms and encodings load and run without them.
- [x] Quantum kernels (`kernels/quantum_kernels.py`): the built-in simulator as the normal
      way. The values are the same up to rounding.
- [x] Kernels from your own circuit (`kernels/custom.py`) also take a `qcml.encoding.Encoding`,
      which needs no PennyLane. PennyLane functions work as before, and trainable circuits
      (`train_kernel_alignment`) still are PennyLane functions.
- [x] The random numbers of `jax.random` without JAX (`utils/random.py`), so that a model
      starts from the same values and draws the same batches.
- [x] The base for models that train a circuit (`models/quantum/_circuit_model.py`), used by
      `VanillaQNN`, `SeparableVariationalClassifier`, `IQPVariationalClassifier`,
      `CircuitCentricClassifier`, `TreeTensorClassifier`, `QuantumNeuralNetworkRegressor`
      `QuantumMetricLearner`, all data-reuploading and dressed models. Without a trained
      circuit: the Boltzmann machines, `WeiNet`, `AnsatzEmbeddingKernel` and
      `QuantumKitchenSinks`.
- [x] The published benchmark scores did not change (210 runs). The two convolutional
      networks and `KernelMLP` stay with JAX: they are neural networks written with Flax.
- [x] `QuantumKitchenSinks` draws its own random number for every measurement (it used
      one for all, because JAX had compiled it into the circuit). Its rows of the reference
      results are measured again.
- [x] Models that only use kernels, and the perceptrons.
- [x] `models/generative.py` (the restricted Boltzmann machine and `DeepEBM`) without JAX.
- [x] `pip install qcml` without JAX, Flax, Optax and PennyLane, which are extras now, with
      a clear message where they are needed (`qcml/_extras.py`).
- [ ] A compiled file for Macs with an Intel chip. JAX has none, which was the reason not
      to make one; it no longer matters. Costs one more machine in every CI run.

## Cross-architecture runs

The harness is `python -m qcml.bench.crossarch` (guide: "Cross-architecture benchmark").
Each machine adds `benchmarks/crossarch/<machine>/result.json`; the paper cites them.

- [x] Apple Silicon (M3 Pro, CPU and Metal through PyTorch).
- [ ] Intel macOS. JAX has no wheels for it (it is optional now, so the core install may
      work without it). A workaround to install JAX there was found: the agent working
      on an Intel Mac writes it down (install steps in the guide, and what the harness
      does without JAX: the `*.jax-*` and `quantum.kernel.zz` cases skip), then runs the
      harness and adds `benchmarks/crossarch/<machine>/result.json`.
- [ ] Linux x86-64, and Linux ARM if a machine is available.
- [ ] NVIDIA GPU (the `accel.*` cases with CUDA), and a JAX Metal plugin run on Apple.
- [ ] Merge all machines with `compare` and keep the comparison with the paper's data.
