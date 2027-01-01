# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Before 1.0, minor versions could contain breaking changes.

## [Unreleased]

### Added

- `qcml.instances`: seeded generators of optimization instances from twelve families
  (independent sets, number partitioning, market split, LABS, 3-XORSAT, Wishart,
  k-SAT, MaxCut, portfolio, Sherrington-Kirkpatrick, knapsack, travelling salesman),
  each recording what kind of evidence says it is hard or easy. Knapsack and the
  travelling salesman use extra qubits; the others one per variable.
- `qcml.hardness`: exact measures of one instance (optimal answers, local minima,
  time to solution of greedy search, annealing gap) and `hardest` to filter draws.
- A guide to both, and a "Research" section in the docs: how hard an instance is,
  and whether entangling gates help a trained circuit.
- `qoblib.load_portfolio`: portfolios from real stock prices.
- `qcml.hardness.simulated_annealing`, a classical baseline; `hardest` warns when
  its score says little.
- `qcml.mqlib.read_mqlib`: a reader for MQLib MaxCut and QUBO files.
- `qcml.qoblib`: readers for QOBLIB instances, and `load` for the small ones.

### Fixed

- The `waterfall` encoding repeats its block `layers` times; it ignored `layers`. Results
  with `layers=1` do not change.
- The GPU helpers adapted from GPUtil carry its MIT license notice and name it.
- `CircuitCentricClassifier` cites its own paper (arXiv:1804.00633, not 1804.03680) and
  says that its two-qubit gates are plain controlled-NOTs. Files adapted from
  qml-benchmarks name the upstream file, commit and differences.

## [1.0.0] - 2026-12-31

### Added

- The docstring of `qcml.circuits.amplitude_order` says how two orderings differ from the
  figure of their paper (they are its transpose); the numbers are unchanged.
- Method modules name the source they implement, with the paper's version or the
  repository's commit, and say where they differ or that the paper was not read.
- `python -m qcml.bench.crossarch`: a benchmark that runs the same fixed workloads
  (linear algebra, classical and quantum kernels, qcml's Rust simulator, GPU matrix
  products) on any machine and merges the results of several: speed factors against a
  baseline and a check that all machines compute the same numbers (exit status 1 if
  not). Every case runs in its own process with the thread limits in its environment, a
  time limit and a checkpoint (`--resume`); a result file records the machine (chip,
  Rosetta, cores, memory, power source, library versions, JAX and PyTorch devices) but no
  host name, user name or path. See the guide "Cross-architecture benchmark" and
  `design/cross-arch-harness.md`. The workflow `crossarch.yml` runs it on Linux (x86-64
  and ARM), macOS and Windows.
- `qcml.bench.machine.describe_machine`, `thread_environment`: the machine description
  and thread limits that the benchmark uses. The cross-architecture benchmark also
  records the load of the computer (`load_per_core`), warns when it was busy and can wait for an idle machine (`--wait-idle`); its
  `result.json` files are kept in `benchmarks/crossarch/<machine>/`, with the first run
  on an Apple M3 Pro.

- `get_backend("qcml")`: qcml's own simulator, written in Rust. It needs no other
  library and finds the gradients of all parameters in one pass backwards through the
  circuit.
- `Backend.apply_channels`: all gates and errors between two measurements in one call.
  A backend with its own code for noise can replace it, or `apply_kraus` as before.

### Changed

- qcml's simulator runs all phase gates of a layer (`rz`, `rzz`, `p`, `cp`, `crz`, `z`, `cz`) in
  one pass over the state, however many there are, and a layer of `h` gates as a fast
  Walsh-Hadamard transform. A fidelity kernel matrix of a data set with itself computes only
  half of its overlaps. Kernel matrices of 50 points with the ZZ and IQP feature maps are 1.6 to
  2.8 times faster on 4 and 8 qubits, 6 to 9 times on 12 and 10 to 14 times on 14 and 16 (one
  core). The numbers are the same up to rounding (3e-14).
- `fidelity_kernel`, `noisy_fidelity_kernel`, `shadow_kernel` and `projected_kernel` also
  take a `qcml.encoding.Encoding`, and then need neither PennyLane nor JAX. A PennyLane
  function works as before.
- The perceptrons take the number of passes as `max_iter`, as scikit-learn does. `n_iter`
  still works and warns that it is deprecated. The default numbers of passes, and so the
  results, are the same.
- **`QuantumKitchenSinks` draws its own random number for every measurement**, as one shot
  per episode does on a device. It used one number for all of them. Scores change, mostly
  down at the default 100 episodes (on the reference datasets by 0.06 to 0.34 in the mean);
  more episodes win some of it back. A point has the same features in any batch.
- **`pip install qcml` no longer installs JAX, Flax, Optax and PennyLane.** They are
  extras: `pip install "qcml[pennylane]"` for the PennyLane backend and for kernels and
  models from PennyLane circuits, `pip install "qcml[jax]"` for JAX arrays and the neural
  networks (`KernelMLPClassifier`, `ConvolutionalNeuralNetwork`).
  Everything else works without them, and an error names the extra where one is missing.
- The random bits for the training batches (`qcml.utils.random`) are made in Rust, and the
  number of parameters of a circuit is counted once. The numbers are the same.
- Noisy random runs on state vectors (`simulate_trajectories`) apply their gates in Rust and
  are 2 to 2.6 times faster. The same seed gives the same samples.
- Noise with leakage (`simulate_leakage`) runs in Rust: about 12 times faster on 6 qubits and
  15 times on 7. The numbers are the same up to rounding.
- qcml's simulator prepares a circuit once and keeps it, so that a later call only sends the
  new parameters. On small circuits `state` and `expectation` are 3 to 6 times faster.
- `VanillaQNN`, `SeparableVariationalClassifier`, `IQPVariationalClassifier`,
  `CircuitCentricClassifier` and `TreeTensorClassifier` make their training steps in Rust
  on qcml's simulator: 1.1 to 4.6 times faster on one processor and 1.5 to 9.6 times on
  four (4 and 8 qubits), with the same batches and results equal to rounding.
- `QuantumNeuralNetworkRegressor` trains in Rust in the same way: 2.3 to 4 times faster on
  four processors (2 to 12 qubits, batches of 32).
- Training is up to 14 % faster for models with many gates: a slow lookup of the trained
  parameters is gone.
- The default backend is `"qcml"` instead of `"pennylane"`, in `get_backend` and in every
  algorithm. The numbers are the same up to rounding. Inside `jax.jit` or `jax.grad`, ask
  for `get_backend("pennylane")`; the new default takes only numbers.
- Circuits, noise, algorithms and encodings no longer load JAX or PennyLane, except for
  the functions that take a JAX function from you (`CircuitODESolver`,
  `fisher_information`, `effective_dimension`) and `Encoding.apply`. Importing them no
  longer switches JAX to 64-bit numbers either.
- Quantum kernels run on qcml's own simulator and no longer load JAX or PennyLane. For
  NumPy data the result is a NumPy array instead of a JAX array, with the same numbers up
  to rounding. JAX arrays still go through JAX, also inside `jax.jit` and `jax.grad`, and
  `backend="pennylane"` or another `dev_type` still uses PennyLane.
- Models that only use kernels run without JAX and PennyLane: `IQPKernelClassifier`,
  `SeparableKernelClassifier`, `ProjectedQuantumKernel`, `QuantumSVR`, `QuantumKernelRidge`,
  `QuantumGaussianProcess`, `SVCCustom` and the perceptrons. `qcml.models` loads JAX only
  when you use a model that trains with it, so importing a kernel model takes 1.2 s
  instead of 3.8.
- All quantum models except the two convolutional networks, and `DeepEBM`, run without JAX
  and PennyLane:
  - `VanillaQNN`, `SeparableVariationalClassifier`, `IQPVariationalClassifier`,
    `CircuitCentricClassifier`, `TreeTensorClassifier`, `QuantumMetricLearner`,
    `QuantumNeuralNetworkRegressor` and all `DataReuploadingClassifier...` and
    `DressedQuantumCircuitClassifier...` train on qcml's own simulator. Training on 60
    points takes 0.1 to 1.2 s instead of 1 to 28.
  - `QuantumBoltzmannMachine` and `QuantumBoltzmannMachineSeparable` use NumPy: 10 to 80
    times faster.
  - `WeiNet` runs its circuits once for each image, not in every step, and
    `AnsatzEmbeddingKernel` once for each point, not for each pair: 40 to 400 times faster.
  - `DeepEBM` in `qcml.models.generative` uses NumPy: training is about 50 times faster
    and samples 7 to 20 times. A seed gives other random numbers than before.
  - `QuantumKitchenSinks` is 20 to 80 times faster and draws the same samples.

  The start, the batches and the scores of the quantum models are the same as before
  (except for `TreeTensorClassifier`, see "Fixed"). `backend="pennylane"`, another `dev_type` or
  `qnode_kwargs` still train with JAX. On a real device all predictions go out in one job,
  not one job per batch. The attribute `circuit` of such a model is now a qcml `Circuit`,
  and `chunked_forward` is gone.
- `KernelPerceptron` trains about 9 times faster, with the same result. It and
  `PerceptronCustom` return NumPy arrays instead of JAX arrays.
- Expectation values of many Pauli words come from one Rust call that copies nothing.
- The check that an added backend returns states of length 1 no longer copies them: 64
  states of 12 qubits take 6 ms instead of 14.
- The slowest loops of qcml are now written in Rust and installed ready to use. The
  results are the same. Circuits with noise or measurement run 10 to 90 times faster (10
  qubits: 0.11 s instead of 11 s), `error_correction.logical_error_rate` 12 to 27 times,
  and `stabilizer` 5 to 90 times.
- PyPI has one file for each system instead of one for all: Linux (x86-64, ARM), macOS
  (Apple chips) and Windows, the systems that JAX supports. Installing from the repository
  now needs [Rust](https://rustup.rs).

### Fixed

- `complex_matrix_to_string` writes `i`, not `I`, for a negative imaginary part (#85).
- `qcml.utils.visualization.from_array.cartesian_to_spherical` converts Cartesian to spherical
  coordinates, not the reverse, and leaves its input unchanged (#84).
- `GridSearchAnalysis.plot_dataset_evolution` draws the datasets in the order given; it sorted
  them by name, so `x_labels` named the wrong values (#83).
- `GridSearchAnalysis.plot_kernel_accuracy_range` draws each point above its kernel's name;
  from the second group on they were shifted (#82).
- `QuantumState.from_complex_numbers` refuses a number of amplitudes that is not a power of 2;
  3 amplitudes were called 1 qubit (#81).
- `QuantumState.from_string` accepts any number of qubits; it refused 3, 5, 6, 7 and others
  (#80).
- `QuantumState.draw_circle_notation` labels each basis state with one bit per qubit; 3 qubits
  got wrong labels, and from 5 qubits it ran out of memory (#79).
- `plot_decision_boundary` (and `plot_2d_dataset`) colours every class for any labels; with
  qcml's -1 and 1 one region stayed white (#93).
- `merge_csv_files(delete_merged_files=True)` no longer deletes its own output; a second call on
  the same folder lost every result (#94).
- The source distribution now holds `docs/`, `benchmarks/` and `tools/`, which its tests
  read; they failed without them (#75).
- The install tables no longer say that the `torch` extra has a simulator; it was removed in
  1.0.0 (#74).
- `qcml.data.mnist.generate_mnist` raises `ValueError` for an unknown `preprocessing`; it
  returned `None` (#73).
- The README, getting started and the guides on custom kernels, differential equations,
  encodings, kernels, models, quantum machine learning and speed say which extra their code
  needs (#47).
- `compute_gram_matrix` (and so `SVCCustom`) gave wrong values for a custom kernel written
  for single vectors when the number of samples equalled the number of features (#58).
- `molecule_integrals` says that its shells are Cartesian, so that energies with d functions,
  such as cc-pVDZ, match PySCF only with `cart=True` (#46).
- `GridSearch` runs two classifiers with the same name, such as two `functools.partial`: the
  second one gets `_2` in its name. Before, it was skipped as already done (#55).
- `HardwareBackend` says that it does not run circuits with `measure`, `reset`, `set`, `if`
  or `while`; the error told you to use the method you had just called (#54).
- `qcml.data.mnist` no longer needs keras, which `qcml[datasets]` does not install; it reads
  MNIST with torchvision, the same images in the same order (#52).
- `uv pip install "qcml[analysis]"` no longer fails while building an old numba (#53).
- `qcml.data.get_dataset` refuses a file with a header row or other text in the features;
  the header was read as a data sample (#56).
- `run_benchmark` and experiment files refuse an `ordered` or `cost` that is not `True` or
  `False`; the string `"false"` turned them on (#57).
- The classical kernels compute integer and boolean inputs in floating point. They did the
  arithmetic in the input type, so `uint8` data (pixels, counts) wrapped around and gave wrong
  values; `gaussian_kernel`, `laplacian_kernel` and `anova_kernel` raised `OverflowError` (#45).
- `qcml-benchmark` refuses `--datasets` together with `--csv-data`; `--datasets` was
  ignored without a message (#49).
- `qcml-benchmark --csv-data` refuses two files with the same name; only the last one was
  run, without a message (#48).
- `qcml.optim.icans` and `qcml.optim.circuit_fidelity` use the `"qcml"` backend by default,
  as everything else does; they still asked for PennyLane and failed on a plain install.
  The same seed gives other samples in `icans` than with PennyLane (#50).
- `pip install "qcml[nn]"` now installs PennyLane (and JAX), which `qcml.nn` imports; before,
  `import qcml.nn` failed after the documented install. A missing library now says which extra
  to install (#51).
- The scripts `qcml/data/generate_*.py` no longer write files when they are imported, and write to
  `--output` (default `datasets/`) and not to the current folder. The files are the same.
- Six folders of generated data (about 50 MB) are gone from the root of the repository.
  `tools/check_layout.py` refuses stray files in pre-commit and CI.
- `TreeTensorClassifier` compared each prediction with the labels of the whole batch
  instead of its own label, so it learned almost nothing. Scores of this model get
  better: from 0.57 to 0.80 in one test. No published score used it.

### Security

- The Rust libraries `pyo3` and `numpy` are now version 0.30. `pyo3` below 0.29 has two
  known problems, in functions that qcml does not call.

## [0.4.1] - 2026-12-30

### Added

- `Backend.weighted_gradient`: gradients of many weighted results at once, which is
  what training asks for. Every backend has it; one with its own gradients can
  replace it and then trains without the extra runs of the parameter-shift rule.
  `check_backend` tests it.
- `Backend.measured_values`: several results of a circuit side by side.

### Changed

- Quantum kernels on an added backend send all data points in one call instead of
  one call per point. The values are the same. Your own backend must accept a table
  of parameters in `state`, which `check_backend` has always tested.
- Small kernels on an added backend no longer go through JAX: 60 points on 4 qubits
  take half the time.
- `get_backend` searches the installed packages only the first time a name is used;
  every later kernel or model on that backend starts several milliseconds sooner.
- `QuantumMetricLearner` compiles one circuit for training instead of three: 5 steps
  on 5 qubits took 35 s and take 10 s now. The results are the same.
- Models that measure a projector on a bit string train on the fast path of backends.
  Before, `QuantumMetricLearner` on a backend needed minutes for a few steps.
- No warning about slow training for a backend that has its own gradients.

### Fixed

- `pip install "qcml[braket]"` works again next to NumPy 2.6. Amazon's simulator
  needs numba, and without a lower limit installers took a version from 2021 that
  cannot be built on a present Python. numba 0.61 or newer is asked for now.
- `run_benchmark(cost=True)`: the column `circuit_runs` counted a table of
  parameters as one circuit. Now each row counts, so trained models show higher
  (correct) numbers than before. Scores do not change.

## [0.4.0] - 2026-12-28

**Breaking changes** (details below):

- `qcml.simulator` is removed; use `qcml.circuits` and `qcml.backends`.
- The `realsv_*` kernels, the `RealSV*` models and `qcml.kernels.realsv_backend`
  are removed.
- `KernelMLPClassifier.fit` takes `X, y`, and its learned attributes are now
  `state_` and `model_`.

### Removed

- **Breaking:** `qcml.simulator`, deprecated since 0.2.1. Use `qcml.circuits.Circuit`
  with `qcml.backends.get_backend` instead:
  `QuantumCircuit(2).h(0).cnot(0, 1)` becomes
  `Circuit(2, [("h", (0,)), ("cx", (0, 1))])`, `sim.get_probabilities()` becomes
  `get_backend("pennylane").probabilities(circuit)`, and `sim.measure_all(num_shots=10)`
  becomes `.sample(circuit, shots=10)`, which returns bits and not state numbers.
- **Breaking:** everything specific to one external engine: the two
  `realsv_*` kernels, the `RealSV*` models, `qcml.kernels.realsv_backend` and
  its guide. Other engines plug in through `register_backend` or the
  `qcml.backends` entry point (#27).

### Fixed

- `sqd` raises `ValueError` for bad input. Integrals without the usual
  symmetries gave an energy below the true lowest one; NaN values gave NaN or an
  internal error; a negative `spin` was accepted (#41).
- Data generators raise `ValueError` for bad settings of the quantum datasets,
  and give up with a message instead of running forever when no draw can fit,
  for example with a very large `margin` (also `generate_ising_phases`) (#42).
- A backend of your own that returns a state of the wrong shape or not of
  length 1 raises `ValueError` instead of giving wrong numbers (#30).
- Bad input now raises `ValueError` instead of giving NaN, wrong numbers or an
  internal error: NaN, infinite, empty or mismatched kernel inputs, and kernel
  values that overflow; kernels also refuse arrays with more than two
  dimensions (#31); non-finite noise settings and Pauli coefficients,
  and a circuit size that is not a whole number (#32); wrong counts and noise
  levels in data generators (#33); wrong model settings such as `batch_size=0`
  or `learning_rate=-1`, checked when `fit` starts (#34).
- Models pass scikit-learn's estimator checks, with a short list of expected
  failures in `tests/models/test_sklearn_checks.py` (#36). `transform` checks its
  input and needs a fitted model; `__init__` stores only settings;
  `SVCCustom.predict_proba` exists only with `probability=True`; `SVCCustom` and
  `KernelPerceptron` have `n_iter_`, and `KernelPerceptron` says it takes two
  classes.

### Changed

- Training on a backend is several times faster: a model's circuit is recorded
  once and only its angles are computed again (`VanillaQNN` on Qulacs, 20 steps:
  42 s before, 8 to 12 s after, same results) (#28). It is still much slower than
  training without a backend.
- `KernelMLPClassifier.fit` takes `X, y` (was `X_train, y_train`); what it learns
  is in `state_` and `model_` (was `state` and `model`) (#36).
- The default of `qnode_kwargs` is `None`, meaning the same settings as before;
  the default of `output_channels` is the tuple `(32, 64)` (#36).
- Quantum kernel matrices are faster, with the same values up to rounding: when
  both data sets are the same, each point is simulated once instead of twice, and
  the Z and ZZ feature maps compute all their phases together (about 20 times
  faster at 16 qubits).
- Faster: quantum kernels with `backend="pennylane"` use the built-in path
  (about 30 times faster on small data), and gate matrices are cached, which
  made Qulacs about 1.5 to 2 times faster in a measurement (#28).

### Added

- `compare(..., margin=0.03)` tests whether two models are equal within a margin
  (`p_equivalent`), and `compare(..., resampled=0.25)` corrects the p-value when
  every seed splits the same real dataset again.
- Sample-based quantum diagonalization, SQD (`qcml.algorithms.sqd`): the lowest
  energy of a molecule from measured bit strings. It repairs results with the
  wrong number of electrons (`recover_configurations`).
- Six datasets from quantum papers: `cluster_phases`, `xxz_phases`, `ntangled`,
  `graph_connectivity`, `forrelation` and, for regression,
  `heisenberg_correlation`. With `shots`, the measured ones get the noise of a
  limited number of measurements. `concentratable_entanglement` measures how
  entangled a state is.
- `tools/speed.py` times every backend and math library, and a guide explains
  the results and why some choices are slow (#28).
- The benchmark trains one copy per class of any two-class estimator that sets
  `classifier_tags.multi_class = False`, and records the versions of packages
  that add a backend (#27).

## [0.3.2] - 2026-12-27

### Changed

- The quantum kernel classifiers' `predict_proba` is computed differently (see
  the fix below), so probabilities differ from 0.3.1.
- The saved reference scores (`benchmarks/`) were made again: 26 of 210 runs
  differ, all of them runs of the three quantum kernel classifiers.

### Fixed

- `IQPKernelClassifier`, `ProjectedQuantumKernel` and the other quantum kernel
  classifiers predicted mostly wrong labels on small data with scikit-learn
  1.9 or newer. `predict` is now the SVC's own decision again, and the most
  probable class is always the predicted one (#24).
- `backend="pennylane"` made trainable quantum models about 100 times slower.
  They now train as fast as without it; other backends warn that training is
  slow (#25).
- The benchmark works on very small datasets: halving falls back to the full
  grid, and neighbour counts larger than the data are left out (#23).
- Wrong input gives a clear error (#26): `get_dataset` raises
  `FileNotFoundError` instead of returning `(None, None)`; every data generator
  rejects `n_samples` below 1; `noise_model_from_properties`, the pulse shapes
  and `molecule_integrals` raise `ValueError` for values they cannot use.

## [0.3.1] - 2026-12-27

Fixes for problems found in 0.3.0 (issues #7 to #20).

### Added

- Published reference results (`benchmarks/`), checked by
  `tools/check_reference.py`.
- Results files have a numbered format; `qcml.bench.load_results` reads them and
  `write_report` (or `--report`) makes a report with tables and plots.
- Benchmarks spread over machines: `run_benchmark(shard=(n, count))`,
  `--shard`, and `qcml.bench.merge_results` / `--merge`.
- Datasets: `entanglement` (classification), `ising_energy`, and the time
  series `narma`, `mackey_glass` and `lorenz` (regression).
- `run_benchmark(ordered=True)` for data in time order: the test part is the
  latest one and cross-validation never learns from the future. Always used for
  the time series datasets.
- `run_benchmark(search="halving")` (and `--search halving`): successive
  halving instead of trying every combination on all the data. Every round
  keeps every class and at least 20 training samples per fold (#22).
- `run_benchmark(cost=True)` (and `--cost`) reports prediction time, memory,
  circuit runs, qubits, gates and shots next to the scores.
- Benchmarks under noise, limited shots or on hardware:
  `qcml.bench.compare_backends` and `noisy_backends`, and a `noise` table in
  experiment files.
- Experiment files: one TOML or JSON file describes a benchmark;
  `python -m qcml.bench --experiment file.toml` or `qcml.bench.run_experiment`.
- `qcml.algorithms.spectrum`: the frequencies a data re-uploading circuit can
  express, its Fourier coefficients, and the dimension of its dynamical Lie
  algebra.
- Chemistry for any small molecule: `qcml.algorithms.integrals.
  molecule_integrals` (Gaussian integrals, Hartree-Fock, active spaces; STO-3G
  built in, other basis sets with `qcml[chemistry]`) and
  `qcml.algorithms.tapering.taper`, which removes qubits without changing the
  energies.
- Optimizers that save shots: `minimize(method="qnspsa")` with
  `circuit_fidelity`, and `qcml.optim.icans`, which chooses the number of shots
  itself.
- `fisher_information` and `effective_dimension` in
  `qcml.algorithms.diagnostics`: how many parameters of a model matter.
- `qcml.algorithms.differential`: solve differential equations with a quantum
  kernel (`KernelODESolver`) or a trained circuit (`CircuitODESolver`, also
  second-order equations).
- `qcml.encoding`: data encodings as objects (`AngleEncoding`, `IQPEncoding`,
  `HardwareEfficientEncoding`, `ChebyshevEncoding`, or your own) that work as
  quantum kernels in every kernel model, with exact derivatives of states,
  expectation values and kernels. `QuantumNeuralNetworkRegressor` takes one as
  `encoding=`.
- Quantum regression: `QuantumKernelRidge`, `QuantumSVR`,
  `QuantumGaussianProcess` and `QuantumNeuralNetworkRegressor` in
  `qcml.models`, also by name in `run_benchmark(task="regression")`.
- `qcml.hardware`: run circuits, quantum kernels, quantum models and benchmarks
  on real quantum computers through IBM (`pip install "qcml[ibm]"`) or Amazon
  Braket (`qcml[braket]`), or on a `SimulatedDevice` without an account. It
  stops at a limit of shots before anything is sent, and can collect a job
  again after a crash. Not yet run on a real computer.
- Three more backends: `"cirq"`, `"qutip"` and `"qulacs"`, each an optional
  install (`pip install "qcml[cirq]"` and so on). The QuTiP library is also
  used in the tests to check the Lindblad and pulse simulations independently.
- `run_benchmark(backend=...)` and `python -m qcml.bench --backend` run every
  quantum model of a benchmark on one backend.
- Every quantum model takes `backend=`, to run its circuits on PennyLane,
  Qiskit or your own backend, with parameter-shift gradients. Without it
  nothing changes. `qcml.backends.pennylane_device.BackendDevice` is the
  PennyLane device that does this. `QuantumKitchenSinks` draws the same samples
  on every call with a backend too, so predictions repeat.
- Every built-in quantum kernel takes `backend=`, to run its circuit on
  PennyLane, Qiskit or your own backend. The circuits are in
  `qcml.kernels.feature_maps`. The default, and its values, are unchanged.
- All quantum models accept any labels (numbers or text) and more than two
  classes (one copy of the model per class), and can be saved with `pickle`
  (#12, #13).
- `KernelMLPClassifier` is a scikit-learn estimator with default settings,
  `predict_proba` and `score`; `num_classes` is taken from `y` (#17).
- `run_benchmark(seeds=3)` means the seeds 0, 1 and 2 (#18).

### Changed

- **Newer versions of the dependencies are required:** NumPy 2.4, SciPy 1.17,
  scikit-learn 1.9, pandas 2.3, JAX 0.10.2, Optax 0.2.9, Flax 0.12.8 and
  PennyLane 0.45.1. Older versions allowed before could not import
  `qcml.models` or failed to run it (#7). CI tests these oldest versions.
- **Every kernel returns the Gram matrix for two matrices**, so
  `SVC(kernel=rbf_kernel)` works (#10). Classical kernels used to compare the
  rows in pairs (`K[i] = k(X[i], Y[i])`); for that, now use
  `kernel(X[:, None, :], Y[:, None, :])[:, 0]`. Quantum kernels used to return
  only `k(X[0], Y[0])`, also for one vector against a matrix. A negative
  `gamma` is an error.
- **`KernelPerceptron` uses an RBF kernel by default** instead of
  `"precomputed"` (#16). If you pass a kernel matrix, set
  `kernel="precomputed"`; a training matrix that is not symmetric is rejected.
- `GridSearch` with `datasets=` skips a finished run only if the data and grid
  are the same, and says so. Result files made by 0.3.0 have no record of
  these: the run is done again and the old file is renamed to `.csv.old` (then
  `.old2`, ...), so no result is lost (#8).
- `import qcml.bench` is much faster: the kernel grids, which load PennyLane, are
  imported when first used.
- `best_params` is now written to results files as JSON instead of Python's
  printed form. Scores are unchanged; `load_results` reads both.
- `qcml.utils.model.train` accepts `model.max_vmap = None` (the whole batch at
  once).
- `mitigation.fold` puts barriers between the copies of the circuit, so that a
  hardware compiler cannot delete them. With a timed noise model, values from
  folded circuits (and from zero-noise extrapolation) can change slightly.

### Fixed

- Feature-map kernels reject vectors of different length, and amplitude
  embedding rejects an all-zero vector, instead of returning a number (#9).
- `backend="torch"` works with NumPy arrays and lists (#11).
- Models reject NaN and infinite data, accept lists, and raise `NotFittedError`
  before `fit`; so do `SVCCustom`, `KernelPerceptron` and
  `qcml.nn.ImageClassifier` (#14).
- Image and tree models say which feature counts they can use (#15).
- `KernelPerceptron` works with qcml kernels and any two labels, and
  cross-validation works with `kernel="precomputed"` (#16).
- `QuantumMetricLearner` gives the same predictions on every call. It used to
  compare with other training examples each time, so `predict` could change.
- The kernel layers of `KernelMLPClassifier` (`"k"`, `"ck"`) crashed and could
  never be trained. They now work, and a row's prediction does not depend on
  the other rows.
- The benchmark rejects impossible numbers, such as `--cv 1` or negative
  `--n-samples`, instead of printing a table of `nan` (#18).
- `compute_gram_matrix` accepts a `functools.partial` kernel.
- The benchmark command line reports wrong arguments and unreadable CSV files
  in one message; an empty grid is an error (#8, #18).
- `Circuit` rejects qubit numbers that are not integers and angles that are not
  finite numbers (#19).
- `qcml.utils.ipython` can be imported outside IPython, and the README lists all
  extras (#20).
- `compute_gram_matrix` shows a kernel's own error (such as "the features must
  be non-negative") instead of an internal JAX error.

## [0.3.0] - 2026-12-26

qcml is now the Quantum Computational Methods Library: circuits that run on
several backends, quantum algorithms, a much larger noise simulator and more
machine learning. It simulates only; running on quantum hardware is planned for
1.0.

### Added

- `rescale=False` for `IQPKernelClassifier`, `SeparableKernelClassifier`,
  `ProjectedQuantumKernel` and `AnsatzEmbeddingKernel`: use the features as they are
  instead of mapping them to -π/2 to π/2 first. The default is unchanged.
- Noise: your own error channels (`Channel`, `GateError`), errors per gate and
  per qubit, readout errors per qubit and direction, and gate durations, so that
  `t1` and `t2` also act during gates and while qubits wait.
- `qcml.trajectories`: noisy circuits on more qubits, with errors drawn at
  random, on state vectors or matrix product states.
- Crosstalk (`GateError(..., on=...)`) and leakage to a third level
  (`qcml.leakage`).
- Noise linked in time: `SlowNoise`, `one_over_f_noise` and drift between runs.
- The Lindblad equation: `lindblad_channel`, and `Schedule.density_matrix` for
  decay while pulses play.
- Noise models of real chips from their calibration files
  (`noise_model_from_properties`), and `NoiseModel(native=...)`.
- Learning the noise of a gate from measurements (`learn_gate_noise`).
- A backend can simulate noise with its own code (`Backend.apply_kraus`), and
  `check_backend` compares it.
- Your own backends: `register_backend`, entry points in the group
  `qcml.backends`, `available_backends` and `check_backend`.
- A quantum circuit Born machine, a model that creates new data
  (`qcml.algorithms.QuantumCircuitBornMachine`, after Liu and Wang, 2018).
- A quantum autoencoder, which compresses quantum states into fewer qubits
  (`qcml.algorithms.QuantumAutoencoder`, after Romero et al., 2017).
- Checks of a circuit before training: `expressibility`,
  `entangling_capability` and `gradient_variance` (barren plateaus).
- Classical copies of quantum models: `fourier_surrogate`,
  `FourierSurrogate` and `RandomFourierSurrogate`.
- Quantum reservoir computing for sequences
  (`qcml.algorithms.QuantumReservoir`, after Fujii and Nakajima, 2017).
- State preparation circuits: GHZ, W, Dicke, a uniform superposition of any
  number of states, and any vector (`qcml.algorithms`).
- Chemistry: Jordan-Wigner, parity and Bravyi-Kitaev mappings, molecular
  Hamiltonians, Hartree-Fock for hydrogen atoms (STO-3G) and the UCCSD
  ansatz (`qcml.algorithms`).
- Energy levels from a subspace: quantum Krylov, quantum subspace expansion
  and QSCI (`qcml.algorithms`).
- Quantum arithmetic (adders, modular multiplication) and Shor's algorithm
  (`qcml.algorithms`).
- Two optimizers: `natural_gradient` (with `qcml.algorithms.metric_tensor`)
  and `spsa`.
- `qcml.visualization.draw_circuit`: a circuit as a text picture.
- Linear systems: the HHL algorithm and the variational linear solver VQLS
  (`qcml.algorithms`).
- Example scripts for the new algorithms: `08_search_and_phase.py` and
  `09_matrix_methods.py`.
- `qcml.algorithms`: time evolution (`trotter_circuit`, `qdrift_circuit`),
  standard and iterative phase estimation, `qft`, Grover and amplitude
  amplification, and amplitude estimation.
- `qcml.algorithms`: block encoding (`block_encode`), qubitization, quantum
  singular value transformation (`qsp_phases`, `qsvt_circuit`), and continuous,
  coined and Szegedy quantum walks.
- `qcml.circuits.Circuit` and `Parameter`: describe a circuit without choosing a
  backend; `record` builds one from gate calls.
- `qcml.backends`: run a circuit with PennyLane (works with `jax.jit`, `vmap` and
  `grad`) or Qiskit (extra `qiskit`): state, probabilities, expectation values
  and samples.
- `from_openqasm3` and `to_openqasm3`, with our own reader, including `if`,
  `while`, `switch` and `reset` on measurement results.
- Mid-circuit measurement and reset in circuits, and simulation of noise
  (`qcml.noise.NoiseModel`) on every backend, up to 12 qubits.
- `shots` for expectation values, and `noise` and shots for VQE, QAOA and VQD.
  Pauli words that can be measured together are grouped (`qcml.measurement`).
- `qcml.shadows` (classical shadows and estimators), `qcml.mitigation`
  (zero-noise extrapolation, readout correction) and `qcml.tomography`.
- `qcml.qml`: another name for `qcml.kernels` and `qcml.models`.
- `qcml.algorithms`: VQE, QAOA and VQD, plus a `hardware_efficient` ansatz.
- ADAPT-VQE, SSVQE and variational real and imaginary time evolution.
- Preparing circuits for hardware: decomposition into `rz`, `ry`, `cx`, unitary
  synthesis, simplification, resource counts and circuit cutting.
- `qcml.error_correction`: repetition and surface codes with the union-find
  decoder.
- `qcml.device_tests`: randomized benchmarking, linear cross-entropy benchmarking
  and quantum volume.
- Error mitigation: readout calibration, Pauli twirling, dynamical decoupling,
  probabilistic error cancellation and Clifford data regression; two systematic
  errors in `NoiseModel` (`two_qubit_zz`, `detuning`).
- `qcml.mps`: matrix product state simulation, exact or with a bond limit.
- `qcml.stabilizer`: simulation of Clifford circuits on thousands of qubits.
- Wire cutting (`cut_wires`), and circuit cutting from random runs (`shots`).
- Two-qubit matrices become at most three CNOT gates, `simplify` cancels and
  merges across gates that commute, and `to_openqasm3` writes matrix gates.
- `delay`, `barrier` and `box`, decoherence during delays (`NoiseModel(t1, t2)`),
  and `qcml.pulse`: pulse schedules, their simulation and OpenQASM 3 `defcal`.
- `qcml.operators.PauliSum` and `qcml.problems` (spin models, MaxCut, QUBO,
  independent set).
- `qcml.optim.minimize`: gradient descent, Rotosolve and SciPy optimizers.
- `Backend.objective` and `Backend.gradient`: gradients on every backend.

### Changed

- `decompose` builds the `amplitudes` gate with far fewer gates.
- qcml now stands for "Quantum Computational Methods Library".
- The encodings and ansatze of `qcml.circuits` are imported when first used.
- `classical_shadows` moved to `qcml.shadows`; `qcml.kernels` still has it and it
  returns the same values.

### Fixed

- `AnsatzEmbeddingKernel` drew new random angles each time it computed a kernel, so
  training and prediction used different kernels, and training data with more than
  `max_vmap` pairs mixed several. The angles are now drawn once in `fit`. **Its
  predictions and scores change; repeat earlier results.** It now also works with one
  or two features.
- The documentation's examples page shows the example scripts again instead of
  the lines that include them.

## [0.2.1] - 2026-12-24

### Added

- `qcml.circuits`: encodings, ansatze, measurements and amplitude orderings by
  name.
- `qcml.nn` (extra `nn`): hybrid and pure quantum image networks, a scikit-learn
  style `ImageClassifier`, and a resumable `sweep`, to run the experiments of
  arXiv:2506.20355.
- `qcml.data.images.load_eurosat_rgb`: EuroSAT RGB from its class folders.
- Datasets: `generate_moons`, `generate_circles`, `generate_xor`, `generate_spirals`,
  `generate_checkerboard`, `generate_blobs`, `generate_gaussian_quantiles`,
  `generate_spin_blobs`, `generate_8blobs`, `generate_ising`, and `list_datasets`.
  `run_benchmark` accepts them by name (except Ising, which has no labels), and also
  `bars_and_stripes`.
- Real datasets: `load_iris`, `load_wine`, `load_breast_cancer`, `load_digits`
  (by name in `run_benchmark`), and `load_openml`, `load_fashion_mnist` (downloads).
- Regression datasets by name with `task="regression"`: `sine`, `linear`, `friedman1`
  to `friedman3`, `diabetes`.
- Datasets from quantum papers: `generate_adhoc` (Havlíček et al.),
  `generate_discrete_log` with `discrete_log_kernel` (Liu et al.), `engineered_labels`
  and `generate_engineered` (Huang et al.), and `generate_ising_phases`.
- Kernels: `rbf`, `gaussian` and `laplacian` take one `gamma` per feature; `matern`
  and `rational_quadratic` one `length_scale` per feature (all three backends).
- `sum_kernel` and `product_kernel` combine classical and quantum kernels;
  `median_gamma` chooses `gamma` from the data, also as `SVCCustom(gamma="median")`.
- Classical kernels (all three backends): `inverse_multiquadric_kernel`,
  `cauchy_kernel`, `exponential_chi2_kernel`, `arc_cosine_kernel`,
  `spectral_mixture_kernel`; also as names in `SVCCustom`.
- `NystromFeatures` (any kernel) and `RandomFourierFeatures` approximate kernels
  for large data sets.
- Quantum kernels: `pauli_feature_map_kernel`, `z_feature_map_kernel` and
  `zz_feature_map_kernel` (same circuits as Qiskit, checked in the tests) and
  `hardware_efficient_kernel`.
- `qcml.models.generative`: `RestrictedBoltzmannMachine` and `DeepEBM`,
  energy-based generative models from qml-benchmarks, and
  `qcml.metrics.maximum_mean_discrepancy` to score their samples. Unlike the
  original, sampling is seeded without reusing random keys, `fit` returns the
  model, and exact probabilities are computed directly.
- The benchmark accepts `LogisticRegression`, `KNeighborsClassifier`,
  `RandomForestClassifier` and `GradientBoostingClassifier` by name.
- `qcml.utils.model.train` accepts `convergence_interval=None` (run every step).
- `qiskit_fidelity_kernel`, `qiskit_projected_kernel` and `qiskit_states`: your
  own Qiskit circuit as a kernel (optional extra `qcml[qiskit]`).
- `covariant_kernel` (Glick et al.) and the `labeling_cosets` dataset made for
  it.
- The shadow kernel: `shadow_kernel`, `shadow_gram` and `classical_shadows`.
- Projected kernel: `paulis`, `subsystem` and `groups` settings choose what is
  measured.
- Simulated hardware: `sample_kernel` (finite shots), `depolarize_kernel` and
  `noisy_fidelity_kernel` (errors after every gate).
- A data `scale` setting on the quantum kernels that encode features as angles.
- `kernel_concentration`, and a `KernelConcentrationWarning` from the kernel
  models when the training kernel values are all nearly equal.
- Kernel models: `KernelRidgeCustom`, `SVRCustom`, `GaussianProcessCustom` (with
  standard deviations) and `MultipleKernelSVC`. `KernelRidge` in
  `run_benchmark(task="regression")` subtracts the target's mean first.
- `learn_kernel_weights` (multiple kernel learning by centred alignment),
  `check_gram`, `nearest_psd` and `center_gram`.
- `run_benchmark(feature_scaling=...)`, `n_workers`, `time_limit` and `n_train`, and
  `learning_curve`. Results files are now written in one step.
- `rank_models` (Friedman and Nemenyi tests across datasets), `holm`, a `p_holm`
  column in `compare`, and `--rank` on the command line.
- `run_benchmark(budget=n)` gives every model at most `n` settings to try; the new
  `n_settings` column shows how many were tried.
- `run_benchmark(task="regression")` for predicting numbers, and `outer_cv=k` for
  nested cross-validation (`--task` and `--outer-cv` on the command line).
- `run_benchmark` accepts datasets with more than two classes. Models that only handle
  two classes are trained one-vs-rest.
- `run_benchmark(results_path=...)` saves a run record (`<name>.meta.json`) with the
  settings and library versions. Continuing with changed settings is now an error.

### Changed

- `gaussian_kernel` now uses the `rbf_kernel` code (same formula). Results and default
  `gamma` values are unchanged.

### Fixed

- `generate_bars_and_stripes` swapped height and width, so it failed for images that
  are not square. Results for square images are unchanged.
- `to_markdown` marked the largest value as best also for metrics where lower is better
  (`log_loss`, `brier_score`).

### Deprecated

- `qcml.simulator` will be removed in 1.0. Importing it now shows a `FutureWarning`.

## [0.2.0] - 2026-12-23

This release makes qcml work with current versions of PennyLane, JAX and
scikit-learn, fixes several bugs that produced wrong numbers, and adds a test
suite, CI and contributor documentation.

> **Results change.** Some fixes below change the values returned by kernels
> and models. Benchmark numbers produced with 0.1.x for the RBF kernel, the
> quantum fidelity kernels, the projected quantum kernel and the models
> `WeiNet`, `QuantumBoltzmannMachine`, `QuantumMetricLearner`,
> `DataReuploadingClassifier` (and its variants), `QuanvolutionalNeuralNetwork`,
> `PerceptronCustom`, `KernelMLPClassifier` and `SVCCustom` are not comparable
> with 0.2.0.

### Fixed — wrong results

- Almost all models declared `(BaseEstimator, ClassifierMixin)`. Since scikit-learn
  1.6 the mixin must come first, otherwise `is_classifier(model)` is `False`. Then
  `GridSearchCV(cv=k)` and `cross_val_score` split the data **without stratification**
  (for `SVC` they were stratified), and scorers such as `roc_auc` refused the model.
  All models now have `ClassifierMixin` first. Results that you got with
  scikit-learn's cross-validation on these models can change slightly.
- `qcml.utils.visualization.bloch.compute_bloch_vector` returned the wrong sign for
  the Y coordinate (`|+i>` came out as `-Y`). Importing the module also drew plots
  at once; the plots now run only from `__main__` or when you call the functions.
- `GridSearchAnalysis` and the Bloch helpers no longer import matplotlib, seaborn or
  qutip when the module is imported; they are needed only when a plot is drawn.
- `plot_2d_dataset` read the training CSV twice and never used the test CSV.
- `CircleNotation` crashed with its own default `omit_line=False`.
- `hyperparameter_settings` named models that do not exist in qcml
  (`ClassicalFourierMPS`, `ParallelGradients`, `SVClinear`) and a wrong parameter
  (`encoding_layers` of `AnsatzEmbeddingKernel`, now `repeats`). Removed or renamed.
- `rbf_kernel` returned a vector instead of a scalar for two input vectors
  (on every backend), so Gram matrices built from it, including the RBF
  entries of the default benchmark grids, were wrong. It now matches
  `sklearn.metrics.pairwise.rbf_kernel`, with `gamma=None` meaning
  `1 / n_features`.
- The fidelity kernels `iqp_embedding_kernel`, `angle_embedding_kernel` and
  `amplitude_embedding_kernel` returned the expectation value of Pauli-Z on
  the first qubit, which can be negative and is not a valid kernel. They now
  return the state overlap `|<phi(y)|phi(x)>|^2`.
- `projected_quantum_kernel` drew new random rotation angles on every call,
  so each entry of a Gram matrix used a different circuit and the matrix was
  not symmetric. The initial states now come from a `seed` argument
  (default `42`).
- `ProjectedQuantumKernel` (model) computed the bandwidth `gamma` from the
  variance of the data passed to `predict`, not from the training data. The
  prediction for a point therefore depended on which other points were
  predicted with it (also present upstream). `gamma` is now computed once in
  `fit` and stored in `gamma_`.
- The projected quantum kernel now follows Huang et al. (2021) exactly, in the
  function and in the model:
  - the initial single-qubit states are Haar random, as in the paper (before,
    the three rotation angles were drawn uniformly, which is not uniform on
    the Bloch sphere);
  - the evolution time matches Eq. (L4): PennyLane's `IsingXX(phi)` is
    `exp(-i phi/2 XX)`, so the angles were half of the paper's
    `exp(-i t/T x_j XX)`. With the default `t=1/3` the total time is now
    `n_features/3`, as in the paper;
  - the standalone kernel uses one bandwidth for the whole Gram matrix. The
    default is the paper's `1 / (n_features * Var[features])`, computed from
    the reference set `X2`. Before, it was recomputed for every pair of points,
    which does not give a valid kernel. The pairwise form
    `projected_quantum_kernel(x1, x2, ...)` now needs an explicit `gamma`.
- `WeiNet` used only three of the nine operators `Q_k` of Wei et al. (2021),
  Eqs. 9-10. First, all nine circuits used the same `(nu, mu)` because of a
  late-binding closure in a loop. Second, each `Q_k` was built as
  `S(a) (x) S(a)` (the same shift of rows and columns) instead of
  `S(a) (x) S(b)` for all nine pairs `(a, b)`. Both bugs are also present
  upstream. An unknown `filter_name` now raises `ValueError`, and the docstring
  says that the filter does not change the model (its values cancel out of
  `Q_k`).
- `QuantumBoltzmannMachine`: every `Z_j Z_k` term of the Hamiltonian
  (Bowles et al. 2024, Eq. C8) used the same parameters, because a counter was
  not increased; each pair now has its own. The `"product"` observable crashed
  when not all qubits were visible; it now acts on the visible qubits only.
- `QuantumMetricLearner`: the cost `1 - D_hs` of Lloyd et al. (2020) needs the
  overlaps between *different* points of the same class. The code paired each
  point with itself, so those terms were always 1 and only the between-class
  term was trained. Pairs are now drawn independently and at random. Also,
  `fit` no longer changes `batch_size` and `predict_proba` no longer changes
  `n_examples_predict` (scikit-learn rule: only `fit` sets attributes ending
  in `_`).
- `DataReuploadingClassifier` (and variants): each layer applied two
  rotations, `Rot(w * x)` then `Rot(theta)`, instead of the single rotation
  `Rot(theta + w * x)` of Pérez-Salinas et al. (2020), Eq. 5, and Bowles et al.
  (2024), Eq. C1. The final layer already used the single rotation.
- `DataReuploadingClassifierNoCost` minimised the mean of a sum of
  expectation values, which did not match its prediction. It now minimises the
  binary cross entropy of the probability that `predict_proba` returns.
- `QuanvolutionalNeuralNetwork`: all random filters used the same gate layout
  (PennyLane's `RandomLayers` defaults to `seed=42`), so they only differed in
  their angles. Each filter now gets its own layout, drawn from `random_state`.
- `CircuitCentricClassifier` and `TreeTensorClassifier`: `predict_proba` could
  return values below 0 or above 1 (the circuit output plus a bias can leave
  `[-1, 1]`). It is now clipped; predicted labels do not change.
- Classical kernels now reduce over the last axis, so batched inputs
  broadcast correctly. This fixes the kernel layers of `KernelMLPClassifier`,
  which collapsed a whole batch into one number.
- `KernelMLPClassifier`: the `"k"` layer specification never reached
  `KernelMappingLayer`.
- `KernelMLPClassifier` one-hot encoded the labels as they were, so with the
  labels `-1` and `1` used across qcml, class `-1` got an all-zero target and
  was never learned; `predict` also returned class positions (`0`, `1`)
  instead of the labels, so `GridSearch` scored it against the wrong values.
  It now accepts any labels, stores them in `classes_` and returns them.
- `SVCCustom` ignored `gamma`, `degree` and `coef0`: they went to
  scikit-learn's `SVC`, which did not use them with a custom kernel, so the
  qcml kernel always ran with its defaults. The `SVCCustom` grid in
  `qcml.bench.qml_benchmarking.hyperparameter_settings` searched over `gamma`
  with no effect. These settings now reach the kernel (with scikit-learn's
  meaning of `gamma="scale"` and `"auto"`), so `SVCCustom(kernel="rbf")`
  matches `sklearn.svm.SVC(kernel="rbf")` exactly (tested). **Breaking:** other
  kernel parameters now go in `kernel_params={...}` instead of extra keyword
  arguments, so that `clone` and `get_params` work.

- With a fixed `random_state`, fitting a quantum model a second time gave a
  different model: the random number generator was created in `__init__`, so
  each `fit` continued its sequence. It is now created at the start of every
  `fit` (as `rng_`), so `fit` is reproducible. This affected 20 models.
- `PerceptronCustom` mapped the labels `-1` and `1` both to `+1`, so it learned
  nothing with the label convention used everywhere else in qcml. It now
  accepts any two labels and returns them from `predict`.

### Fixed — crashes and broken features

- `qcml.utils.states`: the product-state helpers (`ket_0n`, `ket_1n`, `ket_plus_n`, ...)
  only worked for 2 qubits because of `np.kron(*list)`. They now work for any n.
- `is_matrix_unitary` no longer inverts the matrix; it checks `M M† = I`.
- `qcml.utils.dimensional`: `umap` is imported only when used, and rows of zeros no
  longer produce NaN on the sphere.
- `min_max_scale` no longer divides by zero for constant columns.
- `Timer` uses `time.perf_counter`.
- `csv_to_dict` reads values with `ast.literal_eval` (so `1e-05`, `True` and tuples
  work). `save_results_to_csv` now writes callables as their names and NumPy values as
  plain Python numbers, so saved CSV files can be read back.
- `GridSearchAnalysis` reads these files again, logs instead of printing, and its
  labels are in English.

- `qcml.models.SVC()` defaulted to `kernel="precomputed"`, so fitting it on
  ordinary data raised "Precomputed matrix must be a square matrix". It now
  defaults to `"rbf"` like scikit-learn (and the code comment already said).
  `kernel="precomputed"` still works when passed explicitly.
- The command-line scripts in `qcml.scripts.qml_benchmarking` imported
  `qml_benchmarks.models` or `qic.models`, packages that do not exist here, so
  they could not find any model. They use `qcml.models` now, honour
  `--n-jobs`, no longer change the root logger or seed NumPy when imported, and
  only import matplotlib when plotting.
- `compute_gram_matrix` (and so `kernel_transform` and the kernel feature-map
  grids) crashed with the classical kernels of `qcml.kernels` on their default
  NumPy backend, because it always used `jax.vmap`. It now calls the kernel on
  blocks of pairs by broadcasting, which works on NumPy, JAX and PyTorch, and
  only falls back to `jax.vmap` for kernels written for single vectors.
- `GridSearch` did not skip finished work when `experiment_name` was set: it
  looked for a result file with the dataset's name but wrote it with the
  experiment's name, so an interrupted run started again from the beginning.
- `GridSearch` passed a dataset's `parameters` dict to `get_dataset`, which
  joined the dict's *keys* into the file name instead of its values, so
  datasets with parameters were not found.
- `n_jobs` was accepted by `GridSearch` but ignored. It now runs combinations
  in parallel with joblib. The default is now `1` (sequential), which is what
  every run did before.
- The dataset generators raise `ValueError` with an explanation instead of
  failing an `assert` (odd `n_samples` for the hidden manifold, too few points
  for hyperplanes or for a large margin). `generate_linearly_separable` returns
  NumPy arrays instead of Python lists.
- All quantum models and quantum kernels crashed on current PennyLane: the
  `default.qubit.jax` device and `qml.broadcast` were removed. They now use
  `default.qubit` and `qcml.utils.circuits.broadcast`.
- `IQPKernelClassifier`, `ProjectedQuantumKernel`, `SeparableKernelClassifier`
  and `AnsatzEmbeddingKernel` could not be fitted (they used an undefined
  `self.svm` or called methods on `None`).
- `QuantumKitchenSinks` failed on scikit-learn ≥ 1.8 and shared one
  `LogisticRegression` instance between all models; each fit now trains its
  own copy (`linear_model_`).
- The simulator's T gate and CNOT gate raised errors.
- `load_checkpoint` and `delete_checkpoints` never found the files written by
  `save_checkpoint`.
- `GridSearch` saved the results of every dataset under the first dataset's
  name, `return_best=True` only looked at the last classifier, and
  `run(X=..., y=...)` failed unless `split_ratio` was set (it now defaults to
  `"80/20"`).
- `MLPClassifierCustom` could not be constructed.
- `SVCCustom` could not be cloned by scikit-learn, and computed Gram matrices
  with a slow Python double loop.
- Imports that failed on current JAX (`jax.lib.xla_bridge`), broken relative
  imports in `qcml.visualization`, and an import of the old package name `qic`.
- `KernelPerceptron.fit` and `PerceptronCustom.fit` returned `None` instead
  of the model, and `KernelPerceptron.predict_proba` failed on NumPy input
  with a precomputed kernel.
- Command-line scripts: `--clean False` was read as `True`, and list options
  were split into single characters.

### Changed

- `SVCCustom` uses `kernel.gram_matrix` when the kernel has one, so quantum kernels
  (also your own) are simulated once per data point instead of once per pair.

- **Python 3.11 or newer is required.** Dependencies are declared in
  `pyproject.toml`; optional features are extras: `torch`, `viz`, `bloch`,
  `datasets`, `analysis`, `gpu`, `logging` and `all`.
- JAX is limited to `< 0.11` until PennyLane supports it.
- PyTorch is optional. Kernel backends are imported only when used, and an
  unknown `backend` now raises `ValueError` instead of silently using NumPy.
- The simulator was rewritten: NumPy is the default backend (JAX and PyTorch
  are optional), gates are applied by tensor contraction (memory `2^n` instead
  of `4^n`), and `CZ`, `SWAP` and custom unitaries were added. Circuit methods
  return the circuit so calls can be chained. `set_backend` raises
  `ValueError` for unknown backends.
- Models emit `ConvergenceWarning` and keep their trained parameters when the
  loss has not converged, like scikit-learn, instead of raising an exception.
- Invalid labels raise `ValueError` instead of failing an `assert`.
- Importing qcml no longer configures the root logger or prints debug output.
- `kernel_transform` accepts `random_state` for reproducible centres.
- Kernel models get `predict_proba` from `CalibratedClassifierCV` on
  scikit-learn ≥ 1.9, where `SVC(probability=True)` is deprecated.
- Quantum kernel functions no longer take `jit` and `qnode_kwargs`: the
  simulations are always compiled, once per set of hyperparameters. The
  separable, angle and amplitude kernels no longer take `dev_type`, because
  their overlaps are computed directly from the product or amplitude states.
  Their docstrings now state the maths and the paper each kernel comes from.
- The `jit`, `max_vmap` and `qnode_kwargs` arguments of the three kernel
  models are accepted but no longer used.
- `qcml.utils.model.train` accepts `batch_size` and `batch_fn`, so a model can
  draw its own batches. It no longer requires a model to change its own
  `batch_size`.
- `help()` and the API docs of the quantum models showed scikit-learn's
  "Base class for all estimators" text: the description was in `__init__`.
  It is now the class docstring, and the ablation variants
  (`...Separable`, `...OnlyNN`, `...NoScaling`, `...NoTrainableEmbedding`)
  describe what they change.
- `VanillaQNN`: the docstring now describes the circuit it builds (angle
  embedding with `RX` and a ring of `CNOT`s), not an IQP embedding.

### Added

- `qcml.metrics.compute_metrics`: 19 metrics for any classifier (accuracy, balanced
  accuracy, precision, recall, specificity, F1 variants, Jaccard, Matthews correlation,
  Cohen's kappa, ROC AUC, average precision, log loss, Brier score, ...), `NaN` when a
  model cannot give one. `run_benchmark`, `GridSearch(metrics=...)` and
  `ModelEvaluator(metrics=...)` accept the names. The three metrics they always
  reported (accuracy, weighted F1, weighted precision) are unchanged.
- `qcml.kernels.custom`: `fidelity_kernel`, `projected_kernel`, `pauli_observables` and
  `train_kernel_alignment` build quantum kernels from **your own** circuit (embedding,
  trainable ansatz, qubits) and your own measurements, with the fast `gram_matrix` path.
  With the circuits of the built-in IQP kernels they give the same numbers. New guides
  "Your own quantum kernel" and "Metrics", and example 07.
- `tools/benchmark_study.py` and a "Results" page: 5 kernel models on 4 datasets with 20
  seeds, with paired tests against the RBF SVM.
- realsv backend (simulator by the same author, `albertnieto/real-sv-`): `realsv_fidelity_kernel` and
  `realsv_projected_kernel`, and the models `RealSVFidelityKernelClassifier`,
  `RealSVProjectedKernelClassifier`, `RealSVVariationalClassifier`, `RealSVReuploadingClassifier`,
  `RealSVAlignedKernelClassifier`, `RealSVKernelPerceptron` and `RealSVQuantumKitchenSinks` in `qcml.models` (also in
  `run_benchmark`). They are thin wrappers: the code lives in `realsv.qml`. realsv is optional, not a
  dependency and not publicly available yet; without it these names raise an `ImportError`
  that says so. The kernels agree
  with the PennyLane kernels to 1e-10. See the guide "The realsv backend".
- The benchmark study (`tools/benchmark_study.py`, Results page) also compares Matern and rational
  quadratic SVMs and, with `--realsv`, four trainable realsv models.
- `matern_kernel` (`length_scale`, `nu` = 0.5, 1.5 or 2.5), `rational_quadratic_kernel`
  and `periodic_kernel` in NumPy, JAX and PyTorch, also available as `kernel="matern"`,
  `"rational_quadratic"` and `"periodic"` in `SVCCustom`. Tested against
  `sklearn.gaussian_process.kernels`; gradients stay finite at zero distance.
- `cosine_kernel` (NumPy, JAX and PyTorch; also `kernel="cosine"` in `SVCCustom`), tested
  against scikit-learn.
- `qcml.kernels.analysis` (also in `qcml.kernels`): `kernel_target_alignment`,
  `model_complexity`, `geometric_difference`, `effective_dimension` and `normalize_trace`
  from Huang et al. (2021) and Cristianini et al. (2001), with a guide and example 06.
- `qcml.bench.run_benchmark` and `summarize`, and a command line `python -m qcml.bench`
  (also `qcml-benchmark`): compare many models on many datasets and seeds, with
  cross-validation on the training part only, and a mean ± std table. New guide:
  "Compare models in one command". It can resume from a CSV file, use your own data
  (arrays, a function or `--csv-data`), compare two models with a paired Wilcoxon test
  (`compare`) and print a markdown table (`to_markdown`). Extra metrics
  (`metrics=("balanced_accuracy", "f1", "roc_auc")` or `--metrics`) are reported as
  `test_<name>` columns. A seed for which a dataset
  cannot be generated is reported as a failed run instead of stopping the benchmark.
- **Documentation site** (MkDocs Material, built in CI and published to GitHub
  Pages on release tags): getting started, a step-by-step tutorial on a fair
  quantum-vs-classical benchmark, guides to kernels, models, benchmarking,
  datasets, the simulator, reproducibility and troubleshooting, and an API
  reference generated from the docstrings.
- `examples/`: five runnable scripts (quantum kernels with an SVM, a
  cross-validated comparison, a variational model, the simulator, kernel
  feature maps). The test suite runs them.
- **Fair model selection in `GridSearch`**: with `cv=k`, every combination is
  scored by stratified k-fold cross-validation on the training data only; the
  best combination of each classifier is then refit and scored once on the
  held-out data. The held-out scores are in `GridSearch.summary_` and
  `summary_frame()`. Without `cv`, the reported best score is the validation
  score that was used for selection, which is optimistic; the docs now say so.
- `ModelEvaluator.cross_validate`, with mean and standard deviation of each
  metric and the per-fold accuracies.
- `GridSearch` accepts one hyperparameter grid per classifier
  (`param_grid={SVC: {...}, IQPKernelClassifier: {...}}`), datasets in memory
  (`datasets=[{"name": "moons", "X": X, "y": y}]`) and `random_state` for the
  train/validation split and the folds (default `42`, as before).
- Every dataset generator takes `random_state`. Without it, NumPy's global
  random state is used, so `np.random.seed(...)` gives the same data as in
  qcml 0.1.
- Every quantum kernel has a `gram_matrix(X1, X2, **params)` attribute that
  simulates each data point once (`n1 + n2` simulations instead of `n1 * n2`
  overlap circuits) and builds the matrix from the states. It gives the same
  values as the overlap circuit (tested to `1e-12`).
  `qcml.utils.kernel.compute_gram_matrix` uses it automatically, and so do
  `IQPKernelClassifier`, `SeparableKernelClassifier` and
  `ProjectedQuantumKernel`. On 150 training points, fit plus predict went from
  12 s to 1.6 s for `IQPKernelClassifier` and from 440 s to 0.8 s for
  `SeparableKernelClassifier`.
- `iqp_embedding_kernel(feature_map="havlicek")` and
  `IQPKernelClassifier(feature_map="havlicek")`: the exact feature map of
  Havlíček et al. (2019), with `(pi - x_i)(pi - x_j)` two-qubit terms. The
  default (`"pennylane"`) is unchanged.
- `qcml.kernels.projected_quantum_features` and
  `qcml.kernels.default_projected_gamma`.
- `qcml.__version__`.
- A test suite that checks kernel values against scikit-learn, kernel
  validity (symmetry, positive semi-definiteness), the simulator against
  PennyLane, the benchmark engine, and fits every model.
- GitHub Actions CI (lint, tests on Python 3.11–3.13, PyTorch backend, model
  tests, package build) and a tag-based release workflow with PyPI trusted
  publishing.
- `AGENTS.md` for AI coding agents, a rewritten `CONTRIBUTING.md`,
  `CODE_OF_CONDUCT.md`, `SECURITY.md`, issue and pull-request templates,
  pre-commit hooks and a `Makefile`.

### Removed

- Unfinished simulator drafts (`graph_circuit`, `layer_circuit`, `layers`,
  `functional_circuit`, `functional_gates`) and the duplicate
  `qcml.kernels.classical.jax.classical_kernels` module.
- Developer scripts moved out of the package into `tools/`.
- `requirements.txt` and `tox.ini` (replaced by `pyproject.toml`).
- The unused Gram-matrix helpers in `qcml.utils.kernel`
  (`jitted_gram_matrix_batched`, `jitted_gram_matrix`,
  `compute_kernel_parallel`, `batched_gram_matrix` and `gram_matrix`). Use
  `compute_gram_matrix`.

## [0.1.2.2] - 2024

Last release of the 0.1 series on PyPI.

[Unreleased]: https://github.com/albertnieto/qcml/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/albertnieto/qcml/compare/v0.4.1...v1.0.0
[0.4.1]: https://github.com/albertnieto/qcml/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/albertnieto/qcml/compare/v0.3.2...v0.4.0
[0.3.2]: https://github.com/albertnieto/qcml/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/albertnieto/qcml/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/albertnieto/qcml/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/albertnieto/qcml/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/albertnieto/qcml/compare/v.0.1.0-alpha...HEAD
