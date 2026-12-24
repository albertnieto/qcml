# Backlog

Planned work, done one item at a time, top to bottom. Tick a box only when the
change has tests, docs and a `CHANGELOG.md` line, and CI is green. See `AGENTS.md`
for the rules every change follows.

## 0.2.1

### 1. Cleanup

- [x] `qcml.simulator`: warn that it will be removed in 0.3 (point to PennyLane
      until realsv is public); stop adding features to it.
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

- [ ] Remove `qcml.simulator`. Do this only after realsv is public, so users have
      a replacement.
