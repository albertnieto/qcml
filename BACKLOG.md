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
- [ ] Feature scaling as a setting to tune (very important for quantum models).
- [ ] Time limit per run; run in parallel; resume safely after a crash.
- [ ] Learning curves (score against number of training samples).

### 3. Datasets

Every generator takes a seed and has a test and a docs entry.

- [ ] One registry that lists all datasets with their size, classes and source.
- [ ] From Xanadu's qml-benchmarks: spin blobs, 8 blobs, Ising.
- [ ] Classical synthetic: moons, circles, XOR, spirals, checkerboard, Gaussian
      blobs and quantiles.
- [ ] Small real datasets (scikit-learn: iris, wine, breast cancer, digits).
- [ ] Larger real datasets through an optional loader (OpenML, Fashion-MNIST).
- [ ] Regression datasets.
- [ ] Quantum-designed: ad hoc data (Havlicek et al. 2019), data engineered with
      the geometric difference (Huang et al. 2021), discrete logarithm (Liu et
      al. 2021), quantum phases of matter.

### 4. Classical kernels

Every kernel works on NumPy, JAX and PyTorch (`AGENTS.md`, rule 2).

- [ ] One value of `gamma` per feature (ARD).
- [ ] Add and multiply kernels together.
- [ ] More kernels: inverse multiquadric, Cauchy, exponential chi-squared,
      arc-cosine, spectral mixture.
- [ ] Choose `gamma` from the data (median heuristic).
- [ ] Faster approximations for large data: Nystrom, random Fourier features.
- [ ] Kernel ridge regression, support vector regression, Gaussian processes.
- [ ] Learn a weighted mix of kernels (multiple kernel learning).
- [ ] Check and repair kernel matrices (centring, positive semi-definiteness).

### 5. Quantum kernels

- [ ] More feature maps: Z, ZZ, Pauli, hardware-efficient.
- [ ] Data scale ("bandwidth") as a normal setting of every quantum kernel.
- [ ] Projected kernels with different measurements and qubit groups.
- [ ] Covariant kernels (Glick et al.).
- [ ] Kernel from classical shadows (Huang et al. 2020; used in an openQARP
      example).
- [ ] Simulated measurement shots and hardware noise.
- [ ] Warn when kernel values become almost all equal (exponential concentration).

### 6. Other libraries

All optional installs, never required.

- [ ] Qiskit: kernels and feature maps, tested to match PennyLane.
- [ ] Look at openQARP (Apache 2.0, Fujitsu) as an optional simulator backend.

### 7. Models

- [ ] Energy-based models from qml-benchmarks (restricted Boltzmann machine,
      deep EBM).
- [ ] Compare our models with Xanadu's repository file by file for later fixes.
- [ ] More classical baselines (random forest, gradient boosting, logistic
      regression, k-nearest neighbours), so quantum models face strong opponents.

## 0.3

- [ ] Remove `qcml.simulator`. Do this only after realsv is public, so users have
      a replacement.
