# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
While the version is below 1.0, minor versions may contain breaking changes.

## [Unreleased]

## [0.2.0] - unreleased

This release makes qcml work with current versions of PennyLane, JAX and
scikit-learn, fixes several bugs that produced wrong numbers, and adds a test
suite, CI and contributor documentation.

> **Results change.** Some fixes below change the values returned by kernels
> and models. Benchmark numbers produced with 0.1.x for the RBF kernel, the
> quantum fidelity kernels, the projected quantum kernel and WeiNet are not
> comparable with 0.2.0.

### Fixed — wrong results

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
  not symmetric. The angles now come from a `seed` argument (default `42`) and
  the bandwidth is symmetric in both inputs.
- `WeiNet`: all nine filter circuits used the same `(nu, mu)` because of a
  late-binding closure in a loop (also present upstream). Each filter now uses
  its own unitary.
- Classical kernels now reduce over the last axis, so batched inputs
  broadcast correctly. This fixes the kernel layers of `KernelMLPClassifier`,
  which collapsed a whole batch into one number.
- `KernelMLPClassifier`: the `"k"` layer specification never reached
  `KernelMappingLayer`.

### Fixed — crashes and broken features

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
- Command-line scripts: `--clean False` was read as `True`, and list options
  were split into single characters.

### Changed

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

### Added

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

## [0.1.2.2] - 2024

Last release of the 0.1 series on PyPI.

[Unreleased]: https://github.com/albertnieto/qcml/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/albertnieto/qcml/compare/v.0.1.0-alpha...HEAD
