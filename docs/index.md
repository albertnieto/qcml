# qcml

qcml is the **Quantum Computational Methods Library**.

**qcml helps you answer one question fairly: does a quantum model beat a
classical one on this dataset?**

It is a Python library. It gives you, in one package:

- **Circuits.** Describe a circuit once and run it on qcml's own simulator, PennyLane, Qiskit, Cirq, QuTiP or Qulacs, or
  read and write it as OpenQASM 3.
- **Algorithms.** Methods that adjust a circuit to find low energies or good
  answers (VQE, QAOA and others), and methods that need no adjusting: time
  evolution, phase estimation, search, QSVT and quantum walks.
- **Preparing for hardware.** Rewrite a circuit in small gates, simplify it and
  count what it needs.
- **Kernels.** 18 classical kernels that run on NumPy, JAX or PyTorch, and 11
  quantum kernels simulated with [PennyLane](https://pennylane.ai). A kernel
  is a function `k(x, y)` that measures how similar two data points are.
- **Models.** 24 quantum classifiers (most from the benchmark study of Bowles,
  Ahmed and Schuld, 2024) and classical baselines. All of them have the
  scikit-learn interface: `fit(X, y)`, `predict(X)`, `score(X, y)`.
- **A benchmark engine.** `GridSearch` tries every combination of settings
  for several models, chooses the best settings by cross-validation and
  scores the chosen model on data it has never seen. Results go to CSV files,
  and a stopped run can continue where it left off.
- **Datasets.** Generators for the synthetic benchmarks used in the quantum
  machine learning literature, each with a "difficulty" setting.
- **Circuits.** Describe a circuit once and simulate it with qcml, PennyLane, Qiskit,
  Cirq, QuTiP or Qulacs.

## Where to start

| If you want to… | Read |
| --- | --- |
| install qcml and run something in 5 minutes | [Getting started](getting-started.md) |
| compare quantum and classical models on your data, step by step | [Tutorial: your first benchmark](tutorials/first-benchmark.md) |
| choose a kernel or understand what one computes | [Kernels](guides/kernels.md) |
| describe a circuit and run it on a backend | [Circuits and backends](guides/circuits.md) |
| find the lowest energy or split a graph | [Variational algorithms](guides/algorithms.md) |
| simulate time evolution, read phases or search | [Time evolution, phases and search](guides/quantum-algorithms.md) |
| apply a polynomial to a matrix or run a quantum walk | [Block encoding, QSVT and walks](guides/spectral.md) |
| use a quantum machine learning method from a paper | [Quantum machine learning methods](guides/quantum-ml.md) |
| measure, add noise and reduce errors | [Measurement and noise](guides/measurement.md) |
| prepare a circuit for a real computer | [Preparing for hardware](guides/hardware.md) |
| find the right model and its main settings | [Models](guides/models.md) |
| run large, fair, resumable comparisons | [Benchmarking](guides/benchmarking.md) |
| get the same numbers every time | [Reproducibility](guides/reproducibility.md) |
| fix an error | [Troubleshooting](guides/troubleshooting.md) |
| copy a working script | [Examples](examples.md) |
| look up a function's arguments | API reference (left menu) |

## A first look

```python
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from qcml.kernels import iqp_embedding_kernel

X, y = make_moons(n_samples=100, noise=0.15, random_state=0)
X = MinMaxScaler((-1, 1)).fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

# K[i, j] = similarity of point i and point j, computed from quantum states
K_train = iqp_embedding_kernel.gram_matrix(X_train, X_train)
K_test = iqp_embedding_kernel.gram_matrix(X_test, X_train)

svm = SVC(kernel="precomputed").fit(K_train, y_train)
print(svm.score(K_test, y_test))
```

## What qcml is careful about

qcml is used for research, so the numbers it produces must be right:

- Every quantum kernel is tested against a direct PennyLane simulation and
  against the formula in the paper it comes from.
- Every model was checked against its paper. Where the code differs from the
  paper, the docstring says how.
- Every function that uses randomness takes a seed.
- Changes that alter results are listed in the [changelog](changelog.md).

## Status and citation

qcml is **alpha** software: the API can still change between minor versions.
If qcml helps your research, please cite it (DOI
[10.5281/zenodo.13632281](https://doi.org/10.5281/zenodo.13632281)); the
[README](https://github.com/albertnieto/qcml#citing-qcml) has a BibTeX entry.
