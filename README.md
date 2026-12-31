![QCML: quantum computing and machine learning](https://raw.githubusercontent.com/albertnieto/qcml/main/docs/assets/qcml-banner.jpg)

# qcml

**Quantum Computational Methods Library: circuits that run on several backends, quantum machine learning and fair benchmarks against classical methods.**

[![CI](https://github.com/albertnieto/qcml/actions/workflows/ci.yml/badge.svg)](https://github.com/albertnieto/qcml/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/qcml.svg)](https://pypi.org/project/qcml/)
[![Python](https://img.shields.io/pypi/pyversions/qcml.svg)](https://pypi.org/project/qcml/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/724659579.svg)](https://zenodo.org/doi/10.5281/zenodo.13632281)

*Leer en [español](README.es-ES.md).*

**Documentation:** [guides, tutorial and API reference](https://albertnieto.github.io/qcml/) ·
[examples](examples/) · [changelog](CHANGELOG.md)

qcml helps you answer one question fairly: **does a quantum model beat a
classical one on this dataset?** It gives you, in one package:

- **Circuits** — describe a circuit once and run it with qcml's own fast
  simulator, PennyLane, Qiskit, Cirq, QuTiP or Qulacs;
  read and write OpenQASM 3
  ([guide](https://albertnieto.github.io/qcml/guides/circuits/)).
- **Real quantum computers** — send the same circuits, kernels and models to IBM
  or Amazon Braket, with a limit on what may be spent
  ([guide](https://albertnieto.github.io/qcml/guides/real-hardware/)).
- **Algorithms**
  - VQE, ADAPT-VQE, SSVQE, VQD, QAOA and variational time evolution, with spin
    models and graph problems
    ([guide](https://albertnieto.github.io/qcml/guides/algorithms/)).
  - Time evolution, phase estimation, Grover search and amplitude estimation
    ([guide](https://albertnieto.github.io/qcml/guides/quantum-algorithms/)).
  - Block encoding, qubitization, QSVT and quantum walks
    ([guide](https://albertnieto.github.io/qcml/guides/spectral/)).
- **Preparing for hardware** — rewrite circuits in small gates, simplify them,
  count resources, cut them in two, and simulate pulses
  ([guide](https://albertnieto.github.io/qcml/guides/hardware/)).
- **Measurement and noise** — mid-circuit measurement, noise, a limited number
  of runs, classical shadows, error mitigation and tomography
  ([guide](https://albertnieto.github.io/qcml/guides/measurement/)).
- **Kernels** — 18 classical kernels that run on NumPy, JAX or PyTorch, and 11
  quantum kernels built with [PennyLane](https://pennylane.ai).
- **Models** — 24 quantum classifiers (including variants) plus classical
  baselines, all with the scikit-learn `fit` / `predict` interface.
- **A benchmark engine** — grid search over models, hyperparameters and
  kernel feature maps, with CSV results and resumable checkpoints.
- **Datasets** — generators for the synthetic benchmarks used in the QML
  literature (two curves, hidden manifold, hyperplanes, bars and stripes, …).

## Installation

```bash
pip install qcml
```

qcml needs Python 3.11 or newer, on Linux, macOS with an Apple chip, or Windows (the
systems with a compiled file). Optional features are installed with
"extras":

| Extra | Adds | Install |
| --- | --- | --- |
| `jax` | JAX arrays in kernels, and the neural networks in `qcml.models` (JAX, Flax) | `pip install "qcml[jax]"` |
| `pennylane` | PennyLane backend, kernels from PennyLane circuits | `pip install "qcml[pennylane]"` |
| `torch` | PyTorch backend for kernels and the simulator | `pip install "qcml[torch]"` |
| `nn` | Hybrid and quantum image networks, `qcml.nn` (PyTorch, schedulefree, PennyLane, JAX) | `pip install "qcml[nn]"` |
| `viz` | Plotting helpers (matplotlib, seaborn) | `pip install "qcml[viz]"` |
| `qiskit` | Qiskit backend and kernels from Qiskit circuits | `pip install "qcml[qiskit]"` |
| `cirq` | Cirq backend | `pip install "qcml[cirq]"` |
| `qutip` | QuTiP backend | `pip install "qcml[qutip]"` |
| `qulacs` | Qulacs backend | `pip install "qcml[qulacs]"` |
| `ibm` | Run on IBM quantum computers | `pip install "qcml[ibm]"` |
| `braket` | Run on Amazon Braket devices | `pip install "qcml[braket]"` |
| `chemistry` | More basis sets for molecule calculations | `pip install "qcml[chemistry]"` |
| `bloch` | Bloch-sphere and state plots (Qiskit, QuTiP) | `pip install "qcml[bloch]"` |
| `analysis` | Dimensionality reduction helpers (UMAP) | `pip install "qcml[analysis]"` |
| `gpu` | GPU monitoring helpers | `pip install "qcml[gpu]"` |
| `logging` | Extra log outputs (Slack, Dask) | `pip install "qcml[logging]"` |
| `datasets` | Image datasets (MNIST, EuroSAT, DeepSat) | `pip install "qcml[datasets]"` |
| `all` | Everything above and more | `pip install "qcml[all]"` |

To work on qcml itself, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Quick start

### Classical kernels on any backend

The `backend="jax"` line needs `pip install "qcml[jax]"`.

```python
import numpy as np
from qcml.kernels import rbf_kernel, polynomial_kernel

x = np.array([1.0, 2.0, 3.0])
y = np.array([2.0, 0.0, 1.0])

rbf_kernel(x, y, gamma=0.5)  # NumPy (default) -> 0.0111
rbf_kernel(x, y, backend="jax", gamma=0.5)  # same value, as a JAX array
polynomial_kernel(x, y, degree=2, coef0=1)  # -> 36.0
```

A backend is only imported when you use it, so PyTorch is not needed unless
you ask for `backend="torch"`.

### A quantum kernel with scikit-learn

```python
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from qcml.kernels import iqp_embedding_kernel

X, y = make_moons(n_samples=60, noise=0.1, random_state=0)
X = MinMaxScaler((-1, 1)).fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

# Simulates every point once, then takes the overlaps of the quantum states.
K_train = iqp_embedding_kernel.gram_matrix(X_train, X_train)
K_test = iqp_embedding_kernel.gram_matrix(X_test, X_train)

svc = SVC(kernel="precomputed").fit(K_train, y_train)
print(f"Test accuracy: {svc.score(K_test, y_test):.2f}")  # Test accuracy: 0.93
```

Every quantum kernel can be called on two vectors, `kernel(x1, x2)`, or on two
data sets, `kernel.gram_matrix(X1, X2)`. `compute_gram_matrix` picks the fast
form automatically. The values are exact (no measurement noise).

| Kernel | What it computes | Source |
| --- | --- | --- |
| `iqp_embedding_kernel` | state overlap, IQP-style embedding (PennyLane `IQPEmbedding`) | Havlíček et al. 2019; Bowles et al. 2024 |
| `projected_quantum_kernel` | Gaussian kernel on single-qubit X, Y, Z expectation values | Huang et al. 2021 |
| `separable_kernel` | state overlap, product embedding (no entanglement) | Bowles et al. 2024 |
| `angle_embedding_kernel` | state overlap, one rotation per feature | |
| `amplitude_embedding_kernel` | state overlap, features as amplitudes | |

Each docstring writes out the formula and the differences from the paper, if
any.

### Compare quantum and classical models

```python
from sklearn.svm import SVC

from qcml.bench import GridSearch
from qcml.data import generate_two_curves
from qcml.models import IQPKernelClassifier

X, y = generate_two_curves(
    n_samples=80, n_features=3, degree=3, offset=0.1, noise=0.01, random_state=1
)  # labels are -1 and 1

search = GridSearch(
    classifiers=[SVC, IQPKernelClassifier],
    param_grid={  # one grid per model
        SVC: {"C": [0.1, 1, 10], "gamma": [0.1, 1, 10]},
        IQPKernelClassifier: {"C": [0.1, 1, 10], "repeats": [1, 2]},
    },
    cv=3,  # choose settings by 3-fold cross-validation...
    split_ratio="75/25",  # ...and score the winner on 25 % held-out data
    random_state=0,
    results_path="results/",  # one CSV per model with every combination
)
search.run(X=X, y=y)
print(search.summary_frame()[["classifier", "best_params", "test_accuracy"]])
```

With `cv=k`, the reported `test_accuracy` is measured on data that played no
part in choosing the settings. Without `cv`, the best score is optimistic.
The [tutorial](https://albertnieto.github.io/qcml/tutorials/first-benchmark/)
shows how to read the result, and why one run is not enough to say that a
model is better.

### Simulate a circuit

```python
from qcml.backends import get_backend
from qcml.circuits import Circuit

bell = Circuit(2, [("h", (0,)), ("cx", (0, 1))])

backend = get_backend()
backend.probabilities(bell)  # array([0.5, 0. , 0. , 0.5])
backend.sample(bell, shots=10, seed=7)  # only 00 and 11, one row per shot
```

## What is inside

| Module | Contents |
| --- | --- |
| `qcml.kernels` | Classical kernels (linear, polynomial, sigmoid, RBF, Gaussian, Laplacian, ANOVA, chi-squared, histogram intersection) and quantum kernels (IQP, angle and amplitude fidelity kernels, projected quantum kernel, separable kernel). |
| `qcml.models` | Quantum classifiers: circuit-centric, data re-uploading, dressed quantum circuit, IQP (kernel and variational), projected quantum kernel, quantum Boltzmann machine, quantum kitchen sinks, quantum metric learning, quanvolutional and convolutional networks, separable models, tree tensor network, vanilla QNN, WeiNet, ansatz embedding kernel. Classical baselines: SVC, linear SVC, perceptron, kernel perceptron, MLP, kernel MLP. |
| `qcml.bench` | `GridSearch`, `ParameterGrid`, `ModelEvaluator`, ready-made kernel grids and checkpoint helpers. |
| `qcml.data` | Synthetic dataset generators and a CSV loader. |
| `qcml.circuits`, `qcml.backends` | Circuits described once and simulated with qcml's own simulator, PennyLane, Qiskit, Cirq, QuTiP or Qulacs. |
| `qcml.utils` | Gram-matrix computation, kernel feature maps, logging and plotting helpers. |

## Status

qcml is software for research. From version 1.0 on it follows
[semantic versioning](https://semver.org): a change that breaks existing code comes
only with a new major version. Every change is listed in the
[changelog](CHANGELOG.md).

## References

Papers behind the quantum kernels:

- V. Havlíček et al., "Supervised learning with quantum-enhanced feature
  spaces", *Nature* 567, 209 (2019). [arXiv:1804.11326](https://arxiv.org/abs/1804.11326)
- H.-Y. Huang et al., "Power of data in quantum machine learning",
  *Nature Communications* 12, 2631 (2021). [arXiv:2011.01938](https://arxiv.org/abs/2011.01938)
- J. Bowles, S. Ahmed and M. Schuld, "Better than classical? The subtle art of
  benchmarking quantum machine learning models" (2024).
  [arXiv:2403.07059](https://arxiv.org/abs/2403.07059)

## Citing qcml

If qcml helps your research, please cite it. GitHub shows a "Cite this
repository" button generated from [CITATION.cff](CITATION.cff), or use:

```bibtex
@software{nieto_qcml,
  author  = {Nieto Morales, Albert},
  title   = {qcml: benchmarking quantum and classical machine learning},
  url     = {https://github.com/albertnieto/qcml},
  doi     = {10.5281/zenodo.13632281},
  license = {Apache-2.0}
}
```

## Acknowledgements

Many of the quantum models and dataset generators are adapted from Xanadu's
[qml-benchmarks](https://github.com/XanaduAI/qml-benchmarks) (Apache 2.0),
which accompanies the paper *"Better than classical? The subtle art of
benchmarking quantum machine learning models"* by Bowles, Ahmed and Schuld
(2024). Files derived from that project keep Xanadu's copyright notice.

## Contributing

Contributions are welcome — bug reports, new models, kernels, datasets or
documentation. Start with [CONTRIBUTING.md](CONTRIBUTING.md). Everyone
taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

qcml is released under the [Apache License 2.0](LICENSE).
