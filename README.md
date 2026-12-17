# qcml

**Benchmarking for quantum and classical machine learning, with first-class support for kernel methods.**

[![CI](https://github.com/albertnieto/qcml/actions/workflows/ci.yml/badge.svg)](https://github.com/albertnieto/qcml/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/qcml.svg)](https://pypi.org/project/qcml/)
[![Python](https://img.shields.io/pypi/pyversions/qcml.svg)](https://pypi.org/project/qcml/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/724659579.svg)](https://zenodo.org/doi/10.5281/zenodo.13632281)

*Leer en [español](README.es-ES.md).*

qcml helps you answer one question fairly: **does a quantum model beat a
classical one on this dataset?** It gives you, in one package:

- **Kernels** — 9 classical kernels that run on NumPy, JAX or PyTorch, and 5
  quantum kernels built with [PennyLane](https://pennylane.ai).
- **Models** — 24 quantum classifiers (including variants) plus classical
  baselines, all with the scikit-learn `fit` / `predict` interface.
- **A benchmark engine** — grid search over models, hyperparameters and
  kernel feature maps, with CSV results and resumable checkpoints.
- **Datasets** — generators for the synthetic benchmarks used in the QML
  literature (two curves, hidden manifold, hyperplanes, bars and stripes, …).
- **A small state-vector simulator** — for teaching and quick experiments.

## Installation

```bash
pip install qcml
```

qcml needs Python 3.11 or newer. Optional features are installed with
"extras":

| Extra | Adds | Install |
| --- | --- | --- |
| `torch` | PyTorch backend for kernels and the simulator | `pip install "qcml[torch]"` |
| `viz` | Plotting helpers (matplotlib, seaborn) | `pip install "qcml[viz]"` |
| `datasets` | Image datasets (MNIST, EuroSAT, DeepSat) | `pip install "qcml[datasets]"` |
| `all` | Everything above and more | `pip install "qcml[all]"` |

To work on qcml itself, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Quick start

### Classical kernels on any backend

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
import jax.numpy as jnp
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from qcml.kernels import iqp_embedding_kernel
from qcml.utils.kernel import compute_gram_matrix

X, y = make_moons(n_samples=60, noise=0.1, random_state=0)
X = MinMaxScaler((-1, 1)).fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

K_train = compute_gram_matrix(
    jnp.array(X_train), jnp.array(X_train), iqp_embedding_kernel
)
K_test = compute_gram_matrix(
    jnp.array(X_test), jnp.array(X_train), iqp_embedding_kernel
)

svc = SVC(kernel="precomputed").fit(K_train, y_train)
print(f"Test accuracy: {svc.score(K_test, y_test):.2f}")  # Test accuracy: 0.93
```

### Compare quantum and classical models

```python
from sklearn.datasets import make_classification
from sklearn.svm import SVC

from qcml.bench import GridSearch
from qcml.models import IQPKernelClassifier

X, y = make_classification(
    n_samples=40, n_features=3, n_informative=2, n_redundant=0, random_state=0
)
y = 2 * y - 1  # quantum models expect labels -1 and 1

search = GridSearch(
    classifiers=[SVC, IQPKernelClassifier],
    param_grid={"C": [0.1, 1.0, 10.0]},
    results_path="results/",  # one CSV per classifier and dataset
)
name, params, accuracy = search.run(X=X, y=y, return_best=True)
print(f"Best: {name} with {params} -> accuracy {accuracy:.2f}")
```

### Simulate a circuit

```python
from qcml.simulator import QuantumCircuit, QuantumSimulator

bell = QuantumCircuit(2).h(0).cnot(0, 1)

sim = QuantumSimulator(2, seed=7)
sim.run(bell)
sim.get_probabilities()  # array([0.5, 0. , 0. , 0.5])
sim.measure_all(num_shots=10)  # only 0 (|00>) and 3 (|11>)
```

## What is inside

| Module | Contents |
| --- | --- |
| `qcml.kernels` | Classical kernels (linear, polynomial, sigmoid, RBF, Gaussian, Laplacian, ANOVA, chi-squared, histogram intersection) and quantum kernels (IQP, angle and amplitude fidelity kernels, projected quantum kernel, separable kernel). |
| `qcml.models` | Quantum classifiers: circuit-centric, data re-uploading, dressed quantum circuit, IQP (kernel and variational), projected quantum kernel, quantum Boltzmann machine, quantum kitchen sinks, quantum metric learning, quanvolutional and convolutional networks, separable models, tree tensor network, vanilla QNN, WeiNet, ansatz embedding kernel. Classical baselines: SVC, linear SVC, perceptron, kernel perceptron, MLP, kernel MLP. |
| `qcml.bench` | `GridSearch`, `ParameterGrid`, `ModelEvaluator`, ready-made kernel grids and checkpoint helpers. |
| `qcml.data` | Synthetic dataset generators and a CSV loader. |
| `qcml.simulator` | State-vector simulator with NumPy, JAX and PyTorch backends. |
| `qcml.utils` | Gram-matrix computation, kernel feature maps, logging and plotting helpers. |

## Status

qcml is **alpha** software used for research. The API can still change
between minor versions; every change is listed in the
[changelog](CHANGELOG.md).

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
