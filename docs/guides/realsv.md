# The realsv backend

[realsv](https://github.com/albertnieto/real-sv-) is a state-vector simulator written
in Rust. A *state vector* is the list of numbers that describes the state of all
qubits. qcml can use realsv instead of PennyLane to simulate quantum kernels and
quantum models.

The simulation code, the kernels and the models live in the `realsv.qml` package of
realsv. qcml only forwards to them, so there is one implementation to maintain.

## Availability

!!! note "Not publicly available yet"
    realsv is still a private repository. It will be published soon. Until then you
    can only use this backend if you have access to it; everything else in qcml works
    without it.

realsv is not a dependency of qcml, so qcml installs without it. With access to the
repository, install it yourself (it needs a Rust toolchain to build):

```bash
pip install git+https://github.com/albertnieto/real-sv-
pip install scikit-learn   # needed by the realsv models
```

Without realsv, using these names raises an `ImportError` that says so.

## Kernels

```python
import numpy as np
from qcml.kernels import realsv_fidelity_kernel, realsv_projected_kernel

X = np.random.default_rng(0).uniform(0, 2 * np.pi, size=(50, 4))

k = realsv_fidelity_kernel(
    "iqp", repeats=2
)  # or "havlicek", "angle", or your own function
K = k.gram_matrix(X, X)  # 50 x 50 matrix
```

* `realsv_fidelity_kernel(feature_map, n_qubits=None, **options)` is
  `|<phi(y)|phi(x)>|^2`, like `iqp_embedding_kernel`.
* `realsv_projected_kernel(feature_map, gamma=None, ...)` is the projected kernel of
  Huang et al. (2021), like `projected_quantum_kernel`.

The values agree with qcml's PennyLane kernels to 1e-10 (a test checks this). They have
a `.gram_matrix`, so they work with `SVCCustom`, `compute_gram_matrix` and the
[kernel analysis tools](kernel-analysis.md):

```python
from qcml.models import SVCCustom

y = np.where(X[:, 0] > np.pi, 1, -1)
SVCCustom(kernel=k).fit(X, y)
```

A feature map can be a function that turns one data vector into a list of gates, for
example `lambda x: [("ry", (0,), (x[0],)), ("cx", (0, 1), ())]`.

## Models

These names are in `qcml.models` and work in `run_benchmark` like any other model:

| Name | What it is |
| --- | --- |
| `RealSVFidelityKernelClassifier` | SVM on the fidelity kernel |
| `RealSVProjectedKernelClassifier` | SVM on the projected kernel |
| `RealSVVariationalClassifier` | circuit with trainable `RY` rotations, trained with exact gradients (two classes) |
| `RealSVReuploadingClassifier` | like the above, with trainable weights and shifts on every data angle |
| `RealSVAlignedKernelClassifier` | learns a scale per feature by kernel-target alignment, then an SVM |
| `RealSVKernelPerceptron` | perceptron on a quantum kernel |
| `RealSVQuantumKitchenSinks` | random small circuits feeding a logistic regression |

```python
from qcml.bench import run_benchmark

run_benchmark(["RealSVFidelityKernelClassifier"], ["two_curves"], seeds=[0, 1])
```

## Speed

For the IQP kernel with two layers (`repeats=2`) on this project's test machine
(CPU, one run after a warm-up call), time to compute a Gram matrix:

| Data | realsv | PennyLane + JAX |
| --- | --- | --- |
| 200 points, 8 qubits | 0.12 s | 0.08 s |
| 100 points, 12 qubits | 0.40 s | 0.98 s |

For few qubits the PennyLane version is as fast or faster. realsv pulls ahead as the
number of qubits grows. Measure on your own data before choosing.
