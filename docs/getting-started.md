# Getting started

## Install

qcml needs Python 3.11 or newer.

```bash
pip install qcml
```

Some features need extra packages. You choose them with "extras", the names
in square brackets:

| Extra | Adds | Install |
| --- | --- | --- |
| `jax` | JAX arrays in kernels, and the neural networks in `qcml.models` (JAX, Flax) | `pip install "qcml[jax]"` |
| `pennylane` | PennyLane backend, kernels from PennyLane circuits | `pip install "qcml[pennylane]"` |
| `torch` | PyTorch backend for kernels and the simulator | `pip install "qcml[torch]"` |
| `viz` | Plotting helpers (matplotlib, seaborn) | `pip install "qcml[viz]"` |
| `datasets` | Image datasets (MNIST, EuroSAT, DeepSat) | `pip install "qcml[datasets]"` |
| `all` | Everything | `pip install "qcml[all]"` |

Check that it works:

```bash
python -c "import qcml; print(qcml.__version__)"
```

## Four rules to know before you start

1. **Models accept any labels.** Numbers or text, two classes or more. Quantum
   models train one copy per class when there are more than two.
2. **One feature usually means one qubit.** Simulating `n` qubits costs about
   `2**n` numbers of memory and time, so keep the number of features small
   (up to about 10–15). Reduce bigger data first, for example with PCA.
3. **Scale your features.** Quantum embeddings use the features as rotation
   angles. Most quantum models standardise the data inside `fit` (and have a
   `scaling` setting). When you use a quantum kernel function directly, scale
   the data yourself, for example to `[-1, 1]` with
   `MinMaxScaler((-1, 1))`.
4. **Set seeds.** Pass `random_state=` (models, datasets, `GridSearch`) or
   `seed=` (kernels, simulator) to get the same results every time.

## Step 1: a classical kernel

A kernel takes two data points and returns one number: how similar they are.

The last line, with `backend="jax"`, needs `pip install "qcml[jax]"`.

```python
import numpy as np
from qcml.kernels import rbf_kernel

x = np.array([1.0, 2.0, 3.0])
y = np.array([2.0, 0.0, 1.0])

rbf_kernel(x, y, gamma=0.5)  # NumPy (default): 0.0111
rbf_kernel(x, y, gamma=0.5, backend="jax")  # same value, as a JAX array
```

## Step 2: a quantum kernel with an SVM

A quantum kernel puts each data point into a quantum state and measures how
much two states overlap. `gram_matrix(A, B)` returns the whole table of
kernel values between the rows of `A` and the rows of `B`.

```python
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from qcml.kernels import iqp_embedding_kernel

X, y = make_moons(n_samples=100, noise=0.15, random_state=0)
X = MinMaxScaler((-1, 1)).fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y
)

K_train = iqp_embedding_kernel.gram_matrix(X_train, X_train, repeats=2)
K_test = iqp_embedding_kernel.gram_matrix(X_test, X_train, repeats=2)

svm = SVC(kernel="precomputed").fit(K_train, y_train)
print(f"Test accuracy: {svm.score(K_test, y_test):.2f}")  # 0.90
```

!!! note "Test points go first"
    The test matrix is `gram_matrix(X_test, X_train)`: one row per test
    point, one column per training point. This is what
    `SVC(kernel="precomputed")` expects.

## Step 3: a quantum model

Every model in `qcml.models` works like a scikit-learn classifier.

```python
from qcml.data import generate_linearly_separable
from qcml.models import DataReuploadingClassifier

X, y = generate_linearly_separable(
    n_samples=80, n_features=2, margin=0.1, random_state=0
)  # labels -1 and 1

model = DataReuploadingClassifier(n_layers=2, max_steps=300, random_state=0)
model.fit(X, y)
model.predict(X[:5])
model.predict_proba(X[:5])  # columns: probability of -1, probability of 1
```

Training a variational model can take a while. If it stops at `max_steps`
before the loss settles, qcml shows a `ConvergenceWarning` and keeps the
parameters it has, as scikit-learn does.

## Step 4: compare models fairly

`GridSearch` tries several settings for several models, chooses the best
settings with cross-validation and scores each winner on held-out data.

```python
from sklearn.svm import SVC

from qcml.bench import GridSearch
from qcml.data import generate_two_curves
from qcml.models import IQPKernelClassifier

X, y = generate_two_curves(
    n_samples=80, n_features=3, degree=3, offset=0.1, noise=0.01, random_state=1
)

search = GridSearch(
    classifiers=[SVC, IQPKernelClassifier],
    param_grid={
        SVC: {"C": [0.1, 1, 10], "gamma": [0.1, 1, 10]},
        IQPKernelClassifier: {"C": [0.1, 1, 10], "repeats": [1, 2]},
    },
    cv=3,
    random_state=0,
)
search.run(X=X, y=y)
print(search.summary_frame()[["classifier", "best_params", "test_accuracy"]])
```

The [tutorial](tutorials/first-benchmark.md) explains every line of this and
how to read the result.
