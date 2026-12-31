# Datasets

qcml generates synthetic datasets: the ones used in the quantum machine learning
benchmark of Bowles, Ahmed and Schuld (2024), classic toy problems, and data made
of bits. Most have a setting that makes the task harder, so you can see where a
model starts to fail.

`list_datasets()` shows every dataset that `run_benchmark` accepts by name, with
its number of features and classes:

```python
from qcml.bench import run_benchmark, summarize
from qcml.data import list_datasets

print(list_datasets())
results = run_benchmark(["SVC"], ["moons", "spirals", "blobs"], seeds=range(3))
print(summarize(results))
```

```python
from qcml.data import generate_two_curves

X, y = generate_two_curves(
    n_samples=100, n_features=4, degree=3, offset=0.1, noise=0.01, random_state=0
)
```

All generators take `random_state` and return `X` (a NumPy array) and `y`. With
two classes the labels are `-1` and `1`, with more they are `0, 1, 2, ...`. Without it, NumPy's global random state is used, so
`np.random.seed(0)` before the call also gives the same data.

!!! warning "Rows are sorted by class"
    Some generators return the first class, then the second. Shuffle or use a
    stratified split (`train_test_split(..., stratify=y)`; `GridSearch` does
    this) before you take the first rows as a "training set".

| Generator | What the classes are | Difficulty setting |
| --- | --- | --- |
| `generate_two_curves(n_samples, n_features, degree, offset, noise)` | Two curves, one shifted by `offset` from the other; each coordinate is a Fourier series | higher `degree`, smaller `offset` |
| `generate_hidden_manifold_model(n_samples, n_features, manifold_dimension)` | Points on a low-dimensional surface, labelled by a random neural network | larger `manifold_dimension` |
| `generate_hyperplanes_parity(n_samples, n_features, n_hyperplanes, dim_hyperplanes)` | Parity (even or odd) of the number of random hyperplanes a point is above | more `n_hyperplanes` |
| `generate_linearly_separable(n_samples, n_features, margin)` | Two halves of a cube split by a hyperplane, with a gap | smaller `margin` |
| `generate_bars_and_stripes(n_samples, height, width, noise_std)` | Images with random horizontal bars or vertical stripes | larger `noise_std` |

Details and sizes:

- `generate_two_curves` returns `2 * (n_samples // 2)` points, half per class,
  standardised.
- `generate_hidden_manifold_model` needs even `n_samples`.
- `generate_hyperplanes_parity` can fail for an unlucky seed (too few points in
  one class); it raises `ValueError`, so try another `random_state`.
- `generate_linearly_separable` classes are not exactly balanced.
- `generate_bars_and_stripes` returns images of shape
  `(n_samples, 1, height, width)`. Flatten them for the models:
  `X.reshape(len(X), -1)`. A few images are all-dark and therefore in both
  classes.

## Classic toy problems

| Generator | What the classes are | Difficulty setting |
| --- | --- | --- |
| `generate_moons(n_samples, noise)` | Two interleaving half circles | larger `noise` |
| `generate_circles(n_samples, noise, factor)` | A circle inside a circle | `factor` near 1 |
| `generate_xor(n_samples, n_features, noise)` | Sign of the product of the features | more features |
| `generate_spirals(n_samples, turns, noise)` | Two interleaved spirals | more `turns` |
| `generate_checkerboard(n_samples, n_squares)` | Squares of a board | more `n_squares` |
| `generate_blobs(n_samples, n_features, n_classes, cluster_std)` | One Gaussian cloud per class | larger `cluster_std` |
| `generate_gaussian_quantiles(n_samples, n_features, n_classes)` | Shells around the centre of one cloud | more classes |

## Data made of bits

| Generator | What it is |
| --- | --- |
| `generate_spin_blobs(n_samples, n_spins, n_blobs, p)` | Bit strings near a few random strings; the class is which one |
| `generate_8blobs(n_samples, p)` | The same with eight fixed 4 x 4 pictures |
| `generate_ising(n_samples, J, b, T)` | Samples of an Ising model (a standard model of interacting spins). **No labels**: for models that learn to produce data |

## Real datasets

These come with scikit-learn, so nothing is downloaded. `n_samples` takes a random
part with the same share of each class.

| Name | Samples | Features | Classes |
| --- | --- | --- | --- |
| `iris` | 150 | 4 | 3 |
| `wine` | 178 | 13 | 3 |
| `breast_cancer` | 569 | 30 | 2 |
| `digits` | 1797 | 64 | 10 |

qcml does not scale or shrink them for you. A quantum model often needs one qubit
per feature, so reduce many features first. Give the reduction to
`feature_scaling`, so that it is fitted on training data only (a reduction fitted
on all the data would let information from the test part leak in):

```python
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from qcml.bench import run_benchmark

reduce_to_4 = make_pipeline(StandardScaler(), PCA(n_components=4))
results = run_benchmark(
    ["SVC"], ["digits"], seeds=[0], n_samples=200, feature_scaling=[reduce_to_4]
)
print(results["test_score"])
```

**Larger datasets** are downloaded from [OpenML](https://www.openml.org) on first
use and need a connection. Pass them as a function:

```python
from functools import partial

from qcml.data import load_fashion_mnist, load_openml

datasets = {
    "clothes": load_fashion_mnist,
    "banknotes": partial(load_openml, "banknote-authentication", version=1),
}
```

Data with missing values or with text features is refused with an error.

## Regression

`list_datasets("regression")` shows them; use the names with
`run_benchmark(..., task="regression")`.

| Name | What it is |
| --- | --- |
| `sine` | A noisy wave, one feature |
| `linear` | A random linear function |
| `friedman1`, `friedman2`, `friedman3` | Friedman's three standard non-linear problems |
| `diabetes` | 442 real patients, 10 measurements |
| `ising_energy` | The lowest energy of a chain of spins, from the fields on them |
| `heisenberg_correlation` | How strongly two spins of a small magnet are linked, from the forces between neighbours ([Huang et al. 2022](https://arxiv.org/abs/2106.12627)) |
| `narma`, `mackey_glass`, `lorenz` | Time series, see below |

## Time series

A *time series* is a signal measured step after step. The task is to predict a
later value from what is known now. Here the samples must **not** be shuffled: a
model trained on samples from both sides of a test sample has seen the future,
and its score would be too good. For these datasets, `run_benchmark` therefore
tests on the latest part, and chooses settings with cross-validation that only
ever trains on earlier samples
([`TimeSeriesSplit`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)).

```python
from qcml.bench import run_benchmark, summarize

results = run_benchmark(
    ["Ridge", "SVR"],
    ["narma", "mackey_glass", "lorenz"],
    seeds=[0],
    n_samples=500,
    task="regression",
)
print(summarize(results)[["dataset", "model", "mean"]])
```

Use a few hundred steps at least: the signal has to repeat its patterns several
times in the training part, or every model fails on the test part.

For your own series, `windows` turns it into samples, and `ordered=True` keeps
the order:

```python
import numpy as np

from qcml.bench import run_benchmark
from qcml.data import windows

series = np.sin(np.arange(200) / 5)
X, y = windows(series, n_lags=3)  # the last three values, then the next one
results = run_benchmark(
    ["Ridge"], {"sine wave": (X, y)}, seeds=[0], task="regression", ordered=True
)
print(results[["test_score", "error"]])
```

## Datasets from quantum papers

These were proposed to study when a quantum model can beat a classical one. All
of them are computed on your ordinary computer, so a good score of a quantum
model here is **not** by itself a quantum advantage.

| Name | What it is | What to keep in mind |
| --- | --- | --- |
| `adhoc` | Points labelled by a measurement after a quantum feature map (Havlíček et al. 2019) | Made so that this feature map separates it |
| `discrete_log` | Bits of a number; the class depends on its discrete logarithm (Liu et al. 2021) | Hard for classical methods only for huge primes; the default is small |
| `engineered` | Labels built to separate a quantum kernel from classical ones (Huang et al. 2021) | The gap is only against the classical kernels used to build it |
| `labeling_cosets` | Rotations of qubits, in two hidden families (Glick et al. 2021) | Made for `covariant_kernel`, which knows the families' symmetry |
| `ising_phases` | Measurements of a chain of spins; is it ordered? | A realistic physics task, not designed to be hard |
| `entanglement` | Measurements of two qubits; are they entangled? | 15 features, so 15 qubits in most quantum models |
| `cluster_phases` | Measurements of a chain of spins; does it have a hidden order? ([Cong et al. 2019](https://arxiv.org/abs/1810.03787)) | Easy; harder with only 1 to 5 `shots` per feature |
| `xxz_phases` | Measurements of a chain of spins; which neighbours pair up? ([Huang et al. 2022](https://arxiv.org/abs/2106.12627)) | Easy; harder with only 1 to 5 `shots` per feature |
| `ntangled` | Measurements of three qubits; are they weakly or strongly entangled? ([Schatzki et al. 2021](https://arxiv.org/abs/2109.03400)) | The answer depends on squares of the features, so straight-line models fail |
| `graph_connectivity` | The lines of a small graph; is it in one piece? ([Schatzki et al. 2024](https://arxiv.org/abs/2210.09974)) | Easy to compute; tests models that ignore the order of the nodes |
| `forrelation` | A list of simple yes/no functions; do they fit together? ([Jäger and Krems 2023](https://arxiv.org/abs/2207.05865)) | Hard only for many bits and functions; the default is small |

A *feature map* turns a data point into a quantum state. A *discrete logarithm*
is the power you have to raise a fixed number to, to get `x` when counting modulo
a prime.

*Entangled* qubits have linked results that cannot be explained one qubit at a
time. Real measurements are never exact, because each one is repeated a limited
number of times. `shots` sets how many times:

```python
from functools import partial

from qcml.bench import run_benchmark, summarize
from qcml.data import generate_cluster_phases, generate_ntangled

results = run_benchmark(
    ["SVC", "LogisticRegression"],
    {
        "phases, 1 shot": partial(generate_cluster_phases, shots=1),
        "entanglement, 1000 shots": partial(generate_ntangled, shots=1000),
    },
    seeds=[0],
    n_samples=100,
)
print(summarize(results)[["dataset", "model", "mean"]])
```

For `discrete_log`, `discrete_log_kernel` simulates the quantum kernel of the
paper. Compare it with an ordinary kernel on the same bits:

```python
from sklearn.svm import SVC

from qcml.data import discrete_log_kernel, generate_discrete_log

X, y = generate_discrete_log(400, random_state=0)
train, test = slice(0, 200), slice(200, None)
for model in (SVC(kernel=discrete_log_kernel), SVC()):
    model.fit(X[train], y[train])
    print(model.score(X[test], y[test]))
```

To build the `engineered` data for your own pair of kernels, use
`engineered_labels(K_classical, K_quantum)`. It also returns `g`, the *geometric
difference*: how differently the two kernels see the data. Near 1 there is nothing
for the quantum kernel to gain.

## A difficulty sweep

```python
from sklearn.svm import SVC

from qcml.bench import GridSearch
from qcml.data import generate_two_curves
from qcml.models import IQPKernelClassifier

param_grid = {SVC: {"C": [1, 10]}, IQPKernelClassifier: {"C": [1, 10]}}
for degree in (2, 4, 6, 8):
    X, y = generate_two_curves(80, 3, degree, 0.1, 0.01, random_state=0)
    search = GridSearch(
        [SVC, IQPKernelClassifier],
        param_grid,
        cv=3,
        results_path=f"results/degree_{degree}",
    )
    search.run(X=X, y=y)
    print(
        degree, search.summary_frame()[["classifier", "test_accuracy"]].values.tolist()
    )
```

## Your own data

`GridSearch` takes any arrays. For CSV files, `qcml.data.get_dataset` reads
files named `datasets/<name>/<name>[_<params>][_train|_test].csv` where each
row is one sample and the **last column is the label**. It raises
`FileNotFoundError` if there is no such file; it does not make datasets by name. The `generate_*.py`
modules in `qcml/data` are scripts that write such files, for example
`python -m qcml.data.generate_two_curves --output datasets`; they are not part of the library
API.

## Image datasets

`pip install "qcml[datasets]"` adds loaders for MNIST, EuroSAT and DeepSat in
`qcml.data.mnist`, `qcml.data.eurosat` and `qcml.data.deepsat`. They download
data on first use.
