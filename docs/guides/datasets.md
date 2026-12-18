# Datasets

qcml generates the synthetic datasets used in the quantum machine learning
benchmark of Bowles, Ahmed and Schuld (2024). Each one has a setting that makes
the task harder, so you can see where a model starts to fail.

```python
from qcml.data import generate_two_curves

X, y = generate_two_curves(
    n_samples=100, n_features=4, degree=3, offset=0.1, noise=0.01, random_state=0
)
```

All generators return `X` (a NumPy array) and `y` with labels `-1` and `1`,
and take `random_state`. Without it, NumPy's global random state is used, so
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

## A difficulty sweep

```python
import numpy as np
from qcml.bench import GridSearch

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
row is one sample and the **last column is the label**. The `generate_*.py`
modules in `qcml/data` are scripts that wrote such files; they are not part of
the library API.

## Image datasets

`pip install "qcml[datasets]"` adds loaders for MNIST, EuroSAT and DeepSat in
`qcml.data.mnist`, `qcml.data.eurosat` and `qcml.data.deepsat`. They download
data on first use.
