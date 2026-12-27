# Reproducibility

Research needs the same code to give the same numbers. In qcml:

| Where | How to fix the randomness |
| --- | --- |
| Models | `random_state=` in the constructor. Fitting twice gives the same model. |
| `GridSearch` | `random_state=` fixes the train/test split and the folds. |
| Dataset generators | `random_state=` |
| `kernel_transform` | `random_state=` chooses which training points are centres |
| `projected_quantum_kernel` | `seed=` fixes the random initial states (default 42) |
| Simulator | `seed=` fixes the measurement samples |

Defaults are fixed numbers (usually 42) in most places, so a run without
seeds is already repeatable. Pass a different seed to measure the effect of
randomness.

## Report variability

Use at least 5–10 seeds. Change the seed of the data **and** of the search:

```python
from sklearn.svm import SVC

from qcml.bench import GridSearch
from qcml.data import generate_two_curves

for seed in range(10):
    X, y = generate_two_curves(80, 3, 3, 0.1, 0.01, random_state=seed)
    GridSearch([SVC], {"C": [1, 10]}, cv=3, random_state=seed).run(X=X, y=y)
```

## What can still differ

- **Library versions.** JAX, PennyLane and scikit-learn change numerical
  details. Record them: `pip freeze > requirements.txt`.
- **Hardware and threads.** Floating-point sums can differ in the last digits.
  Results of the same run agree to about 1e-12, not always bit for bit.
- **64-bit mode.** Importing quantum kernels or models turns on JAX's 64-bit
  floats for the whole process (`jax_enable_x64`), as the upstream benchmarks
  do.
- **qcml versions.** Version 0.2.0 fixed bugs that change results (see the
  [changelog](../changelog.md)). Do not compare 0.1.x and 0.2.0 numbers for
  the models listed there.

## Cite exactly

State the qcml version (`qcml.__version__`), the seed list, the grids, and
whether hyperparameters were chosen with `cv`. Cite qcml with its DOI
(10.5281/zenodo.13632281).
