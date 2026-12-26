# Troubleshooting

## `ValueError: ... compares two vectors, but got two matrices`

A classical kernel compares two points. For the matrix of all pairs, use
`compute_gram_matrix`. To use a kernel in scikit-learn's `SVC`:

```python
from functools import partial

from sklearn.svm import SVC

from qcml.kernels import rbf_kernel
from qcml.utils.kernel import compute_gram_matrix

model = SVC(kernel=partial(compute_gram_matrix, kernel_func=rbf_kernel))
```

`qcml.models.SVCCustom(kernel="rbf")` does the same.

## `ConvergenceWarning: Model ... has not converged`

Training stopped at `max_steps` before the loss settled. The model keeps the
parameters it has. Options: raise `max_steps`, raise `learning_rate`, check
`model.loss_history_` (is it still falling?), or accept it for a short test.
Silence it with `warnings.filterwarnings("ignore", category=ConvergenceWarning)`.

## Training is very slow or runs out of memory

- Simulating `n` qubits costs `2**n`. Reduce the number of features (PCA).
- Lower `max_vmap` (it must divide `batch_size`) to simulate fewer points at a
  time.
- Lower `batch_size` or `max_steps`.
- For kernel models, the cost is the kernel matrix: use fewer training points
  while exploring.
- Kernel functions: use `gram_matrix`, not a loop over pairs.

## `ImportError` for torch, matplotlib, seaborn, ...

They are optional. Install the extra: `pip install "qcml[torch]"`,
`"qcml[viz]"`, `"qcml[datasets]"`.

## Everything is predicted as one class

- Quantum kernels with many features can be nearly constant (all points look
  equally similar). Use fewer features, scale the data to a small range, try
  the projected quantum kernel, or lower `repeats`.
- Check the scale: features of size 100 as rotation angles wrap around many
  times. Use `MinMaxScaler((-1, 1))`.

## A quantum kernel model scores much worse than RBF

This is usually tuning, not a bug. Example: on 60 points from `make_moons`,
`IQPKernelClassifier(repeats=2)` with the default `C=1` scored 0.67 on the
test points, and 0.93 with `C=10`; the RBF SVM scored 1.0. Two settings
matter a lot for quantum kernels:

- **`C`.** The default `C=1` can be too small. Search over `C` from 0.1 up to
  at least 100 (see [Benchmarking](benchmarking.md)).
- **The range of the features.** Quantum embeddings use features as angles, so
  their range changes the kernel. The models scale to `[-pi/2, pi/2]`; for the
  kernel functions you scale the data yourself. The same data with other
  ranges and `C` gave scores between 0.60 and 0.93, so treat the range as a
  setting to try.

With so few test points one point is several percent, so compare models over
several seeds before you conclude anything.

## `K_test` has the wrong shape in an SVM

With `SVC(kernel="precomputed")` the prediction matrix must be
`gram_matrix(X_test, X_train)`: one row per test point, one column per
**training** point.

## `projected_quantum_kernel` asks for `gamma`

For a single pair there is no data to set the bandwidth from. Pass `gamma=`,
or use `projected_quantum_kernel.gram_matrix(X, X_train)`.

## `ModuleNotFoundError: jax.core.is_concrete`

JAX 0.11 removed a function that PennyLane 0.45 and older still call. qcml
pins `jax<0.11`; install it with `pip install "jax<0.11"`.

## `GridSearch` skips my run

With `datasets=`, a result file that already exists is skipped (so that
stopped runs can resume), with a warning. This happens only if the data, the
grid, `cv`, the split and the seed are the same as before. Delete the CSV, or
change `results_path`, to run it again.

## A model raises an error inside `GridSearch`

By default the search stops at the first error. Use `error_stop=False` and
`error_traceback=True`, and enable logging, to see which combination fails.

## Still stuck?

Open an [issue](https://github.com/albertnieto/qcml/issues) with the qcml
version, the code, and the full error message.
