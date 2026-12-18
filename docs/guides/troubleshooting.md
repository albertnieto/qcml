# Troubleshooting

## `ValueError: ... supports binary labels -1 and 1`

Quantum models need the labels `-1` and `1`. Convert:

```python
y = 2 * y - 1  # from 0/1
```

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
stopped runs can resume). Delete the CSV, or change `results_path`.

## A model raises an error inside `GridSearch`

By default the search stops at the first error. Use `error_stop=False` and
`error_traceback=True`, and enable logging, to see which combination fails.

## Still stuck?

Open an [issue](https://github.com/albertnieto/qcml/issues) with the qcml
version, the code, and the full error message.
