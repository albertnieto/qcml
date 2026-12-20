# Compare kernels before training

Training a model takes time, and a score depends on the model, the settings and the
luck of the split. Four numbers computed **from the kernel matrices alone** tell you a
lot before you train anything. They come from two papers:

- Huang et al., ["Power of data in quantum machine learning"](https://arxiv.org/abs/2011.01938),
  Nature Communications 12, 2631 (2021): model complexity, geometric difference and
  effective dimension.
- Cristianini et al. (2001) and Hubregtsen et al. (2022): kernel-target alignment.

A **Gram matrix** `K` holds the kernel value of every pair of training points,
`K[i, j] = k(x_i, x_j)`. All functions below take such matrices, so they work for any
kernel, classical or quantum.

```python
import numpy as np
from qcml.data import generate_two_curves
from qcml.kernels import (
    effective_dimension,
    geometric_difference,
    iqp_embedding_kernel,
    kernel_target_alignment,
    model_complexity,
    rbf_kernel,
)
from qcml.utils.kernel import compute_gram_matrix

X, y = generate_two_curves(
    n_samples=60, n_features=3, degree=3, offset=0.1, noise=0.01, random_state=0
)
y = np.where(y == np.unique(y)[0], -1.0, 1.0)

K_rbf = np.asarray(compute_gram_matrix(X, X, rbf_kernel, gamma=1.0))
K_iqp = np.asarray(compute_gram_matrix(X, X, iqp_embedding_kernel, repeats=2))
```

## What each number means

| Function | Question it answers | Good value |
| --- | --- | --- |
| `kernel_target_alignment(K, y)` | Does the kernel call points with the same label similar and points with different labels different? | Close to 1 |
| `model_complexity(K, y, regularization)` | How large must the weights of the trained model be to fit these labels? The prediction error is about `sqrt(s / N)`. | Small |
| `effective_dimension(K)` | How many independent directions do the points use in the kernel's feature space? Between 1 and `N`. | Depends: a very high value means the kernel treats all points as unrelated. |
| `geometric_difference(K1, K2)` | For the worst possible labels, how many times larger can the complexity under `K1` be than under `K2`? | Close to 1: `K1` is as good as `K2` on any labels. |

The scale of a kernel does not matter for comparing kernels, so `model_complexity`,
`geometric_difference` and `effective_dimension` first rescale each matrix so that its
trace equals the number of points `N` (`normalize_trace`), as the paper does. Leave
`normalize=True` unless you have done this yourself.

`regularization` is the ridge parameter `λ` of kernel ridge regression. With `0`, the
matrix must be invertible (a quantum kernel with few qubits and many points often is
not): the functions then raise an error that tells you to use a small `λ` such as
`0.01`.

## A real run

`examples/06_kernel_comparison.py` runs the code above on 60 points of the
`two_curves` data (`regularization=0.01`, alignment with `centered=True`):

```text
                                   RBF       IQP
alignment with labels            0.082     0.057
model complexity s (small=good)   299.973   345.933
effective dimension              3.029     2.374
g(RBF || IQP) = 2.52   g(IQP || RBF) = 2.85
```

Reading it: neither kernel is aligned with these labels (both alignments are small), and
RBF has the lower complexity, so it should fit these labels with fewer points. The
geometric difference is above 1 in both directions, so the two kernels really are
different. Whether that helps on **your** labels is a different question: `g` is the
worst case over all labels.

## Using them to decide whether a quantum kernel is worth it

Following Huang et al. (their Figure 1):

1. Compute `g(K_classical || K_quantum)` for the best classical kernels you can find
   (tune their parameters, for example the RBF `gamma`).
2. If it is small for some classical kernel, a classical model is likely to be as good
   on any labels: you can stop there.
3. If it is large for every classical kernel, a quantum advantage is **possible** for
   some labels. Check `model_complexity(K_quantum, y)` against `model_complexity(K_classical, y)`
   on your labels, then train and compare the models with
   [`run_benchmark`](compare-models.md).

These numbers describe a kernel on a sample of `N` points, so recompute them with
several seeds (as in the benchmark runner) before you draw conclusions.

!!! note "A small difference between the paper and this code"
    The paper prints the effective dimension (its Eq. F12) with a factor `1/(N-k)`.
    That fails for the last term. `qcml` uses `1/(N-k+1)`, which gives exactly the two
    limits the paper states: 1 when all points are identical and `N` when they are all
    orthogonal. Appendix F of the paper also writes the regularised geometric
    difference with the subscripts swapped compared with its Eq. 5 and Appendix G;
    `qcml` follows Eq. 5 and Appendix G.
