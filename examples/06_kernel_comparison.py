"""Compare two kernels before training anything: alignment, complexity, geometric difference.

Run: python examples/06_kernel_comparison.py
"""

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

# Gram matrices on the same points: K[i, j] = k(x_i, x_j)
K_rbf = np.asarray(compute_gram_matrix(X, X, rbf_kernel, gamma=1.0))
K_iqp = np.asarray(compute_gram_matrix(X, X, iqp_embedding_kernel, repeats=2))

print(f"{'':28s}{'RBF':>10s}{'IQP':>10s}")
for name, function in [
    ("alignment with labels", lambda K: kernel_target_alignment(K, y, centered=True)),
    ("model complexity s (small=good)", lambda K: model_complexity(K, y, 0.01)),
    ("effective dimension", effective_dimension),
]:
    print(f"{name:28s}{function(K_rbf):10.3f}{function(K_iqp):10.3f}")

# g(K1 || K2): how much worse can K1 be than K2 on some labelling?
g_c_q = geometric_difference(K_rbf, K_iqp, regularization=0.01)
g_q_c = geometric_difference(K_iqp, K_rbf, regularization=0.01)
print(f"g(RBF || IQP) = {g_c_q:.2f}   g(IQP || RBF) = {g_q_c:.2f}")
print(
    "Reading: if g(RBF || IQP) is close to 1, RBF is about as good as the IQP kernel on\n"
    "every labelling. A larger g only says that some labelling favours the IQP kernel;\n"
    "it does not say that your labels are such a labelling."
)
