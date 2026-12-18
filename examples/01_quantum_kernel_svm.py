"""Train a support vector machine with a quantum kernel and compare it with RBF.

Run: python examples/01_quantum_kernel_svm.py
"""

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from qcml.kernels import iqp_embedding_kernel, projected_quantum_kernel

# 1. Data. Quantum embeddings use features as rotation angles, so scale them
#    to a small range first.
X, y = make_moons(n_samples=100, noise=0.15, random_state=0)
X = MinMaxScaler((-1, 1)).fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y
)

# 2. Classical baseline: an SVM with the RBF kernel.
rbf = SVC(kernel="rbf").fit(X_train, y_train)
print(f"RBF kernel             test accuracy: {rbf.score(X_test, y_test):.2f}")

# 3. Quantum kernels. gram_matrix(A, B) returns the matrix K[i, j] = k(A[i], B[j]).
#    The SVM gets the kernel matrix instead of the data ("precomputed").
for name, kernel, params in [
    ("IQP fidelity kernel", iqp_embedding_kernel, {"repeats": 2}),
    ("projected quantum kernel", projected_quantum_kernel, {}),
]:
    # Note the order: the test matrix compares test points with training points.
    K_train = kernel.gram_matrix(X_train, X_train, **params)
    K_test = kernel.gram_matrix(X_test, X_train, **params)
    svm = SVC(kernel="precomputed").fit(K_train, y_train)
    print(f"{name:<24} test accuracy: {svm.score(K_test, y_test):.2f}")
