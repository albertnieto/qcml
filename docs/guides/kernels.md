# Kernels

A **kernel** is a function `k(x, y)` that returns a number saying how similar
two data points are. Support vector machines and other kernel methods use
only these numbers, never the raw features. A **quantum kernel** gets the
number from quantum states: each point is encoded into a state, and the
similarity is computed from the two states.

## Two ways to call a kernel

```python
import numpy as np
from qcml.kernels import iqp_embedding_kernel

x, y = np.array([0.1, 0.5]), np.array([0.3, -0.2])
iqp_embedding_kernel(x, y)  # one pair -> one number

X = np.random.default_rng(0).uniform(-1, 1, size=(10, 2))
iqp_embedding_kernel.gram_matrix(X, X)  # all pairs -> 10 x 10 matrix
```

`gram_matrix(A, B)` returns `K[i, j] = k(A[i], B[j])`. Prefer it: it
simulates every data point once (`len(A) + len(B)` simulations) instead of
once per pair (`len(A) * len(B)`). On 150 training points this is 8 to 500
times faster, with identical values (tested to 1e-12).

For any kernel, classical or quantum,
`qcml.utils.kernel.compute_gram_matrix(A, B, kernel, **params)` picks the
fastest way automatically.

## Quantum kernels

Code on this page with `backend="pennylane"` or a PennyLane circuit needs `pip install "qcml[pennylane]"`, and the Qiskit kernels need `pip install "qcml[qiskit]"`.

All quantum kernels are *exact*: they use the state vector, so there is no
measurement noise. Every one has `K(x, x) = 1`, is symmetric, and has values
in `[0, 1]`.

| Kernel | What it computes | Main settings | Source |
| --- | --- | --- | --- |
| `iqp_embedding_kernel` | overlap of IQP-embedded states | `repeats`, `feature_map` | Havlíček et al. 2019 |
| `projected_quantum_kernel` | Gaussian kernel on single-qubit expectation values | `embedding`, `t`, `trotter_steps`, `gamma_factor`, `seed` | Huang et al. 2021 |
| `separable_kernel` | overlap of product states (no entanglement) | `encoding_layers` | Bowles et al. 2024 |
| `angle_embedding_kernel` | overlap, one rotation per feature | `rotation` (`"X"`, `"Y"`, `"Z"`) | |
| `amplitude_embedding_kernel` | overlap, features as amplitudes | | |

### Fidelity kernels

For a feature map \(x \mapsto |\phi(x)\rangle\), the *fidelity kernel* is
the squared overlap of the two states:

\[
k(x, y) = \left|\langle \phi(y) | \phi(x) \rangle\right|^2 .
\]

It is 1 for equal points and falls towards 0 as the states become
orthogonal. `iqp_embedding_kernel`, `separable_kernel`,
`angle_embedding_kernel` and `amplitude_embedding_kernel` are of this type.

**IQP.** `feature_map="pennylane"` (default) uses PennyLane's `IQPEmbedding`.
`feature_map="havlicek"` uses the exact map of Havlíček et al.: layers of
Hadamards and \(\exp(i[\sum_i x_i Z_i + \sum_{i<j} (\pi - x_i)(\pi - x_j) Z_i Z_j])\).
The two give different kernels.

**Amplitude embedding.** The features become the amplitudes of a state, so
the kernel is the squared cosine similarity of the (zero-padded) vectors, and
needs only \(\lceil\log_2 n\rceil\) qubits. It ignores the length of the
vectors.

### Projected quantum kernel

Fidelity kernels can become almost constant in high dimensions (all states
nearly orthogonal). Huang et al. avoid this by *projecting* each state back to
classical numbers: the expectation values \(\langle X_q\rangle, \langle Y_q\rangle, \langle Z_q\rangle\) of every
qubit \(q\). The kernel is then a Gaussian on these numbers:

\[
k(x, y) = \exp\!\Big(-\gamma \sum_{q}\sum_{P \in \{X,Y,Z\}}
\big(\langle P_q\rangle_x - \langle P_q\rangle_y\big)^2\Big).
\]

- The bandwidth is \(\gamma = \texttt{gamma\_factor} \cdot \gamma_0\), with
  the paper's \(\gamma_0 = 1 / (n_\text{features} \cdot \mathrm{Var}[\phi])\)
  computed from the second argument of `gram_matrix` (use the training data
  there). Pass `gamma=` to set it yourself.
- The initial state of each qubit is Haar-random, fixed by `seed`, as in the
  paper. Without a fixed seed the kernel would not be a kernel.
- `embedding="Hamiltonian"` evolves the state under a Heisenberg-type
  Hamiltonian for time `t` in `trotter_steps` steps (Huang et al., Eq. L4);
  `embedding="IQP"` uses the IQP embedding.
- `projected_quantum_features(X)` returns the expectation values themselves.

!!! warning "The pairwise form needs `gamma`"
    `projected_quantum_kernel(x1, x2)` for a single pair has no data to set
    the bandwidth from, so it needs an explicit `gamma`. `gram_matrix` sets it
    from the data.

### On another backend

By default the quantum kernels use a fast built-in simulation. With
`backend=`, the same circuits run on a backend instead: `"pennylane"`,
`"qiskit"`, or [your own](circuits.md). The numbers are the same; it is slower,
because each data point is run on its own.

```python
import numpy as np

from qcml.kernels import quantum_kernels as qk

X = np.array([[0.1, 0.2], [0.3, 0.4]])
K = qk.zz_feature_map_kernel.gram_matrix(X, X, backend="pennylane")
print(np.round(np.asarray(K), 4))
```

The circuits themselves are in `qcml.kernels.feature_maps`.

## Classical kernels

| Kernel | Formula (`x`, `y` are vectors) | Settings |
| --- | --- | --- |
| `linear_kernel` | \(x\cdot y\) | |
| `polynomial_kernel` | \((x\cdot y + c_0)^{d}\) | `degree`, `coef0` |
| `sigmoid_kernel` | \(\tanh(\alpha\, x\cdot y + c)\) | `alpha`, `c` |
| `rbf_kernel`, `gaussian_kernel` | \(\exp(-\gamma\lVert x-y\rVert^2)\) | `gamma` (`None` = 1 / n_features) |
| `laplacian_kernel` | \(\exp(-\gamma\lVert x-y\rVert_1)\) | `gamma` |
| `cosine_kernel` | \(x\cdot y/(\lVert x\rVert\lVert y\rVert)\) | |
| `matern_kernel` | with \(d=\lVert x-y\rVert/\ell\): \(e^{-d}\) (`nu=0.5`), \((1+\sqrt3 d)e^{-\sqrt3 d}\) (`nu=1.5`), \((1+\sqrt5 d+\tfrac53 d^2)e^{-\sqrt5 d}\) (`nu=2.5`) | `length_scale`, `nu` |
| `rational_quadratic_kernel` | \((1+\lVert x-y\rVert^2/(2\alpha\ell^2))^{-\alpha}\) | `length_scale`, `alpha` |
| `periodic_kernel` | \(\exp(-2\sin^2(\pi\lVert x-y\rVert/p)/\ell^2)\) | `length_scale`, `periodicity` |
| `anova_kernel` | \(\big(\sum_i e^{-\sigma (x_i-y_i)^2}\big)^{d}\) | `d`, `sigma` |
| `chi_squared_kernel` | \(\sum_i 2 x_i y_i/(x_i+y_i+\varepsilon)\) | `eps` |
| `histogram_intersection_kernel` | \(\sum_i \min(x_i, y_i)\) | |
| `inverse_multiquadric_kernel` | \((\lVert x-y\rVert^2+c^2)^{-\beta}\) | `c`, `beta` |
| `cauchy_kernel` | \(1/(1+\lVert x-y\rVert^2/\ell^2)\) | `length_scale` |
| `exponential_chi2_kernel` | \(\exp(-\gamma\sum_i (x_i-y_i)^2/(x_i+y_i))\), features \(\ge 0\) | `gamma` |
| `arc_cosine_kernel` | \(\lVert x\rVert^n\lVert y\rVert^n J_n(\theta)/\pi\), \(\theta\) the angle: like a very wide one-layer neural network | `degree` |
| `spectral_mixture_kernel` | \(\sum_q w_q\prod_p e^{-2\pi^2\tau_p^2 v_{qp}}\cos(2\pi\tau_p\mu_{qp})\), \(\tau=x-y\): for repeating and fading patterns | `weights`, `means`, `variances` |

Every classical kernel takes `backend="numpy"` (default), `"jax"` or `"torch"`
and returns an array of that backend. A backend is only imported when you ask
for it.

Every kernel, classical or quantum, takes vectors or matrices:

| You give | You get |
| --- | --- |
| two vectors | one number |
| two matrices, one point per row | the Gram matrix: `K[i, j] = k(X[i], Y[j])` |
| a vector and a matrix | one number per row of the matrix |

So a kernel can go straight into scikit-learn:

```python
from sklearn.svm import SVC
from qcml.kernels import rbf_kernel

SVC(kernel=rbf_kernel)
```

If you write your own classical kernel, reduce over the last axis
(`sum(..., axis=-1)`), so that qcml can build whole tables with it.

## Using a kernel in a model

=== "SVM with a precomputed kernel"

    ```python
    from sklearn.svm import SVC
    from qcml.data import generate_two_curves
    from qcml.kernels import projected_quantum_kernel

    X, y = generate_two_curves(40, 2, 3, 0.1, 0.01, random_state=0)
    X_train, X_test, y_train, y_test = X[:30], X[30:], y[:30], y[30:]

    K_train = projected_quantum_kernel.gram_matrix(X_train, X_train)
    K_test = projected_quantum_kernel.gram_matrix(X_test, X_train)
    SVC(kernel="precomputed").fit(K_train, y_train).score(K_test, y_test)
    ```

=== "A model class"

    ```python
    from qcml.models import IQPKernelClassifier

    IQPKernelClassifier(repeats=2, C=1.0).fit(X_train, y_train).score(X_test, y_test)
    ```

=== "A classical kernel in an SVM"

    ```python
    from qcml.models import SVCCustom

    SVCCustom(kernel="laplacian", gamma=0.5).fit(X_train, y_train)
    ```

=== "Kernel features for any model"

    ```python
    from sklearn.linear_model import RidgeClassifier
    from qcml.utils.kernel import kernel_transform

    # each point becomes its kernel values with 20 training points ("centres")
    F_train, F_test, _, _ = kernel_transform(
        X_train,
        X_test,
        y_train,
        y_test,
        iqp_embedding_kernel,
        n_centers=20,
        scale_data="minmax",
        random_state=0,
    )
    RidgeClassifier().fit(F_train, y_train).score(F_test, y_test)
    ```

## Checking a kernel

A function is a valid kernel when its Gram matrix is symmetric and has no
negative eigenvalues. Quick check:

```python
my_kernel = iqp_embedding_kernel  # put your kernel here
K = my_kernel.gram_matrix(X, X)
assert np.allclose(K, K.T)
assert np.linalg.eigvalsh(K).min() > -1e-9
```

The sigmoid kernel is *not* always valid; the others in the table are.

## References

- V. Havlíček et al., *Nature* 567, 209 (2019), [arXiv:1804.11326](https://arxiv.org/abs/1804.11326)
- H.-Y. Huang et al., *Nat. Commun.* 12, 2631 (2021), [arXiv:2011.01938](https://arxiv.org/abs/2011.01938)
- J. Bowles, S. Ahmed, M. Schuld (2024), [arXiv:2403.07059](https://arxiv.org/abs/2403.07059)

## One `gamma` for each feature

`gamma` controls how quickly similarity drops as two points move apart. With one
number, every feature counts the same. `rbf_kernel`, `gaussian_kernel` and
`laplacian_kernel` also take one value per feature (called *ARD*, automatic
relevance determination, when the values are learned). A large value makes a
feature matter a lot; 0 ignores it. `matern_kernel` and
`rational_quadratic_kernel` take one `length_scale` per feature instead (larger
means the feature matters **less**).

```python
import numpy as np
from qcml.kernels import rbf_kernel

x, y = np.array([0.0, 0.0]), np.array([1.0, 1.0])
rbf_kernel(x, y, gamma=np.array([1.0, 0.0]))  # only the first feature counts
```

## Choosing `gamma` from the data

The *median heuristic* sets `gamma` to one over the middle (median) squared
distance between training points, so it fits the size of your data:

```python
import numpy as np
from qcml.kernels import median_gamma
from qcml.models.classical.svc import SVCCustom

rng = np.random.default_rng(0)
X = rng.normal(size=(60, 3)) * [1, 10, 100]  # very different scales
y = np.where(X[:, 0] + X[:, 1] / 10 > 0, 1, -1)

print(median_gamma(X))  # one value
print(median_gamma(X, per_feature=True))  # one per feature
SVCCustom(kernel="rbf", gamma="median").fit(X, y)
SVCCustom(kernel="rbf", gamma=median_gamma(X, per_feature=True)).fit(X, y)
```

It is a starting point, not the best value. Compute it on training data only;
`gamma="median"` does that for you.

## Adding and multiplying kernels

A sum of kernels says two points are similar if **any** part says so. A product
needs **all** parts to say so. Both are valid kernels again, and the parts can be
classical or quantum.

```python
import numpy as np
from qcml.kernels import (
    iqp_embedding_kernel,
    linear_kernel,
    product_kernel,
    rbf_kernel,
    sum_kernel,
)
from qcml.models.classical.svc import SVCCustom

# (kernel, settings) fixes the settings of a part
trend_and_local = sum_kernel(
    linear_kernel, (rbf_kernel, {"gamma": 2.0}), weights=[0.3, 0.7]
)
quantum_and_classical = product_kernel(iqp_embedding_kernel, rbf_kernel)

X = np.random.default_rng(0).uniform(-1, 1, size=(40, 2))
y = np.where(X[:, 0] * X[:, 1] > 0, 1, -1)
for kernel in (trend_and_local, quantum_and_classical):
    model = SVCCustom(kernel=kernel).fit(X, y)
    print(kernel, (model.predict(X) == y).mean())
```

Weights must be 0 or more, because a negative weight can give something that is
not a kernel.

## Choosing the quantum circuit

A quantum kernel first turns each data point into a quantum state with a circuit
(a list of gates). This circuit is called the *feature map* and it decides what
"similar" means.

| Kernel | Circuit |
| --- | --- |
| `angle_embedding_kernel`, `separable_kernel` | one qubit per feature, no links between qubits |
| `z_feature_map_kernel` | the same idea as Qiskit's Z feature map |
| `zz_feature_map_kernel` | pairs of features interact (Qiskit's ZZ feature map) |
| `pauli_feature_map_kernel` | you choose the Pauli strings, e.g. `("X", "YY")` |
| `hardware_efficient_kernel` | only gates that today's chips offer |
| `iqp_embedding_kernel` | the IQP circuit |
| `amplitude_embedding_kernel` | the features are the state itself |
| `covariant_kernel` | features are rotation angles with a known symmetry (see below) |

```python
import numpy as np
from qcml.kernels import hardware_efficient_kernel, pauli_feature_map_kernel

X = np.random.default_rng(0).uniform(-1, 1, size=(5, 3))
K = pauli_feature_map_kernel.gram_matrix(
    X, X, paulis=("Z", "XX"), entanglement="linear"
)
H = hardware_efficient_kernel.gram_matrix(X, X, layers=2, entangler="CZ")
```

## The data scale

Most quantum kernels use each feature as a rotation angle. `scale` multiplies
the data first. It matters a lot, often more than the circuit: tune it like
`gamma` of an RBF kernel.

```python
import numpy as np
from qcml.kernels import angle_embedding_kernel
from qcml.models.classical import SVCCustom

X = np.random.default_rng(0).uniform(-3, 3, size=(200, 3))
y = np.where(np.sin(X[:, 0]) + np.sin(X[:, 1]) > 0, 1, -1)
for scale in (0.1, 0.5, 1.0, 3.0):
    model = SVCCustom(kernel=angle_embedding_kernel, kernel_params={"scale": scale})
    accuracy = model.fit(X[:100], y[:100]).score(X[100:], y[100:])
    print(scale, accuracy)  # 0.67, 0.81, 0.81, 0.61
```

`amplitude_embedding_kernel` has no `scale`, because it normalises each point,
and `covariant_kernel` has none, because its features must stay exact angles.

## When a kernel becomes useless

With many qubits or a large scale, a quantum kernel often gives almost the same
value for every pair of points. Then it cannot tell them apart. This is called
*exponential concentration*. The kernel models warn you
(`KernelConcentrationWarning`), and you can check a matrix yourself:

```python
import numpy as np
from qcml.kernels import kernel_concentration, zz_feature_map_kernel

X = np.random.default_rng(0).uniform(0, 6, size=(20, 10))
print(kernel_concentration(zz_feature_map_kernel.gram_matrix(X, X)))
```

## Projected kernel: what to measure

The projected kernel measures the quantum state and compares the results. By
default it measures X, Y and Z (three standard ways to read a qubit) on each
qubit separately. You can change that:

```python
import numpy as np
from qcml.kernels import projected_quantum_kernel

X = np.random.default_rng(0).uniform(-1, 1, size=(10, 3))
only_z = projected_quantum_kernel.gram_matrix(X, X, paulis="Z")  # fewer measurements
pairs = projected_quantum_kernel.gram_matrix(X, X, subsystem=2, groups="linear")
```

`subsystem=2` also measures how neighbouring qubits are linked.

## Simulating a real quantum computer

The kernels above are exact. A real quantum computer differs in two ways.

**It runs a circuit a limited number of times** ("shots") and counts results, so
every kernel value is an estimate. `sample_kernel` adds exactly that randomness:

```python
import numpy as np
from qcml.kernels import nearest_psd, sample_kernel, zz_feature_map_kernel

X = np.random.default_rng(0).uniform(-1, 1, size=(10, 3))
exact = zz_feature_map_kernel.gram_matrix(X, X)
measured = sample_kernel(exact, shots=1000, seed=0)
usable = nearest_psd(measured)  # sampling can create negative eigenvalues
```

**Its gates make errors** ("noise"). `depolarize_kernel(exact, noise=0.05,
n_qubits=3)` is a quick, rough model. `noisy_fidelity_kernel` simulates errors
after every gate of your circuit, which is slower. Your circuit is a function of
PennyLane gates, or an `Encoding`, which qcml simulates itself (the same is true of
`fidelity_kernel`, `shadow_kernel` and `projected_kernel`):

```python
from qcml.encoding import AngleEncoding
from qcml.kernels import noisy_fidelity_kernel

kernel = noisy_fidelity_kernel(AngleEncoding(), readout_error=0.02)
kernel.gram_matrix([[0.1, 0.2], [0.5, 0.6]], [[0.1, 0.2]])
```

With a PennyLane function:

```python
import numpy as np
import pennylane as qml
from qcml.kernels import noisy_fidelity_kernel


def circuit(x, wires):
    qml.IQPEmbedding(x, wires=wires)


kernel = noisy_fidelity_kernel(
    circuit, single_qubit_error=0.001, two_qubit_error=0.01, readout_error=0.02
)
X = np.random.default_rng(0).uniform(-1, 1, size=(6, 3))
print(np.diag(kernel.gram_matrix(X, X)))  # below 1 because of the noise
```

Both tools are for **fidelity** kernels (values that are probabilities), not for
the projected kernel.

## Covariant kernel: data with a symmetry

Some data has a known *symmetry*: certain changes to a point do not change what
it means. A kernel built around that symmetry can see through those changes.
`covariant_kernel` (Glick et al. 2021) does this when each pair of features is a
rotation of one qubit. It comes with a matching test problem:

```python
from qcml.data import generate_labeling_cosets
from qcml.kernels import covariant_kernel
from qcml.models.classical import SVCCustom

X, y = generate_labeling_cosets(200, 8, random_state=0)
for kernel in (covariant_kernel, "rbf"):
    print(SVCCustom(kernel=kernel).fit(X[:100], y[:100]).score(X[100:], y[100:]))
```

This is a problem made for this kernel. On ordinary features it has no special
advantage.

## Shadow kernel: comparing measured states

On a real device you cannot see a quantum state, only measurement results. A
*classical shadow* is the record of many measurements, each in a randomly chosen
direction. The shadow kernel (Huang et al. 2022) compares two such records.

```python
import numpy as np
import pennylane as qml
from qcml.kernels import shadow_kernel


def circuit(x, wires):
    qml.IQPEmbedding(x, wires=wires)


X = np.random.default_rng(0).uniform(-1, 1, size=(20, 3))
K = shadow_kernel(circuit, shots=200, seed=0).gram_matrix(X, X)
```

If you have measurements from a device, use `shadow_gram` on them directly. More
`shots` give less random values but take longer (the time grows with shots
squared).

## Your Qiskit circuit as a kernel

If you already build circuits with Qiskit, use one directly. It needs one free
parameter per feature. Install with `pip install "qcml[qiskit]"`.

```python
import numpy as np
from qiskit.circuit.library import zz_feature_map
from qcml.kernels import qiskit_fidelity_kernel
from qcml.models.classical import SVCCustom

X = np.random.default_rng(0).uniform(0, 3, size=(40, 3))
y = np.where(X[:, 0] > X[:, 1], 1, -1)
kernel = qiskit_fidelity_kernel(zz_feature_map(3, reps=1))
model = SVCCustom(kernel=kernel).fit(X[:30], y[:30])
print(model.score(X[30:], y[30:]))
```

`qiskit_projected_kernel` builds the projected kernel from the same circuit, and
`qiskit_states` gives you the simulated states.

## Regression and error bars

The same kernels work when the target is a number.

| Model | What you get |
| --- | --- |
| `KernelRidgeCustom` | a fast least-squares fit |
| `SVRCustom` | support vector regression; ignores small errors |
| `GaussianProcessCustom` | a prediction **and** a standard deviation (how unsure it is) |

```python
import numpy as np
from qcml.models.classical import GaussianProcessCustom, KernelRidgeCustom

X = np.linspace(-2, 2, 30).reshape(-1, 1)
y = np.sin(2 * X[:, 0])
print(KernelRidgeCustom(alpha=1e-3, gamma=1.0).fit(X, y).predict([[0.5]]))
mean, std = (
    GaussianProcessCustom(noise=1e-3, gamma=1.0)
    .fit(X, y)
    .predict([[0.5], [5.0]], return_std=True)
)
print(mean, std)  # std is much larger at 5.0, far from the data
```

The standard deviation is only as good as your settings. `noise` and
`signal_variance` are not learned for you; compare choices with
`log_marginal_likelihood_` (higher is better).

## Learning which kernels to use

Instead of picking one kernel, give several and learn a weight for each. The
weights make "similar by the kernel" agree as well as possible with "same class"
(this agreement is called *centred alignment*).

```python
import numpy as np
from qcml.kernels import iqp_embedding_kernel, linear_kernel, rbf_kernel
from qcml.models.classical import MultipleKernelSVC

X = np.random.default_rng(0).uniform(-1, 1, size=(60, 2))
y = np.where(X[:, 0] * X[:, 1] > 0, 1, -1)
model = MultipleKernelSVC([linear_kernel, rbf_kernel, iqp_embedding_kernel])
model.fit(X, y)
print(model.weights_)
```

`learn_kernel_weights(kernels, X, y)` gives the combined kernel itself. Learn the
weights on training data only; `MultipleKernelSVC` does that inside `fit`, so
cross-validation stays honest.

## Checking and repairing a kernel matrix

A valid kernel matrix has no negative *eigenvalues* (numbers that describe how
the matrix stretches space). Kernels measured on noisy hardware, or formulas that
are not true kernels (such as the sigmoid), can break this.

```python
import numpy as np
from qcml.kernels import check_gram, nearest_psd

K = np.array([[1.0, 0.9, 0.1], [0.9, 1.0, 0.9], [0.1, 0.9, 1.0]])
print(check_gram(K)["min_eigenvalue"])  # below 0
repaired = nearest_psd(K, unit_diagonal=True)
print(check_gram(repaired)["positive_semidefinite"])
```

Repair only the training matrix, and report that you did. `center_gram` centres
a matrix (moves the average of the data to zero in the kernel's space).

## Large data sets

A kernel method on `n` points builds an `n x n` matrix. At 100 000 points that is
10 billion numbers. An **approximation** turns each point into `m` numbers (its
features) whose dot products are close to the kernel. A simple linear model on
these features then behaves much like the kernel method, and is far faster.

| Method | Works with | How it works |
| --- | --- | --- |
| `NystromFeatures` | any kernel, quantum ones too | compares each point with `m` training points |
| `RandomFourierFeatures` | RBF, Laplacian, Matérn, Cauchy | random waves; does not need the kernel matrix at all |

```python
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from qcml.data import generate_moons
from qcml.kernels import NystromFeatures, RandomFourierFeatures, iqp_embedding_kernel

X, y = generate_moons(2000, noise=0.2, random_state=0)
train, test = slice(0, 1500), slice(1500, None)
for features in (
    RandomFourierFeatures(gamma="median", n_components=200, random_state=0),
    NystromFeatures(n_components=50, random_state=0),
    NystromFeatures(iqp_embedding_kernel, n_components=50, random_state=0),
):
    model = make_pipeline(features, LinearSVC()).fit(X[train], y[train])
    print(type(features).__name__, model.score(X[test], y[test]))
```

With `m` equal to the number of training points, Nyström gives the exact kernel.
A small `m` is faster and less accurate; try a few values.

