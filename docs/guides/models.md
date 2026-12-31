# Models

All models follow the scikit-learn interface: `fit(X, y)`, `predict(X)`,
`predict_proba(X)` (where available) and `score(X, y)`. They work with
`GridSearch`, `cross_val_score`, `Pipeline` and `clone`.

```python
from qcml.data import generate_two_curves
from qcml.models import DataReuploadingClassifier

X, y = generate_two_curves(60, 2, 3, 0.1, 0.01, random_state=0)
X_train, X_test, y_train, y_test = X[:45], X[45:], y[:45], y[45:]

model = DataReuploadingClassifier(n_layers=2, random_state=0)
model.fit(X_train, y_train)  # any labels, two or more classes
model.score(X_test, y_test)
```

!!! info "Before you fit a quantum model"
    - Any labels work (numbers or text); `classes_` lists them. With more than
      two classes, one copy of the model is trained per class, so it takes that
      many times longer.
    - `X` must be a 2D table of finite numbers. Image models need square
      images: `WeiNet` 9, 16, 25, ... features, `ConvolutionalNeuralNetwork`
      16, 25, 36, ..., `QuanvolutionalNeuralNetwork` 4, 9, 16, ... (below 25
      it warns, because the image is too small to learn from).
      `TreeTensorClassifier` and `IQPVariationalClassifier` need at least 2.
    - A fitted model can be saved with `pickle`.
    - Most models use **one qubit per feature**. Memory and time grow as
      `2**n_features`. Keep to about 10–15 features.
    - Variational models train with Adam for up to `max_steps` steps. If the
      loss has not settled by then you get a `ConvergenceWarning` and the
      current parameters are kept. Raise `max_steps` or `learning_rate`, or
      silence the warning if a short run is intended.
    - After `fit`, `loss_history_` (divided by its largest absolute value)
      and `training_time_` are available.
    - The same `random_state` gives the same model, also when you call `fit`
      again.

## Two families

**Kernel models** compute a kernel matrix with a quantum circuit and give it
to a classical support vector machine (SVM). They have no quantum parameters
to train, so they are fast to fit and easy to compare. Their cost is the
kernel matrix: `n_train²` entries (computed from `n_train` simulations).

**Variational models** put trainable gates in a circuit and train their
parameters by gradient descent on a loss. They are slower, can have flat
loss landscapes, and have many settings.

## Quantum kernel models

| Model | Idea | Main settings |
| --- | --- | --- |
| `IQPKernelClassifier` | SVM with the IQP fidelity kernel | `repeats`, `C`, `feature_map` |
| `ProjectedQuantumKernel` | SVM with the projected quantum kernel | `embedding`, `t`, `trotter_steps`, `gamma_factor`, `C` |
| `SeparableKernelClassifier` | SVM with a kernel without entanglement | `encoding_layers`, `C` |
| `AnsatzEmbeddingKernel` | SVM with a kernel from a circuit with fixed random angles | `repeats`, `C` |
| `QuantumKitchenSinks` | Random circuit features, then a linear model | `n_episodes`, `n_qfeatures`, `var` |

`classifier="svm"` (default) uses an SVM; `classifier="perceptron"` uses a
kernel perceptron where the model offers the choice. `C` is the SVM's
regularisation: larger means a closer fit to the training data.

## Quantum variational models

| Model | Idea | Source |
| --- | --- | --- |
| `DataReuploadingClassifier` | Encodes the data several times between trainable layers | Pérez-Salinas et al. 2020, [arXiv:1907.02085](https://arxiv.org/abs/1907.02085) |
| `CircuitCentricClassifier` | Amplitude-encoded copies and a trainable circuit | Schuld et al. 2020, [arXiv:1804.00633](https://arxiv.org/abs/1804.00633) |
| `DressedQuantumCircuitClassifier` | Classical layer, quantum circuit, classical layer | [arXiv:1912.08278](https://arxiv.org/abs/1912.08278) |
| `IQPVariationalClassifier` | IQP embedding and trainable gates | Havlíček et al. 2019, [arXiv:1804.11326](https://arxiv.org/abs/1804.11326) |
| `SeparableVariationalClassifier` | Trainable gates without entanglement | Bowles et al. 2024 |
| `TreeTensorClassifier` | Amplitude encoding and a tree of gates | [arXiv:2011.06258](https://arxiv.org/abs/2011.06258) |
| `VanillaQNN` | Angle embedding layers and trainable layers | |
| `QuantumBoltzmannMachine` | Expectation value in a trained Gibbs state | [arXiv:2006.06004](https://arxiv.org/abs/2006.06004) |
| `QuantumMetricLearner` | Trains the embedding to separate the classes | Lloyd et al. 2020, [arXiv:2001.03622](https://arxiv.org/abs/2001.03622) |

## Image models

These take flattened square images, shape `(n_samples, height * width)`. A
`(n, 1, h, w)` array from `generate_bars_and_stripes` must be reshaped first:
`X.reshape(len(X), -1)`.

| Model | Idea | Source |
| --- | --- | --- |
| `QuanvolutionalNeuralNetwork` | Fixed random quantum filters, then a classical network | [arXiv:1904.04767](https://arxiv.org/abs/1904.04767) |
| `WeiNet` | Quantum convolution as a sum of 9 shift operators, then a linear readout | Wei et al. 2021, [arXiv:2104.06918](https://arxiv.org/abs/2104.06918) |
| `ConvolutionalNeuralNetwork` | Classical baseline | |

## Ablation variants

Bowles et al. (2024) remove one ingredient at a time to see whether the
quantum part matters. qcml has these variants; each class docstring says
what it changes.

| Variant | What is removed |
| --- | --- |
| `DataReuploadingClassifierNoScaling` | trainable input weights |
| `DataReuploadingClassifierNoTrainableEmbedding` | data re-uploading between layers |
| `DataReuploadingClassifierNoCost` | the weighted fidelity cost (uses cross entropy) |
| `DataReuploadingClassifierSeparable` | entangling gates |
| `DressedQuantumCircuitClassifierOnlyNN` | the quantum circuit (a classical layer instead) |
| `DressedQuantumCircuitClassifierSeparable` | entangling gates |
| `QuantumBoltzmannMachineSeparable` | two-qubit terms |

If a variant without the quantum ingredient does as well as the full model,
the quantum part was not what made the model work.

## Regression: predicting numbers

*Classification* picks a class; *regression* predicts a number, such as a price
or a temperature. qcml has four quantum regressors:

| Model | How it works |
| --- | --- |
| `QuantumKernelRidge` | A quantum circuit measures how alike two data points are (the *kernel*); ordinary linear algebra does the fit. |
| `QuantumSVR` | The same kernel, with support vector regression, which ignores small errors. |
| `QuantumGaussianProcess` | The same kernel, and it also says how sure it is. |
| `QuantumNeuralNetworkRegressor` | The angles of a circuit are trained step by step. |

```python
import numpy as np

from qcml.models import (
    QuantumGaussianProcess,
    QuantumKernelRidge,
    QuantumNeuralNetworkRegressor,
)

X = np.linspace(-2, 2, 30).reshape(-1, 1)
y = np.sin(X[:, 0])

model = QuantumKernelRidge(alpha=1e-4).fit(X, y)
print(model.score(X, y))  # 1.0 would be a perfect fit

process = QuantumGaussianProcess(noise=1e-4).fit(X, y)
mean, std = process.predict([[0.5], [6.0]], return_std=True)  # std: how unsure

network = QuantumNeuralNetworkRegressor(n_layers=2, max_steps=200)
network.fit(X, y)
print(network.predict([[0.5]]))
```

All four scale your data to angles themselves; `scaling` multiplies the angles.
All take `backend=`, also a [real computer](real-hardware.md).

Choosing the kernel matters. The default, `iqp_embedding_kernel`, is cheap, but
with one feature it can only draw one smooth wave. If the fit is poor, try
`kernel="projected_quantum_kernel"`, which can follow more shapes, and several
values of `scaling`. Always compare with a classical model: run them side by
side with [`run_benchmark`](benchmarking.md) and `task="regression"`.

## Classical baselines

| Model | Notes |
| --- | --- |
| `SVC` | scikit-learn SVC with RBF kernel by default; use `kernel="precomputed"` to pass your own kernel matrix |
| `SVCCustom` | SVM with a kernel from `qcml.kernels`: `SVCCustom(kernel="laplacian", gamma=0.5)` |
| `LinearSVC`, `Perceptron`, `MLPClassifier` | scikit-learn models with qcml's benchmark defaults |
| `PerceptronCustom`, `KernelPerceptron` | Perceptrons that accept any two labels. `KernelPerceptron` uses an RBF kernel by default; use `kernel="precomputed"` to pass your own kernel matrix |
| `KernelMLPClassifier` | Neural network with kernel layers (`"k"`, `"ck"`) |

The benchmark also accepts four strong scikit-learn classifiers by name, each
with a small search grid: `LogisticRegression`, `KNeighborsClassifier`,
`RandomForestClassifier` and `GradientBoostingClassifier`.

```python
from qcml.bench import run_benchmark

results = run_benchmark(
    ["SVC", "RandomForestClassifier", "GradientBoostingClassifier"],
    ["two_curves"],
    seeds=[0],
    n_samples=100,
)
print(results[["model", "test_score"]])
```

!!! tip "Always include a classical baseline"
    A quantum result only means something next to a well-tuned classical
    model on the same data. Give both a fair grid, as in the
    [tutorial](../tutorials/first-benchmark.md).

## Generative models

A *generative* model learns what the data looks like and then makes new samples.
It needs no labels, so it is not a classifier and the benchmark does not run it.
qcml has two classical ones, both for data made of zeros and ones:

| Model | What it is |
| --- | --- |
| `RestrictedBoltzmannMachine` | scikit-learn's `BernoulliRBM`, plus sampling and exact probabilities |
| `DeepEBM` | a small neural network gives each bit string a score (its *energy*; lower means more likely) |

```python
import numpy as np
from qcml.data import generate_bars_and_stripes
from qcml.models.generative import RestrictedBoltzmannMachine

images, _ = generate_bars_and_stripes(400, 3, 3, noise_std=0.0, random_state=0)
X = (images.reshape(len(images), -1) > 0).astype(int)

model = RestrictedBoltzmannMachine(16, learning_rate=0.05, n_iter=200).fit(X)
samples = model.sample(1000, num_steps=500)

# how many new samples are real bars or stripes pictures?
real = {tuple(row) for row in X}
print(np.mean([tuple(row) in real for row in samples]))  # about 0.86
print(len(real) / 2**9)  # random bits: about 0.03
```

So the model learned which pictures are real. It is much weaker at learning *how
often* each one appears. To measure that, use
`qcml.metrics.maximum_mean_discrepancy(data, samples)`: it is near 0 when two
sets of samples come from the same distribution, and grows when they differ.
In this example it is worse than for random bits, because the model draws some
pictures far too often. Always tune the settings and check both numbers.

With at most 20 bits, `model.probabilities()` gives the exact probability of
every bit string. If a model has clearly separate favourites, sampling can take
very many steps to move between them.

## Differences from XanaduAI/qml-benchmarks

The quantum models started from
[qml-benchmarks](https://github.com/XanaduAI/qml-benchmarks). qcml keeps the
circuits and training, except where the original did not match its paper or
crashed. Numbers from these models can differ from the original:

| Model | What qcml does differently |
| --- | --- |
| Data re-uploading (all variants) | one rotation `Rot(theta + w * x)` per layer, as in the paper, not two |
| `DataReuploadingClassifierNoCost` | the cost matches how it predicts (cross entropy) |
| `ProjectedQuantumKernel` | the bandwidth comes from the training data only |
| `QuantumMetricLearner` | compares different points of a class, not each point with itself |
| `QuantumBoltzmannMachine` | every pair of qubits has its own weight |
| `WeiNet` | uses all nine shift operators |
| `QuanvolutionalNeuralNetwork` | every filter gets its own random circuit |
| `CircuitCentricClassifier`, `TreeTensorClassifier` | probabilities stay between 0 and 1 |
| All | labels are checked, seeds make fits repeatable, not converging is a warning |

## Rescaling in quantum kernel classifiers

`IQPKernelClassifier`, `SeparableKernelClassifier`, `ProjectedQuantumKernel` and
`AnsatzEmbeddingKernel` first map every feature to the range -π/2 to π/2, as in
Bowles et al. (2024). This undoes a scaling of single features that you did before.
Use `rescale=False` when the size of the features matters, or when you want to tune
the scaling yourself:

```python
from sklearn.model_selection import train_test_split

from qcml.data import generate_adhoc
from qcml.models import IQPKernelClassifier

X_train, X_test, y_train, y_test = train_test_split(
    *generate_adhoc(200, random_state=0), random_state=0
)
for rescale in (True, False):
    model = IQPKernelClassifier(feature_map="havlicek", C=100, rescale=rescale)
    print(rescale, model.fit(X_train, y_train).score(X_test, y_test))
```

The labels of this dataset come from the same quantum feature map, so the model can
only match them when it sees the original features: it scores 1.0 with
`rescale=False` and 0.52 with the default.

## Common settings of variational models

| Setting | Meaning |
| --- | --- |
| `learning_rate` | Step size of Adam. Too large: the loss jumps; too small: slow. |
| `max_steps` | Maximum training steps (default 10 000). |
| `batch_size` | Training points per step (default 32). |
| `convergence_interval` | Training stops when the average loss of the last `convergence_interval` steps no longer differs from the interval before, relative to the noise. |
| `max_vmap` | Largest chunk of the batch simulated at once. Lower it if you run out of memory. Must divide `batch_size`. |
| `jit` | Compile the model with JAX, where JAX runs it (faster after the first step). |
| `scaling` | Factor applied to the standardised features. |
| `random_state` | Seed for the initial parameters and the batches. |

## Running a quantum model on another backend

`backend="pennylane"` needs `pip install "qcml[pennylane]"`, and `"qiskit"` needs `pip install "qcml[qiskit]"`.

A **backend** is the library that runs a circuit. Every quantum model takes
`backend=`: `"pennylane"`, `"qcml"`, `"qiskit"`, or [your own](circuits.md). The model
learns the same as without it.

`"qcml"` is the simulator that a model uses anyway. `"pennylane"` compiles the circuit
with JAX, which takes some seconds for each `fit`. On the other backends **training is
much slower** (100 times or more, see [Speed](speed.md)): each gradient takes two more runs per trainable angle. The
model warns about it. An added backend that computes gradients itself is the exception.
Quantum kernel models train no angles, so this does not
concern them.

```python
import numpy as np

from qcml.models import IQPVariationalClassifier

X = np.random.default_rng(0).uniform(-1, 1, (8, 2))
y = np.where(X[:, 0] > 0, 1, -1)
model = IQPVariationalClassifier(
    n_layers=1, max_steps=2, batch_size=4, backend="pennylane"
)
print(model.fit(X, y).predict(X))
```

(Two steps are far too few to learn, so the example also warns that training did
not converge.)

This is how models will reach real hardware, and it is much slower than the
default. The gradient is found with the **parameter-shift rule**: each trainable
angle needs the circuit to be run twice more. `QuantumBoltzmannMachine` and
`ConvolutionalNeuralNetwork` run no circuit, so they have no `backend`.

## Writing your own model

A model that follows these rules works with everything in qcml:

1. `__init__` only stores its arguments, unchanged.
2. Anything learned goes in attributes that end with `_`.
3. `fit` returns `self`; `predict` returns labels from `classes_`.
4. Randomness comes from `random_state`, creating the generator inside `fit`.

`sklearn.base.clone(model)` must work. The tests in
`tests/models/test_models.py` check these rules for every model.
