# Benchmarking

`qcml.bench.GridSearch` compares models. This page explains how it scores
them, how to run many models and datasets, and how to read and resume
results. For a first run, follow the [tutorial](../tutorials/first-benchmark.md).

## How scores are computed

There are two modes. Choose with `cv`.

| | `cv=None` (default) | `cv=k` |
| --- | --- | --- |
| Each combination is scored by | training on the training part, scoring on the validation part | stratified k-fold cross-validation on the training part |
| The best combination is chosen by | the validation score | the mean cross-validation score |
| The reported best score is | **optimistic**: the same data chose and scored the model | in `summary_["test_accuracy"]`: scored once on data never used for choosing |
| Use it for | quick exploration | results you report |

`cv=k` follows the protocol of Bowles et al. (2024). It costs `k` times more
training runs per combination, plus one final fit.

With `cv=3`, `search.results` has for every combination `accuracy`,
`f1_score`, `precision` (means over folds), their `..._std`, and
`fold_accuracies`.

## Giving the data

First make a search and some data; the examples below use them:

```python
from sklearn.svm import SVC

from qcml.bench import GridSearch
from qcml.data import generate_two_curves
from qcml.models import IQPKernelClassifier

search = GridSearch([SVC], {"C": [1, 10]}, results_path="results/")
X, y = generate_two_curves(40, 2, 3, 0.1, 0.01, random_state=0)
X1, y1 = generate_two_curves(40, 2, 3, 0.1, 0.01, random_state=1)
X2, y2 = generate_two_curves(40, 2, 5, 0.1, 0.01, random_state=2)
X_train, X_test, y_train, y_test = X[:30], X[30:], y[:30], y[30:]
```

=== "One dataset X, y"

    ```python
    search.run(X=X, y=y)  # split by split_ratio ("80/20" default)
    ```

=== "Already split"

    ```python
    search.run(X_train=X_train, y_train=y_train, X_val=X_test, y_val=y_test)
    ```

=== "Several datasets in memory"

    ```python
    search.run(
        datasets=[
            {"name": "curves_d3", "X": X1, "y": y1},
            {"name": "curves_d5", "X": X2, "y": y2},
        ]
    )
    ```

=== "Several datasets from CSV files"

    ```python
    from pathlib import Path

    import numpy as np

    Path("datasets/two_curves").mkdir(parents=True, exist_ok=True)
    np.savetxt(  # one sample per row, the label last
        "datasets/two_curves/two_curves_10.csv",
        np.column_stack([X, y]),
        delimiter=",",
    )
    search.run(datasets=[{"name": "two_curves", "parameters": {"d": 10}}])
    # reads datasets/two_curves/two_curves_10[_train|_test].csv
    ```

The split is stratified-by-seed: `random_state` fixes it (default 42).

## Grids

```python
param_grid = {"C": [0.1, 1, 10], "gamma": [0.1, 1]}  # same grid for all models
```

or one grid per model (keys are the classes or their names):

```python
param_grid = {
    SVC: {"C": [0.1, 1, 10], "gamma": [0.1, 1]},
    IQPKernelClassifier: {"C": [0.1, 1, 10], "repeats": [1, 2, 3]},
}
```

All combinations are tried (the Cartesian product). For an explicit list,
use `combinations=[({"C": 1},), ({"C": 10},)]`.

Grids are best chosen so that the winner is **not at the edge**: if the best
`C` is the largest value you tried, try larger values.

## Transformations and kernel feature maps

A *transformation* changes the data before each model is trained. It is a
function `f(X_train, X_val, y_train, y_val, **params)` returning the four
arrays. It must learn anything (scalers, centres) from the training data
only. With `cv`, it runs inside each fold.

`qcml.utils.kernel.kernel_transform` replaces each point by its kernel values
with `n_centers` training points. With `GridSearch` you can search over
kernels and centres (see
[`examples/05_kernel_features.py`](https://github.com/albertnieto/qcml/blob/main/examples/05_kernel_features.py)).
Ready-made grids of kernel settings are in `qcml.bench`
(`kernel_grid`, `classical_kernel_grid`, `quantum_kernel_grid`,
`reduced_kernel_grid`, `select_kernels`).

## `run_benchmark`: many seeds

`qcml.bench.run_benchmark` runs each model on each dataset several times, each
time with a new seed (a number that fixes the random data and split):

```python
from qcml.bench import run_benchmark, summarize

results = run_benchmark(
    ["SVC", "LinearSVC"], ["two_curves"], seeds=range(5), results_path="runs.csv"
)
print(summarize(results))
```

**The run record.** With `results_path="runs.csv"` it also writes
`runs.meta.json`: the settings, and the Python and library versions of each time
you ran it. You can continue a stopped run and add seeds, models or datasets. If
you change anything else (the number of samples, a model's grid, the data), you
get an error, because old and new numbers could not be compared. A change of
library versions only logs a warning.

**More than two classes.** A dataset may have any number of classes (give it as
arrays or your own function). The qcml quantum models only handle two, so for
them one model is trained per class ("this class or not"), and the class with
the highest score wins. This takes about as many times longer as there are
classes.

**Regression.** To predict numbers instead of classes, pass `task="regression"`
with a [regression dataset](datasets.md#regression) or your own data. The score is R² (1 is perfect, 0 is no better than always
predicting the average). `KernelRidge` subtracts the average of the target before
fitting (scikit-learn's version does not). Models can be named: `SVR`, `KernelRidge`, `Ridge`,
`RandomForestRegressor`, `KNeighborsRegressor`, `DummyRegressor` (always predicts
the average), or be any scikit-learn regressor. The quantum regression models of
[Models](models.md) can be named too.

```python
import numpy as np
from qcml.bench import run_benchmark, summarize


def waves(n_samples, random_state):
    rng = np.random.default_rng(random_state)
    X = rng.uniform(-2, 2, size=(n_samples, 1))
    return X, np.sin(2 * X[:, 0])


results = run_benchmark(["SVR", "DummyRegressor"], {"waves": waves}, task="regression")
print(summarize(results))
```

**Nested cross-validation.** By default each seed holds out one test part. With
`outer_cv=5` the data is cut into 5 parts and each is the test part once, with the
settings chosen again each time from the other parts. Every point is tested, so
the score depends less on one lucky or unlucky split. It costs about 5 times
more.

**Equal tuning.** A model that tries 50 settings has more chances to look good than
one that tries 4. `budget=8` lets every model try at most 8, picked at random from
its grid. The `n_settings` column shows how many each one tried.

**Feature scaling.** Models can behave very differently when the features are
large or small, and quantum models especially, because features are often used
as rotation angles. `feature_scaling` makes the scaling one more setting that
cross-validation chooses, fitted on training data only:

```python
from qcml.bench import run_benchmark

results = run_benchmark(
    ["SVC"], ["two_curves"], seeds=[0], feature_scaling=["none", "standard", "angle"]
)
print(results["best_params"])
```

`standard` gives mean 0 and variance 1, `minmax` the range 0 to 1, `angle` the range
0 to π. It multiplies the number of settings, so think about `budget` too.

The quantum kernel classifiers rescale their inputs themselves, which undoes these
choices. Give them `"rescale": [False]` in their grid to make `feature_scaling` work
([details](models.md#rescaling-in-quantum-kernel-classifiers)).

## One file for the whole experiment

Write down what to run in a text file (TOML or JSON). Keep the file with your
results: running it again gives the same scores, and other people can check
them.

```toml
# experiment.toml
seeds = [0, 1, 2]
n_samples = 100
metrics = ["balanced_accuracy"]
results = "runs.csv"          # written next to this file

models = [
    "SVC",                                        # with its default grid
    { label = "rbf C=1", name = "SVC", params = { C = 1.0 }, grid = {} },
    { label = "quantum", name = "IQPKernelClassifier", grid = { C = [1, 10] } },
]
datasets = [
    "two_curves",
    { label = "4 features", name = "two_curves", params = { n_features = 4 } },
    # { csv = "mine.csv" },  # your own numbers, last column = class
]
```

Run it from the command line or from Python:

```bash
python -m qcml.bench --experiment experiment.toml --markdown
```

```python
from pathlib import Path

from qcml.bench import run_experiment, summarize

Path("experiment.toml").write_text("""
seeds = [0, 1]
n_samples = 60
models = ["SVC"]
datasets = ["two_curves"]
""")
print(summarize(run_experiment("experiment.toml")))
```

`params` fixes a setting; `grid` lists values to choose from by
cross-validation. The other keys are the arguments of `run_benchmark` below,
such as `task`, `cv`, `budget` or `backend`. A misspelled key is an error, not
ignored. With a `results` file, the settings and library versions are saved next
to it, and runs already done are not repeated.

## A report

`write_report` turns results into a folder with `report.md`: the score tables,
cost, a ranking when there are enough models and datasets, failed runs, and one
plot per dataset.

```python
from qcml.bench import load_results, run_benchmark, write_report

run_benchmark(
    ["SVC", "LinearSVC"],
    ["two_curves", "moons"],
    seeds=[0, 1, 2],
    results_path="runs.csv",
)
write_report("runs.csv", "report")  # plots=False without matplotlib
print(load_results("runs.csv")["best_params"][0])  # a dictionary again
```

On the command line, add `--report report`. The plots need
`pip install "qcml[viz]"`.

The CSV file and its `.meta.json` have a fixed format (the columns are listed
under [`load_results`](../reference/bench.md)), so other tools can rely on them.

## Several machines

A large benchmark can be split: every machine gets the same settings and its own
number, and writes its own results file. Nothing needs to connect the machines.

```bash
# on machine 1 of 3 (and 2/3, 3/3 on the others)
python -m qcml.bench --experiment experiment.toml --shard 1/3 --output part1.csv
```

Copy the CSV files and their `.meta.json` files to one place and join them:

```bash
python -m qcml.bench --merge part1.csv part2.csv part3.csv --output all.csv
```

or in Python, `merge_results([...], "all.csv")`. The merge stops if the files
were made with different settings, or a shard or run is missing. Scores are the
same as on one machine; times depend on each machine, so compare them with care.
(With a simulated noisy machine, the random measurement results depend on the
order of the runs, so those scores differ a little from a single-machine run.)

## Large grids: successive halving

A grid tries every combination of settings on all the training data.
`search="halving"` first tries them all on a small part, keeps the best third,
gives those three times more data, and repeats
([Jamieson and Talwalkar](https://arxiv.org/abs/1502.07943)). A small
round still holds every class, and at least 20 training samples per fold:

```python
from qcml.bench import run_benchmark

grid = {"C": [0.01, 0.1, 1, 10, 100, 1000], "gamma": [0.01, 0.1, 1, 10]}
results = run_benchmark(
    {"SVC": ("SVC", grid)},
    ["two_curves"],
    seeds=[0],
    n_samples=200,
    search="halving",
)
print(results[["test_score", "best_params", "n_settings"]])
```

It saves most for slow models with large grids, quantum kernels above all. It
can drop a setting that only does well with more data: with little data (a few
dozen samples) the first rounds are too small to judge, and the chosen settings
can be clearly worse than the full grid's. Compare both on a small case, and say
which search you used. `budget=` (try only some combinations, picked at random) works with both.

With very small datasets, halving uses the full grid when there are too few
samples for a first round, and a number of neighbours larger than a training
fold is left out of the grid (`n_settings` shows how many were tried).

## What a score costs

`cost=True` adds what each run needed, so a small gain in score can be weighed
against its price:

```python
from qcml.bench import run_benchmark, summarize

results = run_benchmark(
    ["SVC", "IQPKernelClassifier"],
    ["two_curves"],
    seeds=[0],
    n_samples=30,
    cv=2,
    backend="pennylane",
    cost=True,
)
table = summarize(results)
print(
    table[["model", "mean", "mean_fit_seconds", "circuit_runs", "n_qubits", "n_gates"]]
)
```

| Column | Meaning |
|---|---|
| `fit_seconds`, `predict_seconds` | Time for the whole run; time to score the test part |
| `peak_memory_mb` | How much the program's memory grew (Linux only) |
| `circuit_runs` | Circuits the model asked to run, one for each set of angles |
| `n_qubits`, `n_gates` | Size of the largest circuit |
| `shots` | Measurements used, on hardware or a noisy machine |

The circuit columns need a `backend`: a model's built-in simulation cannot be
watched, so they stay empty without one. A simulator gets an exact kernel from
one circuit per sample, while a real computer needs one per **pair** of samples,
so count on a hardware backend if that is the number you care about. Memory is
sampled, and memory left over from earlier runs is not counted again: treat it
as a rough figure. On the command line, add `--cost`.

## Noise, shots and real hardware

A real quantum computer makes errors (*noise*), and it gives no exact numbers:
each circuit is run a limited number of times (*shots*) and the results are
counted. `compare_backends` runs the same benchmark under each condition, so you
can see how much each model loses:

```python
from qcml.bench import compare_backends, noisy_backends, summarize, to_markdown
from qcml.noise import NoiseModel

backends = noisy_backends(
    {
        "shots only": None,
        "noisy": NoiseModel(depolarizing=0.05, readout=0.03),
    },
    shots=200,
)  # plus "ideal": exact, no noise
results = compare_backends(
    ["SVC", "IQPKernelClassifier"],
    ["two_curves"],
    backends,
    seeds=[0, 1],
    n_samples=30,
    cv=2,
)
print(to_markdown(summarize(results)))
```

Training and testing both run on the noisy machine. The column `affected` is
`False` for models that have no circuits to move, such as `SVC`. A few quantum
models cannot run on a backend; they are warned about, because their scores
would look immune to noise. To use a real computer, put a
[`HardwareBackend`](real-hardware.md) in the dictionary; its limit on shots
applies. Rankings and paired comparisons are made within one condition.

In an experiment file, add:

```toml
shots = 500
noise = { "shots only" = {}, noisy = { depolarizing = 0.05, readout = 0.03 } }
```

## Another backend

`backend=` runs the circuits of every quantum model on another **backend** (the
library that runs a circuit), for example `"qiskit"` or [your own](circuits.md).
Classical models run as usual, and the scores are the same as without it. It is
much slower than the default.

```python
from qcml.bench import run_benchmark

results = run_benchmark(
    ["SVC", "SeparableKernelClassifier"],
    ["linearly_separable"],
    seeds=[0],
    n_samples=40,
    backend="pennylane",
)
print(results[["model", "test_score"]])
```

On the command line: `python -m qcml.bench --backend qiskit`. With `GridSearch`,
put `"backend": ["qiskit"]` in the model's grid.

## Long runs

- `n_workers=4` runs 4 (model, dataset, seed) runs at the same time.
- `time_limit=600` stops a run after 10 minutes and marks it as failed. It is tried
  again when you continue from `results_path`.
- The results file is replaced in one step after each run, so a crash does not leave
  a half-written file. Run the same command again to continue.

Both options run the models in separate processes. In a script, define your own
model classes in an importable file or in the script itself.

## Learning curves

A learning curve shows the score for different numbers of training samples:

```python
from qcml.bench import learning_curve, summarize, to_markdown

results = learning_curve(
    ["SVC", "LinearSVC"],
    ["two_curves"],
    train_sizes=[20, 40, 75],
    seeds=range(5),
)
print(to_markdown(summarize(results)))
```

The test samples are the same for every size. `n_samples` (default 100) with
`test_size` (default 0.25) sets how many training samples there are at most.

## Comparing models across datasets

`compare(results, "A", "B")` compares two models on each dataset. Its `p_value`
says how surprising the difference would be if the two were equally good (small
means a real difference is likely). With several datasets, one small value can
appear by luck; `p_holm` corrects for that.

A large `p_value` does **not** show that two models are equally good: there may be
too few runs to see a difference. To show that they are equal in practice, say how
large a difference would not matter to you, for example 0.03 of accuracy:

```python
from qcml.bench import compare, run_benchmark

results = run_benchmark(["SVC", "LinearSVC"], ["linearly_separable"], seeds=range(8))
print(compare(results, "SVC", "LinearSVC", margin=0.03)["p_equivalent"])
```

If `p_equivalent` is small, the true difference is within that margin.

**Real datasets need one more setting.** A generator draws new samples for every
seed. A real dataset (`iris`, `wine`, `breast_cancer`, `digits`, or your own) has a
fixed set of samples, which every seed only splits in another way. The runs then
share samples, and an ordinary test reports differences that are not there. Give the
fraction of test samples to use a test that corrects for this (Nadeau and Bengio,
2003): `compare(results, "A", "B", resampled=0.25)`.

To compare three or more models over all datasets together, use `rank_models`:

```python
from qcml.bench import rank_models, run_benchmark

results = run_benchmark(
    ["SVC", "LinearSVC", "MLPClassifier"],
    ["linearly_separable", "two_curves", "hidden_manifold", "hyperplanes"],
    seeds=range(5),
)
ranking = rank_models(results)
print(ranking.ranks)  # average rank, 1 is best
print(ranking.friedman_p)  # is there any difference at all?
print(ranking.critical_difference)  # ranks further apart than this differ
```

For a cost, such as `rank_models(results, metric="fit_seconds")`, the smallest value
gets rank 1.

Read the pairs only if `friedman_p` is small. These tests are rough with fewer than
about 10 datasets (qcml warns you).

## Results on disk

One CSV is written per model and dataset:

```
results/SVC-default_dataset_best-hypa.csv
```

sorted from best to worst, with the parameters, scores and times. The file
name uses the dataset's `name` when you pass `datasets=`, and
`experiment_name` otherwise. Combine many files with
`qcml.utils.storage.merge_csv_files`.

```python
import pandas as pd

search.run(datasets=[{"name": "curves_d3", "X": X1, "y": y1}])
df = pd.read_csv("results/SVC-curves_d3_best-hypa.csv")
df.head()
```

## Resuming and parallel runs

- **Resume.** With `datasets=`, a model and dataset whose CSV already exists is
  skipped with a warning, if the data, grid, `cv`, split and seed are unchanged
  (they are recorded in a `.fingerprint` file next to the CSV). Otherwise it is
  run again and the old CSV is renamed to `.csv.old`. Delete the file to run an
  unchanged search again. For checkpoints inside one long
  search, see `qcml.bench.save_checkpoint` and `load_checkpoint`.
- **Parallel.** `n_jobs=4` evaluates 4 combinations at once with joblib;
  `n_jobs=-1` uses every CPU. Do not combine this with models that already
  use all cores (JAX does by default); set `XLA_FLAGS` or lower `max_vmap`.
  The results are the same as with `n_jobs=1`.
- **Errors.** By default the search stops at the first failing combination.
  `error_stop=False` logs it and continues; `error_traceback=True` logs the
  traceback.
- **Progress.** Use `logging.basicConfig(level=logging.INFO)` in your script
  to see it. qcml does not configure logging itself.

## Reading results fairly

- One split is one sample. Repeat with several seeds and report mean and
  spread.
- Differences smaller than the spread across seeds mean nothing.
- Give every model a grid of similar effort.
- Report the classical baseline next to every quantum result.
- State the number of qubits and the simulator: these are **exact**
  simulations without noise.
