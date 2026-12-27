# Compare models in one command

`qcml.bench.run_benchmark` answers a simple question: **which model works best on which
dataset, and how much does the answer change from run to run?**

For every dataset and every seed it does the following:

1. Generates the data with that seed and splits it into a training part and a test part.
2. Lets each model choose its settings (for example `C`) by cross-validation on the
   **training part only**. Cross-validation means: split the training part into `cv`
   folds, train on all but one fold, check on the left-out fold, and repeat.
3. Refits the best settings on the whole training part and scores the model **once**
   on the test part.

The test part never influences any choice, so the scores are fair. The seed changes the
data, the split and the model's `random_state`, so the whole run is reproducible.

## From the command line

```bash
python -m qcml.bench --models SVC IQPKernelClassifier \
    --datasets linearly_separable two_curves --seeds 3
```

After installing `qcml` you can also call it `qcml-benchmark`. A real run of the command
above (about 12 seconds) printed:

```text
           dataset               model test accuracy  n_runs  n_failed
linearly_separable                 SVC 1.000 ± 0.000       3         0
linearly_separable IQPKernelClassifier 0.987 ± 0.023       3         0
        two_curves                 SVC 0.667 ± 0.189       3         0
        two_curves IQPKernelClassifier 0.613 ± 0.220       3         0
```

"mean ± std" is the average test accuracy over the seeds and the sample standard
deviation. With only 3 seeds the std is large and itself uncertain: use 10 or more seeds
before you claim that one model beats another.

Useful options: `--n-samples` (points per dataset, default 100), `--cv` (folds, default
3), `--n-jobs` (parallel jobs), `--output runs.csv` (save one row per run) and `-v`
(print progress). Datasets: `linearly_separable`, `two_curves`, `hidden_manifold`,
`hyperplanes`. Models: any name in `qcml.models`.

## From Python

```python
from qcml.bench import run_benchmark, summarize

results = run_benchmark(
    models={
        "SVC": ("SVC", {"C": [1, 10, 100]}),  # name + grid to search
        "IQP": ("IQPKernelClassifier", {"C": [10, 100]}),
    },
    datasets={"lines": ("linearly_separable", {"n_features": 2, "margin": 0.1})},
    seeds=range(5),
    n_samples=80,
    cv=3,
)
print(summarize(results))  # one row per dataset and model: mean, std, n_runs, ...
print(results.head())  # one row per run, with best_params and fit_seconds
```

A model can be a name from `qcml.models`, a scikit-learn estimator, or a pair
`(name_or_estimator, param_grid)`. If you give only a name, a small default grid is used
when one exists (`SVC`, `IQPKernelClassifier`, `LinearSVC`, `MLPClassifier`); otherwise
the model runs with its defaults.

## Is the difference real? A paired comparison

Both models see the same data and the same split for each seed, so their scores come in
pairs. `compare` looks at the difference inside each pair and runs a Wilcoxon
signed-rank test (a test on the signs and sizes of those differences; a small
p-value means the difference is unlikely to be luck):

```bash
python -m qcml.bench --models SVC IQPKernelClassifier --datasets two_curves \
    --seeds 8 --compare SVC IQPKernelClassifier
```

```text
   dataset  mean_diff  wins_a  wins_b  ties  n_pairs  p_value
two_curves      0.075       7       1     0        8   0.0625
```

SVC won 7 of 8 pairs, and the p-value is still above 0.05, so 8 seeds are not enough to
call it. With `n` pairs the smallest possible p-value is `2 / 2**n`: you need at least 6
seeds to be able to reach 0.05 at all, and more when the gap is small.
In Python: `compare(results, "SVC", "IQP")`.

## A table for your paper

`--markdown` (or `to_markdown(summarize(results))`) prints datasets in rows and models in
columns, with the best mean in each row in bold:

```text
| dataset | SVC | IQPKernelClassifier |
|---|---|---|
| two_curves | **0.765 ± 0.139** | 0.690 ± 0.148 |
| linearly_separable | **0.995 ± 0.014** | 0.975 ± 0.037 |
```

## Stop and continue

Give `--output runs.csv` (or `results_path="runs.csv"`). The table is saved after every
run. If you start the same command again, runs that already finished are skipped, so a
crash or a closed laptop costs only the run in progress. The settings are saved next to
the file (`runs.meta.json`), and continuing with different ones is an error.

## Your own data

```python
from sklearn.datasets import make_moons

X, y = make_moons(60, noise=0.1, random_state=0)


def my_function(n_samples, random_state):
    return make_moons(n_samples, noise=0.3, random_state=random_state)


results = run_benchmark(
    ["SVC"],
    {
        "my data": (X, y),  # fixed arrays: the seed changes the split
        "my generator": my_function,  # f(n_samples, random_state) -> (X, y)
    },
    seeds=range(5),
)
```

From the command line: `--csv-data data.csv` (comma-separated numbers, no header, label
in the last column). There must be exactly two classes; they are renamed to -1 and 1.

## More metrics than accuracy

Accuracy hides a lot when classes are unbalanced. Ask for more with `metrics`; each adds
a column `test_<name>` computed on the held-out part (the settings are still chosen with
`scoring`):

```bash
python -m qcml.bench --models SVC --datasets two_curves --seeds 5 \
    --metrics balanced_accuracy f1 roc_auc
```

In Python: `run_benchmark(..., metrics=("balanced_accuracy", "f1", "roc_auc"))`, then
`summarize(results, metric="test_f1")`. The full list (19 metrics, any scikit-learn scoring name also works) is in [Metrics](metrics.md). A metric a
model cannot give is `NaN` for that model: `roc_auc` needs scores or probabilities
(`SVC` gives scores; `IQPKernelClassifier` gives probabilities).

## What happens when a model fails

A run that raises an error does not stop the benchmark. It is logged, kept in the table
with `NaN` scores and the error text in the `error` column, and counted in `n_failed`.
Check `n_failed` before you read the means.

## Choosing grids

Quantum kernel models can score much lower than an RBF SVM with default settings,
mainly because `C` is too small for them. Give them a grid with larger `C` (see
[Troubleshooting](troubleshooting.md)). For large studies with many kernels, resuming
and saved checkpoints, use [`GridSearch`](benchmarking.md) instead.
