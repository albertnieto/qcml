# Tutorial: your first benchmark

In this tutorial you compare one classical model and two quantum models on a
synthetic dataset, and read the result correctly. It takes about 10 seconds
to run on a laptop. The complete script is
[`examples/02_quantum_vs_classical.py`](https://github.com/albertnieto/qcml/blob/main/examples/02_quantum_vs_classical.py).

## 1. The question

You want to know: *on this kind of data, does a quantum kernel model classify
better than a classical support vector machine?*

To answer it fairly, every model must:

- get its own good settings (a badly tuned classical model is not a fair
  opponent);
- have its settings chosen **without** looking at the data used for the final
  score (otherwise the score is too optimistic);
- be scored on the same held-out data as the others.

`GridSearch` with `cv=` does all three.

## 2. The data

```python
from qcml.data import generate_two_curves

X, y = generate_two_curves(
    n_samples=80, n_features=3, degree=3, offset=0.1, noise=0.01, random_state=1
)
```

This creates 80 points in 3 dimensions. Each class lies along a curve, and the
two curves are close to each other (`offset=0.1`). A higher `degree` makes the
curves bend more and the task harder. The labels are `-1` and `1`, which is
what the quantum models expect. See [Datasets](../guides/datasets.md) for the
other generators.

## 3. The models and their settings

```python
from sklearn.svm import SVC

from qcml.models import IQPKernelClassifier, ProjectedQuantumKernel

param_grid = {
    SVC: {"C": [0.1, 1, 10], "gamma": [0.1, 1, 10]},
    IQPKernelClassifier: {"C": [0.1, 1, 10], "repeats": [1, 2]},
    ProjectedQuantumKernel: {"C": [0.1, 1, 10], "gamma_factor": [0.1, 1, 10]},
}
```

- `SVC` is scikit-learn's support vector machine with the RBF kernel, the
  classical baseline. `C` controls how strongly it fits the training data;
  `gamma` controls how quickly similarity falls with distance.
- `IQPKernelClassifier` is an SVM whose kernel is the overlap of IQP quantum
  states (Havlíček et al., 2019). `repeats` is the number of times the
  encoding circuit is applied.
- `ProjectedQuantumKernel` is an SVM with the projected quantum kernel of
  Huang et al. (2021). `gamma_factor` multiplies its bandwidth.

Each model gets its own grid: the search tries every combination in it
(9, 6 and 9 combinations here).

## 4. The search

```python
from qcml.bench import GridSearch

search = GridSearch(
    classifiers=[SVC, IQPKernelClassifier, ProjectedQuantumKernel],
    param_grid=param_grid,
    cv=3,
    split_ratio="75/25",
    random_state=0,
    results_path="results/two_curves",
)
search.run(X=X, y=y)
```

What happens, step by step:

1. `split_ratio="75/25"` puts 25 % of the data aside as the **test set** (20
   points). Nothing in the search sees it.
2. For each model and each combination of settings, `cv=3` runs **3-fold
   cross-validation** on the other 60 points: the 60 points are cut into 3
   groups with the same class balance; the model is trained on two groups and
   scored on the third, three times. The mean of the three scores is the
   combination's score.
3. For each model, the combination with the best mean score is trained again
   on all 60 points and scored **once** on the 20 test points.
4. The score of every combination is written to
   `results/two_curves/<model>-default_dataset_best-hypa.csv`.

`random_state=0` fixes the split and the folds, so you get the same result
every time.

## 5. The result

```python
summary = search.summary_frame()
print(summary[["classifier", "best_params", "score", "test_accuracy"]])
```

```text
               classifier                   best_params     score  test_accuracy
0                     SVC         {'C': 10, 'gamma': 1}  0.850000            1.0
1     IQPKernelClassifier       {'C': 10, 'repeats': 1}  0.850000            0.9
2  ProjectedQuantumKernel  {'C': 10, 'gamma_factor': 1}  0.816667            0.9
```

- `score` is the mean cross-validation accuracy of the best settings. It was
  used to choose the settings, so it is slightly optimistic.
- `test_accuracy` is the accuracy on the 20 test points. **This is the number
  to report.**

## 6. Read it with care

With 20 test points, one point is 5 % of accuracy. The difference between
1.0 and 0.9 is two points. That is not enough to say that one model is
better. Before you draw a conclusion:

- **Repeat with other seeds.** Change `random_state` in the generator and in
  `GridSearch` (for example 0 to 9) and look at the mean and spread of
  `test_accuracy`.
- **Use more data** if you can; the uncertainty shrinks as the test set grows.
- **Look at the spread across folds.** Each row of the CSV has
  `accuracy_std` and `fold_accuracies`. If the folds disagree a lot, the
  setting is unstable.
- **Vary the difficulty.** Run the same search for several values of
  `degree` (or `n_features`) to see whether one model degrades faster.
- **Check the grid edges.** Here all three models chose the largest `C`
  (10). The best value may be outside the grid; try `C` up to 100 or 1000.

A loop over seeds looks like this:

```python
import numpy as np

scores = {}
for seed in range(10):
    X, y = generate_two_curves(80, 3, 3, 0.1, 0.01, random_state=seed)
    search = GridSearch(
        classifiers=[SVC, IQPKernelClassifier],
        param_grid=param_grid,
        cv=3,
        random_state=seed,
        results_path=f"results/seed_{seed}",
    )
    search.run(X=X, y=y)
    for row in search.summary_:
        scores.setdefault(row["classifier"], []).append(row["test_accuracy"])

for name, values in scores.items():
    print(f"{name}: {np.mean(values):.3f} ± {np.std(values):.3f}")
```

```text
SVC: 0.863 ± 0.118
IQPKernelClassifier: 0.800 ± 0.121
```

Over 10 seeds, the two models differ by 0.06 in mean test accuracy, while
each one varies by about 0.12 from seed to seed. With this little data, the
data does not show that either model is better. A single run could easily
have shown the opposite order.

## Next steps

- [Benchmarking](../guides/benchmarking.md): many datasets at once, kernel
  feature maps, resuming, parallel runs, reading the CSV files.
- [Models](../guides/models.md): the other 22 quantum models.
- [Kernels](../guides/kernels.md): what each kernel computes.
