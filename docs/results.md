# Benchmark results

This page shows one benchmark of seven kernel models (four classical, three quantum) on four
synthetic datasets, 20 seeds each. Everything here is produced by one script, so you can repeat it:

```bash
python tools/benchmark_study.py results/ --seeds 20 --n-samples 200
```

(roughly 10 to 20 minutes on 4 CPU cores; `results/runs.csv` is saved after every run, so the
script can be stopped and started again.) The code to read this page's tables is
`qcml.bench.run_benchmark`; see [Compare models](guides/compare-models.md).

## What was measured

- **Datasets** (200 points each, the generators of `qcml.data` with the default settings of
  the runner): `linearly_separable` (2 features), `two_curves` (2 features, degree 3),
  `hidden_manifold` (4 features, manifold dimension 2) and `hyperplanes` (4 features,
  3 hyperplanes of dimension 2).
- **Protocol:** for every seed, 25 % of the points are held out. Each model chooses its
  settings by 3-fold cross-validation on the other 75 % only, is refit on all of that
  part, and is scored once on the held-out points. The seed sets the data, the split and
  the model's `random_state`.
- **Models and the settings they searched:**

| Model | Grid searched |
| --- | --- |
| SVC (RBF) | `C` in 0.1, 1, 10, 100 and `gamma` in "scale", 0.1, 1 |
| SVC (linear) | `C` in 0.1, 1, 10, 100 |
| IQP kernel (`IQPKernelClassifier`) | `C` as above, `repeats` in 1, 2 |
| Projected quantum kernel (`ProjectedQuantumKernel`) | `C` as above, `gamma_factor` in 0.1, 1, 10 |
| Separable kernel (`SeparableKernelClassifier`) | `C` as above, `encoding_layers` in 1, 2 |
| SVC (Matern) (`SVCCustom`) | `C` as above, `length_scale` in 0.3, 1, 3 (`nu` = 1.5) |
| SVC (rational quadratic) (`SVCCustom`) | `C` as above, `length_scale` in 0.3, 1, 3 (`alpha` = 1) |

Cross-validation is stratified (equal class shares in every fold) for all models.

The quantum models are simulated on a classical computer; no quantum hardware is involved.

## Test accuracy (mean ± standard deviation over 20 seeds)

The best mean in each row is in bold.

| dataset | SVC (RBF) | SVC (linear) | IQP kernel | Projected quantum kernel | Separable kernel | SVC (Matern) | SVC (rational quadratic) |
|---|---|---|---|---|---|---|---|
| linearly_separable | 0.997 ± 0.007 | **1.000 ± 0.000** | 0.994 ± 0.011 | 0.864 ± 0.051 | 0.996 ± 0.008 | 0.995 ± 0.009 | 0.995 ± 0.009 |
| two_curves | 0.819 ± 0.104 | 0.544 ± 0.117 | 0.751 ± 0.111 | 0.839 ± 0.080 | 0.704 ± 0.120 | **0.846 ± 0.065** | 0.846 ± 0.081 |
| hidden_manifold | **0.970 ± 0.034** | 0.963 ± 0.043 | 0.964 ± 0.032 | 0.902 ± 0.060 | 0.969 ± 0.026 | 0.961 ± 0.041 | 0.969 ± 0.036 |
| hyperplanes | 0.928 ± 0.034 | 0.846 ± 0.089 | 0.896 ± 0.057 | 0.907 ± 0.060 | 0.882 ± 0.078 | 0.932 ± 0.038 | **0.936 ± 0.030** |

`hyperplanes` has 19 seeds: for seed 8 the generator cannot make a valid dataset
("Only 90 candidate points in one class, 100 needed"), so that seed is a failed run for
all models and is left out of the means (the runner reports it instead of stopping).

## Is a difference real?

Each quantum model against the RBF SVM, with the paired Wilcoxon test of
[`compare`](guides/compare-models.md) (`mean_diff` is quantum minus RBF; wins are
counted over the paired seeds). A p-value below 0.05 is marked ✔. Twelve tests were run,
so one or two p-values just under 0.05 could happen by chance; the smaller ones are
more trustworthy.

The two new classical kernels (Matern, rational quadratic) were also compared with RBF:
none of those eight differences is significant (the largest is +0.027 on `two_curves`,
p = 0.11 and 0.15).

| Model vs SVC (RBF) | dataset | mean_diff | wins / losses / ties | p-value | |
|---|---|---|---|---|---|
| IQP kernel | linearly_separable | −0.003 | 1 / 3 / 16 | 0.257 | |
| IQP kernel | two_curves | −0.068 | 3 / 13 / 4 | 0.010 | ✔ worse |
| IQP kernel | hidden_manifold | −0.006 | 4 / 8 / 8 | 0.336 | |
| IQP kernel | hyperplanes | −0.033 | 5 / 10 / 4 | 0.025 | ✔ worse |
| Projected quantum kernel | linearly_separable | −0.133 | 0 / 20 / 0 | 0.00009 | ✔ worse |
| Projected quantum kernel | two_curves | +0.020 | 14 / 6 / 0 | 0.349 | |
| Projected quantum kernel | hidden_manifold | −0.068 | 1 / 17 / 2 | 0.0002 | ✔ worse |
| Projected quantum kernel | hyperplanes | −0.021 | 8 / 9 / 2 | 0.197 | |
| Separable kernel | linearly_separable | −0.001 | 0 / 1 / 19 | 0.317 | |
| Separable kernel | two_curves | −0.115 | 3 / 16 / 1 | 0.003 | ✔ worse |
| Separable kernel | hidden_manifold | −0.001 | 3 / 5 / 12 | 0.570 | |
| Separable kernel | hyperplanes | −0.046 | 7 / 11 / 1 | 0.020 | ✔ worse |

## Trainable models on the realsv simulator

These four models run on [realsv](guides/realsv.md), which is **not publicly available
yet**, so you cannot repeat this part for now. With access:

```bash
python tools/benchmark_study.py results-realsv/ --realsv
```

Same datasets, seeds and protocol. Settings searched: variational and re-uploading
classifiers: `n_layers` in 2, 4 and `learning_rate` in 0.05, 0.1; kitchen sinks:
`n_episodes` in 10, 30 and `C` in 1, 10; aligned kernel: `C` in 1, 10 with 10 training
iterations. The last grid is smaller than the others because training is slow.

| dataset | SVC (RBF) | Variational (realsv) | Re-uploading (realsv) | Kitchen sinks (realsv) | Aligned kernel (realsv) |
|---|---|---|---|---|---|
| linearly_separable | 0.997 ± 0.007 | 0.989 ± 0.018 | 0.996 ± 0.010 | 0.994 ± 0.011 | **0.999 ± 0.004** |
| two_curves | **0.819 ± 0.104** | 0.647 ± 0.115 | 0.692 ± 0.093 | 0.780 ± 0.105 | 0.651 ± 0.099 |
| hidden_manifold | **0.970 ± 0.034** | 0.919 ± 0.058 | 0.953 ± 0.046 | 0.966 ± 0.033 | 0.935 ± 0.045 |
| hyperplanes | 0.928 ± 0.034 | 0.863 ± 0.051 | 0.898 ± 0.048 | **0.935 ± 0.043** | 0.849 ± 0.096 |

Against the RBF SVM, 10 of these 16 comparisons are significantly worse and none is
significantly better (paired Wilcoxon, p < 0.05). The closest is quantum kitchen sinks,
significantly worse only on `two_curves`; its higher mean on `hyperplanes` (+0.006) has
p = 0.73. The aligned kernel, which trains feature scales to maximise kernel-target
alignment, scored low on `two_curves` and `hyperplanes`: a higher alignment on the
training data did not mean better predictions here.

## What you can and cannot conclude

- **On these datasets no quantum kernel model is reliably better than a tuned RBF SVM.**
  The only row where a quantum model has the higher mean (projected kernel on
  `two_curves`, +0.020) has a p-value of 0.35: that is a tie, not a win. In 6 of the 12 comparisons the RBF SVM is significantly better.
- The datasets are small, synthetic and low-dimensional (2 to 4 features, 200 points) and
  most are easy for a classical kernel. This is data on which a classical kernel is expected to do well, so
  it says nothing about data that is built to be hard for classical kernels (see
  [Compare kernels](guides/kernel-analysis.md)).
- The data was not rescaled. Quantum feature maps put each feature into a rotation
  angle, so the range of the features matters a lot (see
  [Troubleshooting](guides/troubleshooting.md)). The poor result of the projected kernel
  on `linearly_separable` (points in [−1, 1]) may partly come from this. A different
  scaling or wider grids could change the ranking between the quantum models.
- Cross-validation chose among 4 to 12 settings per model, with the same 3 folds for
  every model. A larger search could help any of the models.
- Time: the quantum kernel models typically took 0.4 to 1.2 s per run (search and final
  fit included; at most 2.8 s) against about 0.1 s for the classical kernels, on a simulator
  with 2 to 5 qubits.
