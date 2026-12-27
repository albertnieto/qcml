# Reference results

A fixed benchmark whose scores are saved, so that anyone can check them, and so
that a change in qcml that moves a score is noticed. It is **small**: 100
generated samples per dataset and 5 seeds, on an exact simulator. Do not read it
as evidence that one kind of model beats another in general.

Test accuracy, mean ± std over the 5 seeds (best of each row in bold):

| dataset | SVC | LinearSVC | MLPClassifier | IQPKernelClassifier | ProjectedQuantumKernel | SeparableKernelClassifier | QuantumKitchenSinks |
|---|---|---|---|---|---|---|---|
| linearly_separable | **1.000 ± 0.000** | **1.000 ± 0.000** | **1.000 ± 0.000** | 0.992 ± 0.018 | 0.688 ± 0.121 | 0.992 ± 0.018 | 0.992 ± 0.018 |
| moons | **0.992 ± 0.018** | 0.880 ± 0.063 | **0.992 ± 0.018** | 0.896 ± 0.036 | 0.840 ± 0.094 | 0.880 ± 0.057 | 0.984 ± 0.022 |
| xor | **0.944 ± 0.067** | 0.544 ± 0.146 | 0.936 ± 0.067 | **0.944 ± 0.083** | 0.800 ± 0.085 | 0.792 ± 0.087 | **0.944 ± 0.088** |
| two_curves | 0.744 ± 0.171 | 0.504 ± 0.134 | **0.840 ± 0.094** | 0.648 ± 0.178 | 0.760 ± 0.172 | 0.536 ± 0.108 | 0.808 ± 0.121 |
| hidden_manifold | 0.968 ± 0.033 | 0.952 ± 0.066 | 0.952 ± 0.066 | 0.936 ± 0.036 | 0.896 ± 0.046 | 0.960 ± 0.040 | **0.984 ± 0.022** |
| hyperplanes | 0.936 ± 0.054 | 0.880 ± 0.063 | **0.952 ± 0.033** | 0.904 ± 0.061 | 0.880 ± 0.049 | 0.904 ± 0.036 | 0.928 ± 0.052 |

With 25 test samples, one sample is 0.04 of accuracy, and many of the
differences above are smaller than the spread between seeds.

## Check it yourself

Get the [repository](https://github.com/albertnieto/qcml), install it, and run:

```bash
python tools/check_reference.py                    # about 5 minutes
python tools/check_reference.py --datasets moons   # a part
```

It reruns the benchmark and lists every run whose test score differs from the
saved one. The [experiment file](https://github.com/albertnieto/qcml/blob/main/benchmarks/reference.toml), the
[scores](https://github.com/albertnieto/qcml/blob/main/benchmarks/reference_results.csv) and the
[library versions used](https://github.com/albertnieto/qcml/blob/main/benchmarks/reference_results.meta.json) are in the
repository. Other library versions or processors can move a score by a sample or
two; `--tolerance 0.081` accepts that.
