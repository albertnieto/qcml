# Examples

Complete, runnable scripts in the
[`examples/`](https://github.com/albertnieto/qcml/tree/main/examples)
folder. They are run in the test suite, so they always work with the current
code. Run one with `python examples/01_quantum_kernel_svm.py`.

| Script | What it shows | Time |
| --- | --- | --- |
| `01_quantum_kernel_svm.py` | An SVM with quantum kernels compared with RBF | ~6 s |
| `02_quantum_vs_classical.py` | A fair comparison of three models with cross-validation | ~10 s |
| `03_variational_model.py` | Training a variational model, loss history, probabilities | ~10 s |
| `04_circuits.py` | Bell and GHZ states: describe a circuit and simulate it | <1 s |
| `05_kernel_features.py` | Kernels as feature maps, searched with `GridSearch` | ~7 s |
| `06_kernel_comparison.py` | Alignment, complexity and geometric difference of two kernels | ~3 s |
| `07_custom_quantum_kernel.py` | Your own circuit, trained with kernel-target alignment, chosen measurements | ~9 s |
| `08_search_and_phase.py` | Grover search, phase and amplitude estimation, Trotter time evolution | ~4 s |
| `09_matrix_methods.py` | Block encoding, QSVT and a quantum walk | ~4 s |
| `10_instance_hardness.py` | Hard optimization instances: greedy search and QAOA on each family | ~80 s |

<!-- The formatter would add spaces inside the include lines and break them. -->
<!-- fmt: off -->

## 01: quantum kernels with an SVM

```python
--8<-- "examples/01_quantum_kernel_svm.py"
```

Output (one possible run):

```text
RBF kernel             test accuracy: 1.00
IQP fidelity kernel      test accuracy: 0.90
projected quantum kernel test accuracy: 1.00
```

## 02: a fair comparison

```python
--8<-- "examples/02_quantum_vs_classical.py"
```

## 03: a variational model

```python
--8<-- "examples/03_variational_model.py"
```

## 04: circuits

```python
--8<-- "examples/04_circuits.py"
```

## 05: kernel features

```python
--8<-- "examples/05_kernel_features.py"
```

## 06: comparing two kernels

```python
--8<-- "examples/06_kernel_comparison.py"
```

## 07: your own quantum kernel

```python
--8<-- "examples/07_custom_quantum_kernel.py"
```

## 08: search, phases and time evolution

```python
--8<-- "examples/08_search_and_phase.py"
```

## 09: block encoding, QSVT and a quantum walk

```python
--8<-- "examples/09_matrix_methods.py"
```

## 10: how hard are the instances?

The families are explained in [Hard optimization instances](guides/instance-hardness.md).

```python
--8<-- "examples/10_instance_hardness.py"
```

Output (after the list of families):

```text
descents for 99% success, by number of qubits
family                         8      10      12      14      16
maximum_independent_set        4       5       7       8      11
number_partitioning           30      84     284     898    2535
market_split                   -     155       -       -       -
labs                           2       6      59      19      89
xorsat_3regular               55      94     135     217     305
wishart                       18      56      99     285     933
random_ksat                    7      13      14      20      20
maxcut_regular                 2       3       6       7      13
portfolio                     36      74     163     350     690
sherrington_kirkpatrick        5       6       9       7      10

10 qubits: chance of an optimal answer, and the annealing gap
family                    random     p=1     p=3     gap
maximum_independent_set   0.0039  0.0341  0.1540  0.2975
number_partitioning       0.0020  0.0042  0.0058  0.0000
market_split              0.0010  0.0024  0.0042  0.0002
labs                      0.0391  0.0907  0.0604  0.7341
xorsat_3regular           0.0010  0.0158  0.0335  0.2053
wishart                   0.0020  0.0057  0.0139  0.0027
random_ksat               0.0029  0.0401  0.2017  0.5192
maxcut_regular            0.0059  0.1257  0.5283  1.3764
portfolio                 0.0010  0.0024  0.0040  0.0094
sherrington_kirkpatrick   0.0020  0.0345  0.1320  0.2150
```

<!-- fmt: on -->
