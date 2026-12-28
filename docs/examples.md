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

<!-- fmt: on -->
