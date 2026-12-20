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
| `04_simulator.py` | Bell and GHZ states with the simulator | <1 s |
| `05_kernel_features.py` | Kernels as feature maps, searched with `GridSearch` | ~7 s |
| `07_custom_quantum_kernel.py` | Your own circuit, trained with kernel-target alignment, chosen measurements | ~9 s |
| `06_kernel_comparison.py` | Alignment, complexity and geometric difference of two kernels | ~3 s |

## 01: quantum kernels with an SVM

```python
--8 < --"examples/01_quantum_kernel_svm.py"
```

Output (one possible run):

```text
RBF kernel             test accuracy: 1.00
IQP fidelity kernel      test accuracy: 0.90
projected quantum kernel test accuracy: 1.00
```

## 02: a fair comparison

```python
--8 < --"examples/02_quantum_vs_classical.py"
```

## 03: a variational model

```python
--8 < --"examples/03_variational_model.py"
```

## 04: the simulator

```python
--8 < --"examples/04_simulator.py"
```

## 05: kernel features

```python
--8 < --"examples/05_kernel_features.py"
```
