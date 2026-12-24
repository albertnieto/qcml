# Image networks (hybrid and quantum)

`qcml.nn` holds neural networks for images in which some or all of the work is
done by a quantum circuit (simulated with PennyLane, trained with PyTorch).
They are the models of
[Lozano-Cruz et al. (arXiv:2506.20355)](https://arxiv.org/abs/2506.20355).

```bash
pip install "qcml[nn,datasets]"
```

## The pieces

A quantum circuit here has three parts. The **encoding** loads numbers into the
qubits, the **ansatz** is the part with trainable angles, and the
**measurement** reads numbers out. You pick each by name.

| Part | Names |
| --- | --- |
| encoding | `angle_x`, `angle_y`, `angle_z`, `amplitude`, `iqp`, `nqe`, `ring`, `waterfall`, `qaoa_x`, `qaoa_y`, `qaoa_z` |
| ansatz (inside a hybrid) | `none`, `full`, `ring`, `nq` |
| ansatz (whole classifier) | `qcnn`, `one_kernel`, `two_kernels`, `two_design` |
| measurement | `x`, `y`, `z`; for `pure` models `z`, `paulis`, `histogram` |
| pixel order (`pure`) | `flat`, `random`, `square`, `vertical_horizontal` |

There are three architectures:

- `hqnn_parallel`: classical convolutions, then many small circuits side by side.
- `hqnn_quanv`: a small circuit slid over the image, then a classical convolution.
- `pure`: one circuit for the whole image (amplitude encoding only).

## One model

```python
import numpy as np
from qcml.nn import ImageClassifier

X = np.random.default_rng(0).random((8, 3 * 16 * 16), dtype=np.float32)
y = np.arange(8) % 2

model = ImageClassifier(
    "pure",
    encoding="amplitude",
    ansatz="two_kernels",
    model_params={"ordering": "square"},
    epochs=1,
)
model.fit(X, y)
model.predict(X)
model.n_parameters_
```

`ImageClassifier` follows scikit-learn's `fit` / `predict`, so it also works in
[`GridSearch`](benchmarking.md). Pass `X_val` and `y_val` to `fit` to stop early.

## Many combinations

`qcml.nn.sweep` trains every combination with early stopping and writes one CSV
row per run, including the learning curve. Run it again after an interruption
and it continues.

```python
from qcml.nn import sweep

table = sweep(
    {"encoding": ["angle_x", "iqp"], "model_params": [{"n_qubits": 4}]},
    X[:4],
    y[:4],
    X[4:],
    y[4:],
    "results/sweep.csv",
    ImageClassifier(epochs=1),
)
table[["encoding", "best_val_accuracy"]]
```

## Reproducing the paper

Load the images with `qcml.data.images.load_eurosat_rgb(..., download=True)`,
split them, and give your grid to `sweep`. The script that does this for the
paper's three studies lives with the paper's code, in
[QML-Satellite-Image-Classification](https://github.com/uriballo/QML-Satellite-Image-Classification).

The original code there does not behave exactly as the paper describes. By default qcml follows the
description. `as_published=True` follows the code:

| Where | Original code (`as_published=True`) | Default in qcml |
| --- | --- | --- |
| `hqnn_quanv`, circuit angles | random and never trained | trained |
| `hqnn_quanv`, circuit output | reshaped so that qubits, colours and positions are mixed | one channel per colour and qubit |
| `hqnn_quanv`, first dense layer | never trained, also in the classical baseline | trained |
| `qaoa_*` encodings | new random weights at every evaluation | fixed by the seed |
| `none` ansatz | gates drawn again at every evaluation, no gradient | gates fixed by the seed, trained |

So the two modes give different numbers, and only `as_published=True` can be
expected to resemble the published ones. Even then, exact values are not
expected: the original runs did not fix every random seed. The pixel order,
encodings and ansatze give the same quantum states as the original code.
