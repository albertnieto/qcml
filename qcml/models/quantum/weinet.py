# Copyright 2024 Xanadu Quantum Technologies Inc.
# Modified by Albert Nieto, 2024.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""WeiNet: a quantum model for scikit-learn.

Source: adapted from XanaduAI/qml-benchmarks, commit 95e5a07e8e9e75ba7e24e67fb32b030112a1309a,
``src/qml_benchmarks/models/weinet.py``, class ``WeiNet``.
Differs: the circuit is a qcml :class:`~qcml.circuits.Circuit`, run on qcml's own simulator
or another backend (``backend``); PennyLane and JAX are used only when asked for
(``qnode_kwargs`` defaults to None).
"""

from math import ceil, log2

import numpy as np
from scipy.special import expit, softmax

from qcml.circuits import Circuit
from qcml.models.quantum._base import image_size
from qcml.models.quantum._circuit_model import (
    CircuitClassifier,
    NoCircuit,
    _Compiled,
    _Simulated,
)
from qcml.utils import random

_FILTER_MASKS = {
    "edge_detect": [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]],
    "smooth": [
        [1 / 13, 1 / 13, 1 / 13],
        [1 / 13, 5 / 13, 1 / 13],
        [1 / 13, 1 / 13, 1 / 13],
    ],
    "sharpen": [
        [-2 / 16, -2 / 16, -2 / 16],
        [-2 / 16, 2, -2 / 16],
        [-2 / 16, -2 / 16, -2 / 16],
    ],
}


def _filter_mask(filter_name):
    """Return the 3x3 filter mask of Wei et al. Eq. 19 for ``filter_name``."""
    if filter_name not in _FILTER_MASKS:
        raise ValueError(
            f"Unknown filter_name {filter_name!r}; use one of {sorted(_FILTER_MASKS)}."
        )
    return np.array(_FILTER_MASKS[filter_name])


class WeiNet(CircuitClassifier):
    """
    Quantum convolutional neural network from https://arxiv.org/abs/2104.06918v3  (see fig 2 of plots)

    The model has two registers: the ancilliary register and the work register. The ancilliary register is used to
    parameterise a 4 qubit state which in turn controls a number of unitaries that act on the work register, where
    the data is encoded via amplitude encoding.

    The qubits with index -1 and height-1 are then traced out, which is equivalent to a type of pooling. All single
    and double correlators <Z> and <ZZ> are measured, and a linear model on these values is used for classification.

    The plots does not specify the loss: we use the binary cross entropy.

    The input data X should have shape (dataset_size,height*width) and will be reshaped to
    (dataset_size,1, height, width) in the model. We assume height=width.

    Note that in figure 2 of the plots, the Hadamards on the ancilla register have no effect since we trace this
    register out. The effect of this register is then to simply perform  a classical mixture of the unitaries
    Q_i on the work register. For simplicity (and to save qubit numbers), we parameterise this distribution
    via params_['s'] rather than model the ancilla qubits themselves.

    Args:
        filter_name (str): The classical filter of the paper (Eq. 19): 'edge_detect', 'smooth' or
            'sharpen'. It is checked and stored as ``filter_``, but it does not change the model: the
            operators Q_k do not depend on the filter values, and the mixture weights params_['s'] are
            learned from a random start.
        learning_rate (float): Initial learning rate for gradient descent.
        convergence_interval (int): The number of loss values to consider to decide convergence.
        max_steps (int): Maximum number of training steps. A warning will be raised if training did not converge.
        batch_size (int): Size of batches used for computing parameter updates.
        max_vmap (int or None): The maximum size of a chunk to vectorise over. Lower values use less memory.
            must divide batch_size.
        jit (bool): Whether to use just in time compilation.
        dev_type (str): string specifying the pennylane device type; e.g. 'default.qubit'.
        qnode_kwargs (str): the key word arguments passed to the circuit qnode.
        random_state (int): Seed used for pseudorandom number generation.
        scaling (float): Factor by which to scale the input data.
        backend: qcml backend (a name or a ``Backend``) that runs the circuits
            instead of qcml's own simulator.
    """

    _compiled = ("circuits", "_run")

    def _check_n_features(self, n_features):
        image_size(self, n_features, 3)

    def __init__(
        self,
        filter_name="edge_detect",
        learning_rate=0.1,
        max_steps=10000,
        convergence_interval=200,
        random_state=42,
        max_vmap=None,
        jit=True,
        scaling=1.0,
        dev_type="default.qubit",
        qnode_kwargs=None,
        batch_size=32,
        backend=None,
    ):
        # attributes that do not depend on data
        self.learning_rate = learning_rate
        self.max_steps = max_steps
        self.filter_name = filter_name
        self.convergence_interval = convergence_interval
        self.dev_type = dev_type
        self.qnode_kwargs = qnode_kwargs
        self.scaling = scaling
        self.batch_size = batch_size
        self.jit = jit
        self.random_state = random_state

        self.max_vmap = max_vmap

        # data-dependant attributes
        # which will be initialised by calling "fit"
        self.backend = backend

    def construct_unitaries(self):
        """Build the cyclic shift matrices that make up the operators Q_k.

        In Wei et al. (Eqs. 6-10) the filter operator is ``U' = sum_k beta_k Q_k``
        with ``Q_k = S(a) (x) S(b)``: a cyclic shift of the image rows by
        ``a`` and of the columns by ``b``, for ``a, b`` in ``{-1, 0, 1}``. The
        filter value ``w_ab`` is divided out of ``Q_k``, so the nine operators
        are the same for every filter; ``self.unitaries[i]`` is the shift by
        ``(-1, 0, 1)[i]``.
        """
        self.filter_ = _filter_mask(self.filter_name)
        self.unitaries = []
        for k in (-1, 0, 1):
            shift = np.zeros([self.height_, self.width_])
            for i in range(self.height_):
                shift[i, (i + k) % self.height_] = 1.0
            self.unitaries.append(shift)

    def _words(self) -> list[str]:
        """Z on each qubit and on each pair, and the identity. The last qubit of the
        height and of the width are left out: the pooling layer loses them."""
        n = self.n_qubits_
        kept = [q for q in range(n - 1) if q != n // 2 - 1]
        groups = []
        for i, q in enumerate(kept):
            groups += [(q,), *((q, other) for other in kept[i + 1 :])]
        groups.append(())
        return ["".join("IZ"[q in group] for q in range(n)) for group in groups]

    def construct_model(self):
        """
        constructs the 9 circuits used for the convolutional layer (Q_k in the plots).
        """
        self.construct_unitaries()
        self._run = NoCircuit()  # the circuits run once, see _train
        self.circuits = [
            Circuit(
                self.n_qubits_,
                [("unitary", tuple(range(self.n_qubits_)), np.kron(rows, columns))],
            )
            for rows in self.unitaries
            for columns in self.unitaries
        ]

    def _uses_pennylane(self):
        return False

    def _means(self, X) -> np.ndarray:
        """The measured means: one row per image and circuit.

        No angle in the circuits is trained, so they run once for each image.
        """
        states = X.reshape(len(X), -1)
        states = states / np.linalg.norm(states, axis=1, keepdims=True)
        nothing, words = np.zeros((len(X), 0)), self._words()
        means = []
        for circuit in self.circuits:
            if CircuitClassifier._uses_pennylane(self):
                run = _Compiled(self, circuit, words)
            else:
                run = _Simulated(self.backend, circuit, words)
            means.append(np.asarray(run.values(nothing, states)))
        return np.stack(means, axis=1)

    def _angles(self, params, X, xp):
        """
        We have taken some shortcuts here compared to the plots description but the result is the same.
        Since we trace out the ancilla register, the final hadamards in the circuit diagram have no effect, and the process
        is equivalent to classically sampling one of the unitaries Q_i, parameterised by params['s'].
        """
        return xp.einsum("k,rkw->rw", softmax(params["s"]), X)

    def _angles_slopes(self, params, X, slopes):
        chances = softmax(params["s"])
        each = np.einsum("rkw,rw->k", X, slopes)
        return {"s": chances * (each - chances @ each)}

    def _trained_angles(self, params):
        return None  # all

    def _output(self, means, params, xp):
        return means @ params["weights"]

    def _output_slopes(self, means, params, slopes):
        return np.outer(slopes, params["weights"]), {"weights": slopes @ means}

    def _loss(self, output, y, params, xp):
        # we use the usual cross entropy
        return xp.mean(xp.logaddexp(0.0, output) - output * (y > 0))

    def _loss_slopes(self, output, y, params):
        return (expit(output) - (y > 0)) / len(y), {}

    def _probabilities(self, output):
        return np.c_[1 - expit(output), expit(output)]

    def _qubits_for(self, n_features):
        n = 2 * ceil(log2(int(np.sqrt(n_features))))
        self.height_ = self.width_ = 2 ** (n // 2)
        return n

    def initialize_params(self):
        """
        initialise the trainable parameters
        """
        # no of expvals that are combined with weights
        n_expvals = len(self._words())
        self.params_ = {
            "s": random.normal(self.generate_key(), (9,)),
            "weights": random.normal(self.generate_key(), (n_expvals,)) / n_expvals,
        }

    def _fit(self, X, y):
        """Fit the model to data X and labels y.

        Args:
            X (np.ndarray): Image data of shape (n_samples, height**2)
            y (np.ndarray): Labels of shape (n_samples,)
        """
        self.rng_ = np.random.default_rng(self.random_state)
        self.initialize(X.shape[1], classes=np.unique(y))
        self._train(self._means(self.transform(X)), y)
        return self

    def _predict_proba(self, X):
        """Predict label probabilities for data X.

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)

        Returns:
            y_pred_proba (np.ndarray): Predicted label probabilities of shape
            (n_samples, n_classes)
        """
        return self._probabilities(
            self.forward(self.params_, self._means(self.transform(X)))
        )

    def transform(self, X, preprocess=True):
        """The images with zeros up to a power of 2 rows and columns, as
        ``(n_samples, 1, height, width)``.

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)
        """
        size = int(np.sqrt(X.shape[1]))
        padded = np.zeros((len(X), 1, self.height_, self.width_))
        padded[:, 0, :size, :size] = self.scaling * np.reshape(X, (-1, size, size))
        return padded
