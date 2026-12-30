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

"""DataReuploadingClassifier: a quantum model for scikit-learn.

Source: adapted from XanaduAI/qml-benchmarks, commit 95e5a07e8e9e75ba7e24e67fb32b030112a1309a,
``src/qml_benchmarks/models/data_reuploading.py``, class ``DataReuploadingClassifier``.
Differs: the circuit is a qcml :class:`~qcml.circuits.Circuit`, run on qcml's own simulator
or another backend (``backend``); PennyLane and JAX are used only when asked for
(``qnode_kwargs`` defaults to None).
"""

from math import ceil

import numpy as np

from qcml.circuits import Circuit
from qcml.models.quantum._circuit_model import CircuitClassifier, weights_and_data
from qcml.utils import random
from qcml.utils.circuits import _pattern_wires


class DataReuploadingClassifier(CircuitClassifier):
    r"""
    Data reuploading classifier from https://arxiv.org/abs/1907.02085. Here we code the 'multi-qubit classifier'.
    The model consists of layers of trainable data encoding unitaries. Each subsequent sequence of 3 elements of
    an input vector x are encoded into a SU(2) rotation via pennylane.Rot. The model therefore uses ceil(d/3)
    qubits.

    The cost function is given by eqn (23) in the plots, and includes trainable parameters for scaling input data
    (omegas), the class weights (alphas), and the circuit parameters (thetas). The cost
    function is a weighted sum of the squared differences between the ideal fidelity to the corresponding class state
    (here, either |0> or |1>) and the output state of the circuit, for a number of qubits specified by
    observable_weight. More specifically

    .. math::

        \ell(\vec{\theta},\vec{\omega},\vec{\alpha},\vec{x}_i) =
        \sum_{j=1}^{n_{\text{max}}}(\alpha_j^0F^0_j-(1-y_i))^2 + (\alpha_j^1F^1_j-y_i)^2

    where :math:`n_max` is given by observable_weight and :math:`F^0_j` is the fidelity of the jth output
    quibt to the state |0>.

    When observable_weight !=1 it is not clear from the plots how to predict labels. Here we look at the average
    fidelities to |0> and |1> of the qubits up to index self.observable_weight and take the label with the largest
    average fidelity. For self.observable_weight=1 this reverts to their strategy in the plots.

    Where possible, we have followed the numerical examples found in the repo which accompanies the plots:

    https://github.com/AdrianPerezSalinas/universal_qlassifier/tree/354d70f940ea737192de4063ff72f859c77e5760

    Args:
        n_layers (int): Number of blocks used in the trainable embedding. The data is uploaded n_layers+1 times.
        observable_type (str): Defines the number of qubits used to evaluate the weighed cost fucntion,
            either 'single', 'half' or 'full'.
             max_steps (int): Maximum number of training steps. A warning will be raised if training did not
                converge.
        learning_rate (float): Initial learning rate for training.
        convergence_interval (int): The number of loss values to consider to decide convergence.
        batch_size (int): Size of batches used for computing paraeeter updates.
        max_vmap (int or None): The maximum size of a chunk to vectorise over. Lower values use less memory.
            must divide batch_size.
        jit (bool): Whether to use just in time compilation.
        dev_type (str): string specifying the pennylane device type; e.g. 'default.qubit'.
        qnode_kwargs (str): the keyword arguments passed to the circuit qnode.
        scaling (float): Factor by which to scale the input data.
        random_state (int): Seed used for pseudorandom number generation.
        backend: qcml backend (a name or a ``Backend``) that runs the circuits
            instead of qcml's own simulator.
    """

    _choices = {"observable_type": ("single", "half", "full")}

    _seeds = 100_000

    def __init__(
        self,
        n_layers=4,
        observable_type="single",
        convergence_interval=200,
        max_steps=10000,
        learning_rate=0.05,
        batch_size=32,
        max_vmap=None,
        jit=True,
        scaling=1.0,
        dev_type="default.qubit",
        qnode_kwargs=None,
        random_state=42,
        backend=None,
    ):
        # attributes that do not depend on data
        self.n_layers = n_layers
        self.observable_type = observable_type
        self.convergence_interval = convergence_interval
        self.max_steps = max_steps
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.dev_type = dev_type
        self.qnode_kwargs = qnode_kwargs
        self.jit = jit
        self.scaling = scaling
        self.random_state = random_state

        self.max_vmap = max_vmap

        # data-dependant attributes
        # which will be initialised by calling "fit"
        self.backend = backend

    def _qubits_for(self, n_features):
        n = ceil(n_features / 3)
        self.observable_weight = {"single": 1, "half": max(1, n // 2), "full": n}[
            self.observable_type
        ]
        return n

    def _rotations(self, angles) -> list:
        """One rotation with three angles on each qubit."""
        gates = []
        for q in range(self.n_qubits_):
            for name, angle in zip(
                ("rz", "ry", "rz"), angles[3 * q : 3 * q + 3], strict=True
            ):
                gates.append((name, (q,), angle))
        return gates

    def _layers(self, angles) -> list:
        """Rotations with CZ gates between them. ``angles``: a list for each layer."""
        gates = []
        for layer, some in enumerate(angles):
            gates += self._rotations(some)
            if layer < len(angles) - 1:
                pattern = "double_odd" if layer % 2 else "double"
                pairs = _pattern_wires(range(self.n_qubits_), pattern)
                gates += [("cz", tuple(pair)) for pair in pairs]
        return gates

    def _words(self) -> list[str]:
        """Z on each qubit that the loss uses."""
        n = self.n_qubits_
        return [
            "I" * q + "Z" + "I" * (n - 1 - q) for q in range(self.observable_weight)
        ]

    def _circuit(self):
        """Layers of rotations U(theta + w * x) (Perez-Salinas et al. 2020, Eq. 5;
        Bowles et al. 2024, Eq. C1), with CZ gates between them."""
        size = 3 * self.n_qubits_
        angles, _ = weights_and_data(size * (self.n_layers + 1), 0)
        layers = [angles[i : i + size] for i in range(0, len(angles), size)]
        return Circuit(self.n_qubits_, self._layers(layers)), self._words()

    def _thetas(self, params):
        """The trained angles, one row for each layer."""
        return params["thetas"].transpose(1, 0, 2).reshape(self.n_layers + 1, -1)

    def _thetas_slopes(self, slopes) -> np.ndarray:
        """From slopes for each sample and layer."""
        slopes = slopes.sum(axis=0).reshape(self.n_layers + 1, -1, 3)
        return slopes.transpose(1, 0, 2)

    def _angles(self, params, X, xp):
        # w * x for each sample and layer
        moved = X[:, None] * params["omegas"] if "omegas" in params else X[:, None]
        return (moved + self._thetas(params)).reshape(len(X), -1)

    def _angles_slopes(self, params, X, slopes):
        slopes = slopes.reshape(len(X), self.n_layers + 1, -1)
        found = {"thetas": self._thetas_slopes(slopes)}
        if "omegas" in params:
            found["omegas"] = (slopes * X[:, None]).sum(axis=0)
        return found

    def _trained_angles(self, params):
        return None  # all

    def _output(self, means, params, xp):
        return means

    def _output_slopes(self, means, params, slopes):
        return slopes, {}

    def initialize_params(self):
        # This initialization is the same as found here:
        # https://github.com/AdrianPerezSalinas/universal_qlassifier/blob/master/problem_gen.py
        n, layers = self.n_qubits_, self.n_layers + 1
        self.params_ = {
            "thetas": random.uniform(self.generate_key(), (n, layers, 3)),
            "omegas": random.uniform(self.generate_key(), (layers, n * 3)),
            "alphas": np.ones((2, self.observable_weight)),
        }

    def _loss(self, output, y, params, xp):
        # eqn 23 in plots. Class -1 is trained towards |1> and class +1 towards |0>;
        # predict_proba uses the same assignment.
        low, high = self._errors(output, y, params)
        return xp.sum(low**2 + high**2) / 2 / len(y)

    @staticmethod
    def _errors(output, y, params):
        """Weighted fidelities with |1> and |0>, minus the label as 0 or 1."""
        alphas, label = params["alphas"], (1 + y[:, None]) / 2
        low = alphas[0] * (1 - output) / 2 - (1 - label)
        return low, alphas[1] * (1 + output) / 2 - label

    def _loss_slopes(self, output, y, params):
        low, high = self._errors(output, y, params)
        alphas = params["alphas"]
        for_alphas = [
            (low * (1 - output)).sum(axis=0),
            (high * (1 + output)).sum(axis=0),
        ]
        slopes = (alphas[1] * high - alphas[0] * low) / 2 / len(y)
        return slopes, {"alphas": np.array(for_alphas) / 2 / len(y)}

    def _fit(self, X, y):
        """Fit the model to data X and labels y.

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)
            y (np.ndarray): Labels of shape (n_samples,)
        """
        self.rng_ = np.random.default_rng(self.random_state)
        self.initialize(X.shape[1], classes=np.unique(y))
        self.scaler = self._new_scaler().fit(X)
        # Drawn a second time, as in the first version: other start values would
        # change the published scores.
        self.initialize_params()
        self._train(self.transform(X), y)
        return self

    def _probabilities(self, output):
        # use mean of expvals over relevant qubits
        return super()._probabilities(output.mean(axis=1))

    def transform(self, X, preprocess=True):
        """The data as the circuit gets it, with zeros up to a multiple of 3 features.

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)
        """
        X = super().transform(X, preprocess)
        return np.pad(X, ((0, 0), (0, -X.shape[1] % 3)))


class DataReuploadingClassifierNoScaling(DataReuploadingClassifier):
    """:class:`DataReuploadingClassifier` without trainable input weights.

    Ablation from Bowles et al. (2024): each rotation is ``Rot(theta + x)``
    instead of ``Rot(theta + w * x)``, so the data is not rescaled by trainable
    weights ``w``.
    """

    def initialize_params(self):
        shape = (self.n_qubits_, self.n_layers + 1, 3)
        self.params_ = {
            "thetas": random.uniform(self.generate_key(), shape),
            "alphas": np.ones((2, self.observable_weight)),
        }


class DataReuploadingClassifierNoTrainableEmbedding(DataReuploadingClassifier):
    """:class:`DataReuploadingClassifier` that encodes the data first, then trains.

    Ablation from Bowles et al. (2024): all data-encoding rotations
    ``Rot(w * x)`` come first (without entangling gates), followed by the
    trainable layers ``Rot(theta)`` with ``CZ`` gates. The data is therefore
    not re-uploaded between trainable layers.
    """

    def _circuit(self):
        size, half = 3 * self.n_qubits_, 3 * self.n_qubits_ * (self.n_layers + 1)
        trained, encoding = weights_and_data(half, half)
        gates = []
        for i in range(0, half, size):
            gates += self._rotations(encoding[i : i + size])
        gates += self._layers([trained[i : i + size] for i in range(0, half, size)])
        return Circuit(self.n_qubits_, gates), self._words()

    def _angles(self, params, X, xp):
        encoding = (X[:, None] * params["omegas"]).reshape(len(X), -1)
        trained = self._thetas(params).reshape(-1)
        trained = xp.broadcast_to(trained, (len(X), len(trained)))
        return xp.concatenate([trained, encoding], axis=1)

    def _angles_slopes(self, params, X, slopes):
        slopes = slopes.reshape(len(X), 2, self.n_layers + 1, -1)
        return {
            "thetas": self._thetas_slopes(slopes[:, 0]),
            "omegas": (slopes[:, 1] * X[:, None]).sum(axis=0),
        }


class DataReuploadingClassifierNoCost(DataReuploadingClassifier):
    """:class:`DataReuploadingClassifier` trained with binary cross entropy.

    Ablation from Bowles et al. (2024): the weighted fidelity cost (and its
    trainable class weights ``alphas``) is replaced by a standard cross entropy
    on the predicted class probabilities.
    """

    def _chance(self, output, xp):
        """The probability of the label 1, as in predict_proba."""
        return xp.clip((1 + output.mean(axis=1)) / 2, 1e-12, 1 - 1e-12)

    def _loss(self, output, y, params, xp):
        # Binary cross entropy (Bowles et al. 2024, Sec. VI, Fig. 15)
        chance, label = self._chance(output, xp), (1 + y) / 2
        return -xp.mean(label * xp.log(chance) + (1 - label) * xp.log(1 - chance))

    def _loss_slopes(self, output, y, params):
        chance, label = self._chance(output, np), (1 + y) / 2
        slopes = (1 - label) / (1 - chance) - label / chance
        slopes *= (chance > 1e-12) & (chance < 1 - 1e-12)  # flat where clipped
        slopes = slopes / 2 / output.size
        return np.broadcast_to(slopes[:, None], output.shape).copy(), {}


class DataReuploadingClassifierSeparable(DataReuploadingClassifier):
    """:class:`DataReuploadingClassifier` without entangling gates.

    Ablation from Bowles et al. (2024): the ``CZ`` layers are removed, so every
    qubit evolves on its own and the circuit can be simulated classically one
    qubit at a time.
    """

    @property
    def _copies(self):
        return self.n_qubits_

    def _circuit(self):
        """The circuit of one qubit."""
        angles, _ = weights_and_data(3 * (self.n_layers + 1), 0)
        names = ("rz", "ry", "rz") * (self.n_layers + 1)
        gates = [(name, (0,), a) for name, a in zip(names, angles, strict=True)]
        return Circuit(1, gates), ["Z"]

    def _angles(self, params, X, xp):
        # (samples, layers, qubits, 3) to one row per sample and qubit
        table = super()._angles(params, X, xp)
        table = table.reshape(len(X), self.n_layers + 1, self._copies, 3)
        return table.transpose(0, 2, 1, 3).reshape(len(X) * self._copies, -1)

    def _angles_slopes(self, params, X, slopes):
        slopes = slopes.reshape(len(X), self._copies, self.n_layers + 1, 3)
        return super()._angles_slopes(params, X, slopes.transpose(0, 2, 1, 3))

    def _output(self, means, params, xp):
        return means.reshape(-1, self._copies)[:, : self.observable_weight]

    def _output_slopes(self, means, params, slopes):
        both = np.zeros((len(slopes), self._copies))
        both[:, : self.observable_weight] = slopes
        return both.reshape(-1, 1), {}
