# Copyright 2026 Albert Nieto
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http:#www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Models that train the numbers in one circuit with gradients.

A model gives its circuit once, as a :class:`~qcml.circuits.Circuit`. Three things can
run it:

* qcml's own simulator (the normal way), with gradients from one run backwards;
* another backend (``backend=``), with that backend's own gradients;
* PennyLane and JAX, for ``backend="pennylane"``, another ``dev_type`` or
  ``qnode_kwargs``. Only this way loads them.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit
from sklearn.preprocessing import MinMaxScaler

from qcml import _native
from qcml._extras import needed_for
from qcml.backends import get_backend
from qcml.backends.base import circuit_backend
from qcml.backends.builtin import QcmlBackend, Trainable
from qcml.circuits import Circuit, Parameter
from qcml.models.quantum._base import QuantumClassifier
from qcml.utils import random
from qcml.utils.model import Adam, descend, train, warn_if_slow

_ROWS_AT_ONCE = 1 << 20  # numbers in the states of one batch of predictions


def odds_loss(model, output, y, params, xp):
    """Cross entropy with the labels, from the logarithm of the odds of the label 1."""
    # we multiply by 6 because a relevant domain of the sigmoid function is [-6,6]
    odds = 6 * output
    return xp.mean(xp.logaddexp(0.0, odds) - odds * (y > 0))


def odds_loss_slopes(model, output, y, params):
    return 6 * (expit(6 * output) - (y > 0)) / len(y), {}


def _is_zeros(word: str) -> bool:
    return not word.strip("0")


def weights_and_data(n_weights: int, n_data: int) -> tuple[list, list]:
    """The parameters of a model's circuit: the trained angles, then the data."""
    slots = [Parameter(i) for i in range(n_weights + n_data)]
    return slots[:n_weights], slots[n_weights:]


def entangling_layers(weights: list, n: int, two: str = "cz") -> list:
    """The gates of ``qml.StronglyEntanglingLayers``: three angles per qubit and layer."""
    gates = []
    for layer in range(len(weights) // (3 * n)):
        for q in range(n):
            first = 3 * (layer * n + q)
            for name, angle in zip(
                ("rz", "ry", "rz"), weights[first : first + 3], strict=True
            ):
                gates.append((name, (q,), angle))
        if n > 1:
            step = layer % (n - 1) + 1
            gates += [(two, (q, (q + step) % n)) for q in range(n)]
    return gates


class CircuitModel:
    """Trains the numbers in ``params_`` with one circuit; the base of the models here.

    For each sample the model computes

    ``angles -> circuit -> measured means -> output -> loss``

    and a subclass gives the steps. Each one exists twice: the step itself, with ``xp``
    being NumPy or ``jax.numpy``, and ``..._slopes``, which takes the slopes of the loss
    with respect to the result of the step and returns those with respect to its input.
    With JAX the slopes are not used.
    """

    _run = None
    qnode_kwargs = None

    #: The circuit runs so many times for each sample, one time for each qubit of a
    #: model without entanglement.
    _copies = 1

    #: Whether the data are start states instead of angles.
    _loads_states = False

    #: The name of a trained number that is added to the measured mean.
    _offset: str | None = None

    #: Seeds of keys are drawn below this number.
    _seeds = 1_000_000

    # The steps of a model --------------------------------------------------

    def _circuit(self) -> tuple[Circuit, list[str]]:
        """The circuit and the Pauli words that are measured.

        The word ``"00...0"`` stands for the probability that all qubits are 0. It
        cannot be used with others.
        """
        raise NotImplementedError

    def _angles(self, params, X, xp):
        """All parameters of the circuit: one row per sample and copy.

        By default the trained ``weights``, then the data.
        """
        weights = params["weights"].reshape(self._copies, -1)
        shape = (len(X), *weights.shape)
        parts = [xp.broadcast_to(weights, shape)]
        if not self._loads_states:
            parts.append(X.reshape(len(X), self._copies, -1))
        table = xp.concatenate(parts, axis=2)
        return table.reshape(-1, table.shape[2])

    def _angles_slopes(self, params, X, slopes) -> dict:
        weights = params["weights"]
        slopes = slopes[:, : weights.size // self._copies]
        slopes = slopes.reshape(-1, weights.size).sum(axis=0)
        return {"weights": slopes.reshape(weights.shape)}

    def _starts(self, X, xp):
        """The start state of each sample, or None if all qubits start in 0."""
        return X if self._loads_states else None

    def _output(self, means, params, xp):
        """The result for each sample from the means, which have a column per word.

        By default the mean over the copies, plus the offset.
        """
        values = means.reshape(-1, self._copies * means.shape[1]).mean(axis=1)
        return values if self._offset is None else values + params[self._offset]

    def _output_slopes(self, means, params, slopes) -> tuple[np.ndarray, dict]:
        """The slopes for the means and for the parameters used in this step."""
        columns = self._copies * means.shape[1]
        for_means = np.repeat(slopes / columns, columns).reshape(means.shape)
        if self._offset is None:
            return for_means, {}
        shape = np.shape(params[self._offset])
        return for_means, {self._offset: np.full(shape, slopes.sum())}

    def _loss(self, output, y, params, xp):
        """The mean loss of the samples."""
        raise NotImplementedError

    def _loss_slopes(self, output, y, params) -> tuple[np.ndarray, dict]:
        """The slopes for the output and for the parameters used in this step."""
        raise NotImplementedError

    # Shared ----------------------------------------------------------------

    def generate_key(self) -> np.ndarray:
        """A key for :mod:`qcml.utils.random` or ``jax.random``."""
        return random.key(int(self.rng_.integers(self._seeds)))

    def _uses_pennylane(self) -> bool:
        if self.backend is None:
            return self.dev_type != "default.qubit" or self.qnode_kwargs is not None
        return circuit_backend(self.backend) is None

    def construct_model(self):
        """Prepare the circuit for whatever runs it."""
        circuit, words = self._circuit()
        if self._uses_pennylane():
            self._run = _Compiled(self, circuit, words)
            self.circuit = self._run.circuit
        else:
            self._run = self._simulated(circuit, words)
            self.circuit = circuit

    def _native_extras(self) -> tuple[str | None, str | None]:
        """The names of the offset and the scale that Rust training adds and applies."""
        return self._offset, None

    def _simulated(self, circuit, words):
        return _Simulated(self.backend, circuit, words)

    def forward(self, params, X):
        """The output of the model for each row of transformed data."""
        if self._uses_pennylane():
            import jax.numpy as jnp

            params = {name: jnp.asarray(p) for name, p in params.items()}
            X = jnp.asarray(X)
            means = self._run.values(self._angles(params, X, jnp), self._starts(X, jnp))
            return self._output(means, params, jnp)
        X = np.asarray(X, dtype=float)
        params = {name: np.asarray(p, dtype=float) for name, p in params.items()}
        step = max(1, (_ROWS_AT_ONCE >> self._run.n) // self._copies)
        means = [
            self._run.values(self._angles(params, some, np), self._starts(some, np))
            for some in (X[i : i + step] for i in range(0, len(X), step))
        ]
        return self._output(np.concatenate(means), params, np)

    def _value_and_grad(self, params, X, y):
        found = {}

        def slopes_of(means):
            output = self._output(means, params, np)
            found["loss"] = self._loss(output, y, params, np)
            slopes, found["a"] = self._loss_slopes(output, y, params)
            slopes, found["b"] = self._output_slopes(means, params, slopes)
            return slopes

        slopes = self._run.gradient(
            self._angles(params, X, np),
            slopes_of,
            self._trained_angles(params),
            self._starts(X, np),
        )
        gradient = {name: np.zeros_like(p) for name, p in params.items()}
        for part in (found["a"], found["b"], self._angles_slopes(params, X, slopes)):
            for name, slope in part.items():
                gradient[name] = gradient[name] + slope
        return found["loss"], gradient

    def _trained_angles(self, params):
        """The columns of :meth:`_angles` whose slopes are needed (None: all)."""
        return range(params["weights"].size // self._copies)

    def _train(self, X, y, batch_fn=None) -> None:
        """Train ``params_`` on transformed data."""
        interval = getattr(self, "convergence_interval", 200)
        if self._uses_pennylane():
            self.params_ = _train_with_jax(self, X, y, interval, batch_fn)
            return
        if not isinstance(self._run, NoCircuit):
            warn_if_slow(self, stacklevel=6)
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        fast = _NativeSteps.of(self, X, y) if batch_fn is None else None
        self.params_ = descend(
            self,
            self._value_and_grad,
            X,
            y,
            self.generate_key,
            convergence_interval=interval,
            batch_fn=batch_fn,
            step_of=fast,
        )
        if fast is not None:
            fast.finish()


# The losses of rust/src/train.rs: the number there, and a factor.
_ODDS = (0, 1.0)  # odds_loss
_HALF_SQUARE = (1, 0.5)
_SQUARE = (1, 1.0)
_WRONG = (2, 1.0)  # mean(1 - output * y) / 2

# What Rust does in place of these methods. A class that declares ``_native_loss``
# promises that its own versions of them fit; a subclass that changes one does not.
_REPLACED = ("_loss", "_loss_slopes", "_angles", "_angles_slopes", "_starts")
_REPLACED += ("_output", "_output_slopes", "_trained_angles", "_value_and_grad")
_REPLACED += ("_native_extras",)
_BLOCK = 50  # steps in one call


class _NativeSteps:
    """Training steps made in Rust, a block at a time and handed out one by one.

    The loop that decides when to stop stays in :func:`qcml.utils.model.descend`.
    """

    @classmethod
    def of(cls, model: CircuitModel, X, y) -> _NativeSteps | None:
        """The steps for ``model``, or ``None`` if Python has to make them."""
        kind = type(model)
        declared = next((c for c in kind.__mro__ if "_native_loss" in vars(c)), None)
        if declared is None or any(
            getattr(kind, name) is not getattr(declared, name) for name in _REPLACED
        ):
            return None
        run = model._run
        if not isinstance(run, _Simulated) or run.own is None:
            return None
        if any(kind != "expectation" for kind, _ in run.measured):
            return None
        words = [terms for _, terms in run.measured]
        if any(f != 1 or set(word) - set("IZ") for [(word, f)] in words):
            return None
        offset, scale = model._native_extras()
        names = ["weights", *(name for name in (offset, scale) if name)]
        if set(model.params_) != set(names):
            return None
        return cls(model, X, y, [word for [(word, _)] in words], names)

    def __init__(self, model, X, y, words: list, names: list) -> None:
        self.model, self.names, self.y = model, names, y.astype(float)
        self.shapes = [np.shape(model.params_[name]) for name in names]
        prepared = model._run.own.prepared
        copies = model._copies
        per_copy = model.params_["weights"].size // copies
        # what the data put into the circuit does not change while training
        table = np.ascontiguousarray(model._angles(model.params_, X, np)[:, per_copy:])
        starts = model._starts(X, np)
        if starts is None:
            starts = prepared.start
        else:
            starts = np.ascontiguousarray(starts, dtype=complex)
        program = prepared.program
        offset, scale = model._native_extras()
        basis = np.arange(2**prepared.n)
        seen = np.zeros(len(basis))  # the mean of the words, one basis state each
        for word in words:
            mask = int("".join("01"[letter == "Z"] for letter in word), 2)
            seen += 1 - 2 * (np.bitwise_count(basis & mask) % 2).astype(float)
        self.fixed_arguments = (
            (prepared.n, program.kinds, program.qubits, program.matrices),
            (prepared.fixed, np.array(prepared.trained, dtype=np.int64)),
            (prepared.index, prepared.scale, prepared.offset),
            seen / len(words),
            (table, starts, self.y, copies, offset is not None, scale is not None),
        )
        count = sum(int(np.prod(shape)) for shape in self.shapes)
        self.mean, self.square = np.zeros(count), np.zeros(count)
        self.done = 0  # steps of the blocks before this one
        self.served = 0  # steps of this block that were handed out
        self.block: list = []
        self.before = None  # the random generator before this block

    def __call__(self, params: dict, state):
        if self.served == len(self.block):
            self._compute(params)
        new, loss = self.block[self.served]
        self.served += 1
        return new, state, loss

    def _compute(self, params: dict) -> None:
        model = self.model
        self.done += len(self.block)
        steps = max(1, min(_BLOCK, model.max_steps - self.done))
        self.before = model.rng_.bit_generator.state
        batches = np.stack(
            [
                random.randint(
                    model.generate_key(), (model.batch_size,), 0, len(self.y)
                )
                for _ in range(steps)
            ]
        ).astype(np.int64)
        flat = np.concatenate([np.ravel(params[name]) for name in self.names])
        adam = Adam(model.learning_rate)
        taken, losses, self.mean, self.square = _native.train_steps(
            *self.fixed_arguments,
            model._native_loss,
            batches,
            (flat, self.mean, self.square, self.done),
            (adam.learning_rate, *adam.decays, adam.eps),
        )
        ends = np.cumsum([int(np.prod(shape)) for shape in self.shapes])[:-1]
        self.block = [
            (
                {
                    name: part.reshape(shape).copy()
                    for name, part, shape in zip(
                        self.names, np.split(row, ends), self.shapes, strict=True
                    )
                },
                loss,
            )
            for row, loss in zip(taken, losses, strict=True)
        ]
        self.served = 0

    def finish(self) -> None:
        """Leave the random generator as if no step had been made ahead."""
        if self.before is not None:
            self.model.rng_.bit_generator.state = self.before
            for _ in range(self.served):
                self.model.generate_key()


class CircuitClassifier(CircuitModel, QuantumClassifier):
    """The base of the classifiers for the labels -1 and 1."""

    _compiled = ("circuit", "_run")

    def _qubits_for(self, n_features: int) -> int:
        return n_features

    def _new_scaler(self):
        return MinMaxScaler(feature_range=(-np.pi / 2, np.pi / 2))

    def _probabilities(self, output) -> np.ndarray:
        """The probability of each label from the output."""
        # A trained offset can move the output out of [-1, 1]. Clipping keeps these
        # numbers probabilities and does not change the predicted label.
        output = np.clip(output, -1.0, 1.0)
        return np.c_[(1 - output) / 2, (1 + output) / 2]

    def initialize(self, n_features, classes=None):
        """Initialize attributes that depend on the number of features and the class labels.

        Args:
            n_features (int): Number of features that the classifier expects
            classes (array-like): class labels that the classifier expects
        """
        self.classes_ = [-1, 1] if classes is None else classes
        self.n_classes_ = len(self.classes_)
        if self.n_classes_ != 2 or 1 not in self.classes_ or -1 not in self.classes_:
            raise ValueError(
                f"{type(self).__name__} supports binary labels -1 and 1, "
                f"got {list(self.classes_)}."
            )
        self.n_features = n_features
        self.n_qubits_ = self._qubits_for(n_features)
        self.initialize_params()
        self.construct_model()

    def _fit(self, X, y):
        """Fit the model to data X and labels y.

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)
            y (np.ndarray): Labels of shape (n_samples,)
        """
        self.rng_ = np.random.default_rng(self.random_state)
        self.initialize(X.shape[1], np.unique(y))
        if not self._loads_states:
            self.scaler = self._new_scaler().fit(X)
        self._train(self.transform(X), y)
        return self

    def _predict_proba(self, X):
        """Predict label probabilities for data X.

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)

        Returns:
            y_pred_proba (np.ndarray): Predicted label probabilities of shape
            (n_samples, n_classes)
        """
        output = self.forward(self.params_, self.transform(X))
        return self._probabilities(np.asarray(output))

    def transform(self, X, preprocess=True):
        """The data as :meth:`forward` takes it.

        Args:
            X (np.ndarray): Data of shape (n_samples, n_features)
        """
        if preprocess:
            if self.scaler is None:
                # if the model is unfitted, initialise the scaler here
                self.scaler = self._new_scaler().fit(X)
            X = self.scaler.transform(X)
        return X * self.scaling


def is_own(backend) -> bool:
    """Whether ``backend`` is qcml's own simulator."""
    return backend is None or backend == "qcml" or type(backend) is QcmlBackend


class _Simulated:
    """The measured means of a circuit and their slopes, on a qcml backend."""

    def __init__(self, backend, circuit: Circuit, words: list[str]) -> None:
        if isinstance(backend, str):
            backend = get_backend(backend)
        self.backend, self.circuit, self.n = backend, circuit, circuit.n_qubits
        self.zeros = _is_zeros(words[0])
        if self.zeros:
            self.measured = [("probabilities", list(range(self.n)))]
        else:
            self.measured = [("expectation", [(word, 1.0)]) for word in words]
        self.own = None
        if is_own(backend) and not self.zeros:
            self.own = Trainable(circuit, self.measured)

    def _each(self, starts):
        """The circuit behind each start state, with the row it belongs to."""
        qubits = tuple(range(self.n))
        for row, start in enumerate(starts):
            gates = [("amplitudes", qubits, start), *self.circuit.gates]
            yield slice(row, row + 1), Circuit(self.n, gates)

    def values(self, table, starts=None) -> np.ndarray:
        """One row of means for each row of parameters."""
        if self.own is not None:
            return self.own.values(table, starts)
        if starts is None:
            means = self.backend.measured_values(self.circuit, table, self.measured)
            return means[:, :1] if self.zeros else means
        return np.concatenate(
            [
                self.backend.measured_values(circuit, table[row], self.measured)
                for row, circuit in self._each(starts)
            ]
        )

    def gradient(self, table, slopes, wanted, starts=None) -> np.ndarray:
        """The gradient for each row. ``slopes`` gets the means and gives the slopes."""
        if self.own is not None:
            return self.own.gradient(table, slopes, wanted, starts)
        weights = slopes(self.values(table, starts))
        if self.zeros:
            weights = np.pad(weights, ((0, 0), (0, 2**self.n - 1)))
        run = self.backend.weighted_gradient
        if starts is None:
            return np.asarray(run(self.circuit, table, self.measured, weights, wanted))
        return np.concatenate(
            [
                run(circuit, table[row], self.measured, weights[row], wanted)
                for row, circuit in self._each(starts)
            ]
        )


class _Compiled:
    """The measured means of a circuit, from PennyLane and JAX."""

    def __init__(self, model: CircuitModel, circuit: Circuit, words: list[str]) -> None:
        with needed_for("this way to run a model", "pennylane"):
            import jax
            import jax.numpy as jnp
            import pennylane as qml

            from qcml.backends.pennylane import _apply

        jax.config.update("jax_enable_x64", True)
        device = qml.device(model.dev_type, wires=circuit.n_qubits)

        @qml.qnode(device, **(model.qnode_kwargs or {"interface": "jax"}))
        def run(angles, start):
            if start is not None:
                qml.StatePrep(start, wires=range(circuit.n_qubits))
            for gate in circuit.resolved(angles):
                _apply(*gate)
            if _is_zeros(words[0]):
                wires = range(circuit.n_qubits)
                return [qml.expval(qml.Projector(np.zeros(len(wires), int), wires))]
            return [qml.expval(qml.pauli.string_to_pauli_word(w)) for w in words]

        self.circuit = run
        batch = jax.vmap(lambda angles, start: jnp.stack(run(angles, start)))
        self.batch = jax.jit(batch) if model.jit else batch
        self.size = (model.max_vmap or model.batch_size) * model._copies

    def values(self, table, starts=None):
        """One row of means for each row of parameters."""
        import jax.numpy as jnp

        if len(table) <= self.size:
            return self.batch(table, starts)
        # every piece has the same size, so that it is compiled once
        n_pieces = -(-len(table) // self.size)
        rows = np.arange(n_pieces * self.size).reshape(n_pieces, -1) % len(table)
        pieces = [
            self.batch(table[some], None if starts is None else starts[some])
            for some in rows
        ]
        return jnp.concatenate(pieces)[: len(table)]


class NoCircuit:
    """Stands for a circuit that returns its angles, in a model without a circuit."""

    n = 0

    def values(self, table, starts=None) -> np.ndarray:
        return table

    def gradient(self, table, slopes, wanted=None, starts=None) -> np.ndarray:
        return slopes(table)


def _train_with_jax(model: CircuitModel, X, y, interval, batch_fn) -> dict:
    import jax
    import jax.numpy as jnp
    import optax

    def loss_fn(params, X, y):
        return model._loss(model.forward(params, X), y, params, jnp)

    model.params_ = jax.tree.map(jnp.asarray, model.params_)
    return train(
        model,
        jax.jit(loss_fn) if model.jit else loss_fn,
        optax.adam,
        jnp.asarray(X),
        jnp.asarray(y),
        model.generate_key,
        convergence_interval=interval,
        batch_fn=batch_fn,
    )
