# Copyright 2026 Albert Nieto
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""A PennyLane device that runs its circuits on a qcml backend.

The quantum models of :mod:`qcml.models` are written in PennyLane. With this
device, PennyLane still builds each circuit and computes its gradients (with the
parameter-shift rule, which also works on real hardware), and any qcml backend
runs it.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pennylane as qml

from qcml.backends import get_backend
from qcml.backends.base import Backend, expectation_of_state
from qcml.circuits import Circuit

__all__ = ["BackendDevice", "circuit_backend", "make_device", "qnode_settings"]

# PennyLane gate name -> qcml gate name, for gates with the same definition
_SAME = {
    "Hadamard": "h",
    "PauliX": "x",
    "PauliY": "y",
    "PauliZ": "z",
    "S": "s",
    "T": "t",
    "CNOT": "cx",
    "CZ": "cz",
    "SWAP": "swap",
    "Toffoli": "ccx",
    "RX": "rx",
    "RY": "ry",
    "RZ": "rz",
    "PhaseShift": "p",
    "CRZ": "crz",
    "ControlledPhaseShift": "cp",
    "IsingXX": "rxx",
    "IsingYY": "ryy",
    "IsingZZ": "rzz",
}
_OTHER = {"GlobalPhase", "PauliRot", "QubitUnitary", "StatePrep", "Identity", "Barrier"}


def _supported(op) -> bool:
    return op.name in _SAME or op.name in _OTHER


def _real(value) -> float:
    """A gate angle as a float; some arrive with a complex type."""
    value = np.asarray(value)
    if np.iscomplexobj(value) and abs(value.imag) > 1e-12:
        raise ValueError(f"a gate angle must be real, got {value}")
    return float(value.real)


class _OneRun:
    """Measure one circuit, simulating its state only once when possible."""

    def __init__(self, backend: Backend, circuit: Circuit):
        self.backend, self.circuit, self._state = backend, circuit, None
        kind = type(backend)
        # A backend with its own way of measuring is asked for every quantity.
        self.reuse = (
            kind.expectation is Backend.expectation
            and kind.probabilities is Backend.probabilities
        )

    def state(self):
        if self._state is None:
            self._state = np.asarray(self.backend.state(self.circuit))
        return self._state

    def expectation(self, words):
        if self.reuse:
            n = self.circuit.n_qubits
            return np.asarray(expectation_of_state(self.state(), words, n))
        return np.asarray(self.backend.expectation(self.circuit, words))

    def probabilities(self, qubits):
        n = self.circuit.n_qubits
        if self.reuse and qubits in (None, list(range(n))):
            return np.abs(self.state()) ** 2
        return np.asarray(self.backend.probabilities(self.circuit, qubits=qubits))


class BackendDevice(qml.devices.Device):
    """Run PennyLane circuits on a qcml backend.

    Args:
        backend: A backend name or a :class:`~qcml.backends.base.Backend`.
        wires: Number of qubits.
        seed: Seed for circuits that are sampled with shots.
        repeatable: ``True`` draws the same samples every time the same circuit
            is run, like a PennyLane device seeded with a JAX key. ``False``
            draws new samples on every run.

    Example:
        >>> import pennylane as qml
        >>> from qcml.backends.pennylane_device import BackendDevice
        >>> @qml.qnode(BackendDevice("pennylane", wires=1))
        ... def circuit(angle):
        ...     qml.RY(angle, wires=0)
        ...     return qml.expval(qml.PauliZ(0))
        >>> round(float(circuit(0.0)), 6)
        1.0
    """

    def __init__(
        self, backend, wires: int, seed: int | None = 0, repeatable: bool = False
    ):
        super().__init__(wires=wires)
        self.backend = get_backend(backend) if isinstance(backend, str) else backend
        self._rng = np.random.default_rng(seed)
        self._key = seed if repeatable else None

    def preprocess_transforms(self, execution_config=None):
        """Split batches and reduce every circuit to gates the backend knows."""
        program = qml.CompilePipeline()
        # A hardware backend takes whole batches, to send each as one job.
        # Leaving broadcast_expand out makes PennyLane pass them on unsplit.
        if not hasattr(self.backend, "prefetch"):
            program.add_transform(qml.transforms.broadcast_expand)
        program.add_transform(
            qml.devices.preprocess.decompose,
            stopping_condition=_supported,
            name="BackendDevice",
        )
        return program

    def execute(self, circuits, execution_config=None):
        """Run circuits and return their measurement results."""
        if isinstance(circuits, qml.tape.QuantumScript):
            return self.execute((circuits,))[0]
        if not hasattr(self.backend, "prefetch"):
            return tuple(self._run(tape) for tape in circuits)
        split = []
        for tape in circuits:
            if tape.batch_size is None:
                split.append(((tape,), None))
            else:
                split.append(qml.transforms.broadcast_expand(tape))
        by_shots: dict = {}
        for tapes, _ in split:
            for tape in tapes:
                for shots, run in self._hardware_runs(tape):
                    by_shots.setdefault(shots, []).append(run)
        for shots, runs in by_shots.items():  # one job instead of many
            self.backend.prefetch(runs, shots)
        results = []
        for tapes, join in split:
            outputs = [self._run(t) for t in tapes]
            results.append(outputs[0] if join is None else join(outputs))
        return tuple(results)

    def _hardware_runs(self, tape) -> list:
        """``(shots, circuit)`` for each run that measuring ``tape`` will ask for.

        ``shots`` is ``None`` for the backend's own number.
        """
        circuit = self._circuit(tape)
        runs = []
        for measurement in tape.measurements:
            name = type(measurement).__name__
            if name == "SampleMP":
                runs.append((tape.shots.total_shots, circuit))
            elif name == "ProbabilityMP":
                runs.append((None, circuit))
            elif name == "ExpectationMP":
                observable = measurement.obs
                if observable.name == "Projector":
                    runs.append((None, circuit))
                elif observable.pauli_rep is not None:
                    words = [w for w, _ in self._words(observable)]
                    runs += [
                        (None, run)
                        for run in self.backend.measurement_circuits(circuit, words)
                    ]
        return runs

    def _run(self, tape):
        run = _OneRun(self.backend, self._circuit(tape))
        shots = tape.shots.total_shots
        results = tuple(self._measure(run, m, shots) for m in tape.measurements)
        return results[0] if len(results) == 1 else results

    def _circuit(self, tape) -> Circuit:
        gates = []
        for op in tape.operations:
            qubits = tuple(self.wires.index(w) for w in op.wires)
            values = [np.asarray(v) for v in op.data]
            if op.name in _SAME:
                gates.append((_SAME[op.name], qubits, *map(_real, values)))
            elif op.name == "GlobalPhase":  # PennyLane's sign is the opposite one
                gates.append(("gphase", (), -_real(values[0])))
            elif op.name == "PauliRot":
                word = op.hyperparameters["pauli_word"]
                gates.append(("pauli_rot", qubits, _real(values[0]), word))
            elif op.name == "QubitUnitary":
                gates.append(("unitary", qubits, values[0]))
            elif isinstance(op, qml.operation.StatePrepBase):
                # PennyLane keeps a first state preparation under its own name
                # (such as AmplitudeEmbedding); state_vector() pads and normalises
                vector = op.state_vector(wire_order=op.wires)
                gates.append(("amplitudes", qubits, np.asarray(vector).reshape(-1)))
            elif op.name not in ("Identity", "Barrier"):
                raise ValueError(f"BackendDevice cannot run the gate {op.name}")
        return Circuit(len(self.wires), gates)

    def _measure(self, run: _OneRun, measurement, shots):
        qubits = [self.wires.index(w) for w in measurement.wires]
        name = type(measurement).__name__
        if name == "SampleMP":
            seed = self._sample_seed(run.circuit)
            bits = self.backend.sample(run.circuit, shots=shots, seed=seed)
            return bits[:, qubits] if qubits else bits
        if shots is not None:
            raise ValueError("with shots, only qml.sample is supported so far")
        if name == "StateMP":
            return run.state()
        if name == "ProbabilityMP":
            return run.probabilities(qubits or None)
        if name == "ExpectationMP":
            return self._expectation(run, measurement.obs)
        raise ValueError(f"BackendDevice cannot measure {name}")

    def _sample_seed(self, circuit: Circuit) -> int:
        """The seed for one sampled run."""
        if self._key is None:
            return int(self._rng.integers(2**31))
        # Made from the key and the gates, so it does not depend on which
        # circuits were run before or on how they were batched.
        digest = hashlib.sha256(np.asarray(self._key).tobytes())
        for gate in circuit.gates:
            for part in gate:
                array = isinstance(part, np.ndarray)
                digest.update(part.tobytes() if array else repr(part).encode())
        return int.from_bytes(digest.digest()[:4], "little") % 2**31

    def _expectation(self, run: _OneRun, observable):
        if observable.name == "Projector":
            data = np.asarray(observable.data[0])
            if data.shape == (len(observable.wires),):  # a basis state
                qubits = [self.wires.index(w) for w in observable.wires]
                index = int("".join(str(int(b)) for b in data), 2)
                return run.probabilities(qubits)[index]
        if observable.pauli_rep is None:
            raise ValueError(f"BackendDevice cannot measure {observable}")
        return run.expectation(self._words(observable))

    def _words(self, observable) -> list:
        words = []
        for word, coefficient in observable.pauli_rep.items():
            letters = "".join(word.get(w, "I") for w in self.wires)
            words.append((letters, float(np.real(coefficient))))
        return words


def circuit_backend(backend):
    """The ``backend`` a quantum model has to reach through :class:`BackendDevice`.

    ``None`` for qcml's own PennyLane backend: that is the simulator a model uses
    without a backend, where JAX compiles the circuits and their gradients. A
    :class:`BackendDevice` gets each gradient from extra runs, which is much slower.
    """
    if backend == "pennylane":
        return None
    if isinstance(backend, Backend) and type(backend).__module__ == (
        "qcml.backends.pennylane"
    ):
        return None
    return backend


def make_device(dev_type: str, wires, backend=None, **kwargs):
    """The device a quantum model runs on.

    Args:
        dev_type: PennyLane device name, used when ``backend`` is ``None``.
        wires: Number of qubits.
        backend: A qcml backend (name or object) to run the circuits on instead.
        **kwargs: Passed to ``qml.device``; ``seed`` also to the backend device.
            A JAX random key as ``seed`` makes sampling repeatable.
    """
    if backend is None:
        return qml.device(dev_type, wires=wires, **kwargs)
    seed = kwargs.get("seed", 0)
    repeatable = seed is not None and not isinstance(seed, int)
    if repeatable:
        seed = [int(v) for v in np.asarray(seed).ravel()]  # a JAX random key
    return BackendDevice(backend, wires, seed=seed, repeatable=repeatable)


def qnode_settings(qnode_kwargs: dict, backend=None) -> dict:
    """The QNode settings of a quantum model, adjusted for a qcml backend.

    A backend is outside JAX, so it needs the ``"jax-jit"`` interface (which can
    batch calls to it) and the parameter-shift rule for gradients.
    """
    if backend is None:
        return qnode_kwargs
    no_gradient = "diff_method" in qnode_kwargs and qnode_kwargs["diff_method"] is None
    # Without a gradient method JAX calls a QNode once per data point. A hardware
    # backend needs whole batches, and no gradient is run unless one is asked for.
    no_gradient = no_gradient and not hasattr(backend, "prefetch")
    return {
        **qnode_kwargs,
        "interface": "jax-jit",
        "diff_method": None if no_gradient else "parameter-shift",
    }
