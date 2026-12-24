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

"""Moving a circuit to other qubits, adding controls, and reading results."""

from __future__ import annotations

import numpy as np

from qcml.backends import Backend
from qcml.circuits import Circuit
from qcml.circuits.ir import batch_size, walk
from qcml.noise import NoiseModel


def fixed_gates(circuit: Circuit, offset: int = 0) -> list[tuple]:
    """The gates of a circuit without parameters or measurement, moved up.

    Raises:
        ValueError: If the circuit cannot be used as a part of a larger one.
    """
    circuit.require_static()
    if any(batch_size(g[0], tuple(g[2:])) is not None for g in walk(circuit.gates)):
        raise ValueError("this takes one circuit, not a batch of values")
    if circuit.n_params:
        raise ValueError("give the parameters first: circuit.bind(params)")
    if any(gate[0] == "amplitudes" for gate in circuit.gates):
        raise ValueError(
            "'amplitudes' cannot be moved, controlled or undone; use gates instead"
        )
    return [
        (name, tuple(q + offset for q in qubits), *values)
        for name, qubits, *values in circuit.gates
    ]


def controlled(gates, controls) -> list[tuple]:
    """The gates, applied only when every qubit in ``controls`` is 1."""
    controls = tuple(controls)
    if not controls:
        return list(gates)
    out = []
    for name, qubits, *values in gates:
        if name in ("delay", "barrier"):  # change no state: nothing to control
            out.append((name, qubits, *values))
            continue
        extra = controls
        if name == "controlled":
            count, name, *values = values
            extra, qubits = controls + qubits[:count], qubits[count:]
        if name == "gphase":
            # A controlled global phase is a phase on one of the controls.
            name, extra, qubits = "p", extra[:-1], extra[-1:]
        if extra:
            out.append(("controlled", extra + qubits, len(extra), name, *values))
        else:
            out.append((name, qubits, *values))
    return out


def read(
    backend: Backend,
    circuit: Circuit,
    qubits,
    noise: NoiseModel | None,
    shots: int | None,
    seed: int,
) -> np.ndarray:
    """Probabilities of ``qubits``, or their frequencies in ``shots`` runs."""
    return frequencies(
        np.asarray(
            backend.probabilities(circuit, qubits=qubits, noise=noise), dtype=float
        ),
        shots,
        seed,
    )


def frequencies(probabilities: np.ndarray, shots: int | None, seed: int) -> np.ndarray:
    """``probabilities`` unchanged, or how often each came up in ``shots`` runs."""
    if shots is None:
        return probabilities
    if int(shots) != shots or shots < 1:
        raise ValueError(f"shots must be a positive integer, got {shots!r}")
    rng = np.random.default_rng(seed)
    return rng.multinomial(int(shots), probabilities / probabilities.sum()) / shots
