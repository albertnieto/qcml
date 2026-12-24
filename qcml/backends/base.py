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

"""What every backend can do. Only :meth:`Backend.state` differs between them."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from qcml.circuits import Circuit


def _array_module(array):
    """NumPy, or ``jax.numpy`` for JAX arrays, so that gradients keep working."""
    if isinstance(array, np.ndarray):
        return np
    import jax.numpy as jnp

    return jnp


class Backend(ABC):
    """Runs circuits.

    ``params`` has shape ``(n_params,)``, or ``(batch, n_params)`` to run the
    circuit once per row; results then start with a batch axis. Qubit 0 is the
    most significant bit of a basis state.
    """

    name: str

    @abstractmethod
    def state(self, circuit: Circuit, params=None):
        """The final state, shape ``(2**n,)`` or ``(batch, 2**n)``."""

    def probabilities(
        self, circuit: Circuit, params=None, qubits: Sequence[int] | None = None
    ):
        """Outcome probabilities of ``qubits`` (default: all), in the given order.

        Raises:
            ValueError: If a qubit is repeated or outside the circuit.
        """
        n = circuit.n_qubits
        qubits = list(range(n)) if qubits is None else list(qubits)
        if len(set(qubits)) != len(qubits) or any(not 0 <= q < n for q in qubits):
            raise ValueError(f"qubits {qubits} must be distinct and below {n}")
        state = self.state(circuit, params)
        xp = _array_module(state)
        probs = xp.abs(state) ** 2
        batch = probs.shape[:-1]
        lead = len(batch)
        probs = probs.reshape(batch + (2,) * n)
        rest = tuple(lead + q for q in range(n) if q not in qubits)
        probs = probs.sum(axis=rest) if rest else probs
        kept = sorted(qubits)
        order = list(range(lead)) + [lead + kept.index(q) for q in qubits]
        return probs.transpose(order).reshape(batch + (2 ** len(qubits),))

    def expectation(
        self,
        circuit: Circuit,
        observable: Sequence[tuple[str, float]],
        params=None,
    ):
        """Expectation value of a sum of Pauli words.

        Args:
            circuit: The circuit.
            observable: Pairs ``(word, coefficient)``; the leftmost letter of a
                word such as ``"ZIX"`` belongs to qubit 0. Coefficients are real.
            params: Values of the circuit's parameters.

        Raises:
            ValueError: If a word does not fit the circuit.
        """
        n = circuit.n_qubits
        for word, _ in observable:
            if len(word) != n or set(word) - set("IXYZ"):
                raise ValueError(f"Pauli word {word!r} does not fit {n} qubits")
        state = self.state(circuit, params)
        xp = _array_module(state)
        index = np.arange(2**n)
        total = 0.0
        for word, coefficient in observable:
            flip, phase = 0, np.ones(2**n, dtype=complex)
            for q, letter in enumerate(word):
                position = n - 1 - q
                bit = (index >> position) & 1
                if letter in "XY":
                    flip |= 1 << position
                if letter == "Y":
                    phase *= np.where(bit, 1j, -1j)
                elif letter == "Z":
                    phase *= 1 - 2 * bit
            # A word of only I and Z is diagonal: nothing has to move.
            moved = phase * (state[..., index ^ flip] if flip else state)
            total = total + coefficient * xp.sum(xp.conj(state) * moved, axis=-1).real
        return total

    def sample(
        self, circuit: Circuit, params=None, shots: int = 1024, seed: int = 0
    ) -> np.ndarray:
        """Simulated measurements of every qubit.

        Returns:
            Bits of shape ``(shots, n)`` or ``(batch, shots, n)``; column ``q``
            is qubit ``q``.

        Raises:
            ValueError: If ``shots`` is not a positive integer.
        """
        if int(shots) != shots or shots < 1:
            raise ValueError(f"shots must be a positive integer, got {shots!r}")
        probs = np.asarray(self.probabilities(circuit, params), dtype=float)
        rng = np.random.default_rng(seed)
        rows = probs.reshape(-1, probs.shape[-1])
        outcomes = np.stack(
            [rng.choice(len(p), size=int(shots), p=p / p.sum()) for p in rows]
        )
        shifts = np.arange(circuit.n_qubits - 1, -1, -1)
        bits = (outcomes[..., None] >> shifts) & 1
        return bits.reshape(probs.shape[:-1] + (int(shots), circuit.n_qubits))
