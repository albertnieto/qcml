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
r"""Learn the noise of a gate from measurements.

The method of E. van den Berg, Z. Minev, A. Kandala and K. Temme,
*Probabilistic error cancellation with sparse Pauli-Lindblad models on noisy
quantum processors* (2022, arXiv:2201.09866), for one gate on one or two
qubits:

1. Random Pauli gates around the gate turn its noise into *Pauli* noise (errors
   that are products of ``X``, ``Y``, ``Z``).
2. Such noise is described by one *fidelity* :math:`f_b` per Pauli word ``b``:
   the factor by which the expectation value of ``b`` shrinks. Repeating the
   gate and fitting the decay measures it, whatever the errors of preparation
   and measurement.
3. The model :math:`\Lambda = \exp L`,
   :math:`L(\rho) = \sum_k \lambda_k (P_k \rho P_k - \rho)`, is fitted with
   rates :math:`\lambda_k \ge 0`:
   :math:`\log f_b = -2 \sum_k \lambda_k \langle b, k \rangle`, where
   :math:`\langle b, k \rangle` is 1 if the words do not commute.

The gate moves a word ``b`` to another one ``b'``, so repeating it only shows
the product :math:`f_b f_{b'}`; see ``pairs`` in :func:`learn_gate_noise`.

Version read: arXiv:2201.09866v2.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import nnls

from qcml.circuits import Circuit
from qcml.circuits.matrices import gate_matrix
from qcml.noise import Channel, GateError, pauli_channel

__all__ = ["LearnedNoise", "learn_gate_noise", "pauli_lindblad_channel"]

# gates that undo themselves and move Pauli words to Pauli words
_GATES = {"x": 1, "y": 1, "z": 1, "h": 1, "cx": 2, "cz": 2, "swap": 2}
_PAULI = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1, -1]),
}
# rotations from |0> to the +1 state of a letter, and back before measuring
_PREPARE = {"X": ("ry", np.pi / 2), "Y": ("rx", -np.pi / 2)}


def _words(n: int) -> list[str]:
    return ["".join(w) for w in product("IXYZ", repeat=n)]


def _anticommute(a: str, b: str) -> int:
    """1 if the two Pauli words do not commute."""
    return sum("I" not in (x, y) and x != y for x, y in zip(a, b, strict=True)) % 2


def _channel_of_fidelities(fidelities: dict[str, float], n: int) -> Channel:
    """The Pauli channel with these fidelities (Walsh-Hadamard transform)."""
    words = _words(n)
    chances = {
        a: sum((-1) ** _anticommute(a, b) * fidelities.get(b, 1.0) for b in words)
        / 4**n
        for a in words
    }
    return pauli_channel({a: max(p, 0.0) for a, p in chances.items() if a.strip("I")})


def pauli_lindblad_channel(rates: dict[str, float]) -> Channel:
    r"""The Pauli channel :math:`\exp L` with these rates (Eq. 1 of the paper).

    Args:
        rates: ``{Pauli word: rate}``, such as ``{"XI": 0.01, "ZZ": 0.02}``; the
            leftmost letter belongs to the first qubit.

    Raises:
        ValueError: For words that do not fit or a negative rate.
    """
    n = len(next(iter(rates), ""))
    if not 1 <= n <= 4 or any(len(w) != n or set(w) - set("IXYZ") for w in rates):
        raise ValueError("give Pauli words of I, X, Y, Z on 1 to 4 qubits")
    if not all(v >= 0 for v in rates.values()):
        raise ValueError("rates cannot be negative")
    fidelities = {
        b: float(np.exp(-2 * sum(v * _anticommute(b, k) for k, v in rates.items())))
        for b in _words(n)
    }
    return _channel_of_fidelities(fidelities, n)


@dataclass(frozen=True)
class LearnedNoise:
    """The result of :func:`learn_gate_noise`.

    Attributes:
        gate: The gate.
        rates: ``{Pauli word: rate}`` of the fitted model.
        fidelities: ``{Pauli word: fidelity}`` as measured.
        channel: The fitted noise, to follow the gate.
    """

    gate: str
    rates: dict[str, float]
    fidelities: dict[str, float]
    channel: Channel

    def error(self, qubits: Sequence[int] | None = None) -> GateError:
        """The noise as a :class:`~qcml.noise.GateError` of a noise model."""
        return GateError(self.channel, gates=[self.gate], qubits=qubits)


def _image(gate: str, word: str) -> str:
    """The word that the gate turns ``word`` into, up to the sign."""
    n = len(word)

    def matrix(w: str) -> np.ndarray:
        out = np.eye(1)
        for letter in w:
            out = np.kron(out, _PAULI[letter])
        return out

    unitary = gate_matrix(gate, n, ())
    moved = unitary @ matrix(word) @ unitary.conj().T
    return max(_words(n), key=lambda w: abs(np.trace(matrix(w) @ moved)))


def _pauli_gates(word: str) -> list:
    return [(p.lower(), (q,)) for q, p in enumerate(word) if p != "I"]


def _circuit(gate: str, start: str, depth: int, end: str, flips, rng) -> Circuit:
    """Prepare ``start``, apply the gate ``depth`` times, measure ``end``.

    ``flips`` names the qubits that get an ``x`` just before being measured.
    """
    n = len(start)
    gates = [
        (_PREPARE[p][0], (q,), _PREPARE[p][1])
        for q, p in enumerate(start)
        if p in _PREPARE
    ]
    words = _words(n)
    for _ in range(depth):
        twirl = words[rng.integers(len(words))]
        gates += _pauli_gates(twirl)
        gates.append((gate, tuple(range(n))))
        gates += _pauli_gates(_image(gate, twirl))
    gates += [
        (_PREPARE[p][0], (q,), -_PREPARE[p][1])
        for q, p in enumerate(end)
        if p in _PREPARE
    ]
    gates += [("x", (q,)) for q in flips]
    return Circuit(n, gates)


def learn_gate_noise(
    gate: str,
    run: Callable[[Circuit], np.ndarray],
    depths: Sequence[int] = (0, 2, 4, 8, 16),
    randomizations: int = 8,
    pairs: str = "symmetric",
    seed: int = 0,
) -> LearnedNoise:
    """Learn the noise that follows a gate.

    Args:
        gate: ``"cx"``, ``"cz"``, ``"swap"``, ``"x"``, ``"y"``, ``"z"`` or
            ``"h"``.
        run: ``run(circuit) -> probabilities`` of all results, from a device (as
            measured frequencies) or a simulator. The circuits use qubits 0 and
            1; map them to the device's qubits inside ``run``. It must run the
            gates as written, without simplifying them.
        depths: Even numbers of repetitions; at least two different ones.
        randomizations: Random circuits for each Pauli word and depth, rounded up
            so that every pattern of flips before measuring is used equally
            often (*readout twirling*, which keeps readout errors from biasing
            the fit).
        pairs: How to split the product that repetition measures (section SV of
            the paper). ``"symmetric"``: assume both fidelities are equal, the
            paper's usual choice; wrong for errors that break this, such as a
            ``Z`` error on the target of ``cx`` alone. ``"single_layer"``: also
            run the gate once, which gives each fidelity alone, but is exact
            only if preparing the states has no error.
        seed: For the random Pauli gates.

    Returns:
        A :class:`LearnedNoise`. It contains the errors of the random Pauli
        gates as well as those of the gate.

    Raises:
        ValueError: For other gates or arguments, or if the values fade so fast
            that fewer than two depths give a signal.

    Example:
        >>> from qcml.backends import get_backend
        >>> from qcml.noise import GateError, NoiseModel, pauli_channel
        >>> from qcml.noise_learning import learn_gate_noise
        >>> noise = NoiseModel(
        ...     errors=[GateError(pauli_channel({"Y": 0.02}), ["h"])])
        >>> backend = get_backend("pennylane")
        >>> learned = learn_gate_noise(
        ...     "h", lambda c: backend.probabilities(c, noise=noise),
        ...     depths=(0, 2, 4), randomizations=1)
        >>> round(learned.fidelities["Z"], 4)
        0.96
    """
    if gate not in _GATES:
        raise ValueError(f"gate must be one of {sorted(_GATES)}, got {gate!r}")
    if pairs not in ("symmetric", "single_layer"):
        raise ValueError(f"pairs must be 'symmetric' or 'single_layer', got {pairs!r}")
    depths = sorted(set(depths))
    if len(depths) < 2 or any(d < 0 or d % 2 for d in depths):
        raise ValueError("give at least two even depths")
    if randomizations < 1:
        raise ValueError("randomizations must be at least 1")
    n = _GATES[gate]
    words = [w for w in _words(n) if w.strip("I")]
    rng = np.random.default_rng(seed)

    def expectation(start: str, depth: int, end: str) -> float:
        parity = np.ones(1)
        for letter in end:
            parity = np.kron(parity, [1.0, 1.0] if letter == "I" else [1.0, -1.0])
        measured = [q for q, letter in enumerate(end) if letter != "I"]
        patterns = 2 ** len(measured)
        count = patterns * (-(-randomizations // patterns) if depth else 1)
        values = []
        for i in range(count):
            flips = [q for j, q in enumerate(measured) if i >> j & 1]
            circuit = _circuit(gate, start, depth, end, flips, rng)
            # each flip changes the sign of the parity; undo that
            values.append((-1) ** len(flips) * (parity @ np.asarray(run(circuit))))
        return float(np.mean(values))

    images = {w: _image(gate, w) for w in words}
    spam, per_two = {}, {}
    for word in words:
        values = np.array([expectation(word, depth, word) for depth in depths])
        seen = values > 0.02
        if seen.sum() < 2:
            raise ValueError(
                f"no signal left for {word!r}: use smaller depths or less noise"
            )
        steps = np.array(depths)[seen] / 2
        # log(A g**m), weighted so that small, noisy values count less
        slope, offset = np.polyfit(steps, np.log(values[seen]), 1, w=values[seen])
        spam[word], per_two[word] = np.exp(offset), min(np.exp(slope), 1.0)

    fidelities = {}
    for word in words:
        image = images[word]
        if image == word or pairs == "symmetric":
            fidelities[word] = float(np.sqrt(per_two[word]))
    if pairs == "single_layer":
        for word in words:
            image = images[word]
            if image != word:
                once = expectation(word, 1, image)
                # one gate can turn the sign; the noise cannot
                fidelities[image] = float(min(abs(once) / spam[image], 1.0))

    matrix = np.array([[_anticommute(b, k) for k in words] for b in words])
    target = np.array([-np.log(max(fidelities[b], 1e-12)) / 2 for b in words])
    solution, _ = nnls(matrix.astype(float), target)
    rates = {k: float(v) for k, v in zip(words, solution, strict=True)}
    return LearnedNoise(
        gate,
        rates,
        {b: fidelities[b] for b in words},
        pauli_lindblad_channel(rates),
    )
