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

r"""Models of the errors of a real quantum computer.

An error is a *channel*: a list of matrices :math:`K_i` (*Kraus operators*) that
turns the density matrix :math:`\rho` into
:math:`\sum_i K_i \rho K_i^\dagger`. It is physically possible exactly when
:math:`\sum_i K_i^\dagger K_i = 1` (the probabilities still add up to 1); the
Kraus form itself keeps them positive (Wood, Biamonte and Cory, 2011,
arXiv:1111.6950). :class:`Channel` is such an error, :class:`GateError` says
where it happens, and :class:`NoiseModel` collects all errors of a device.

Versions read: arXiv:1111.6950v3, arXiv:2101.02109v4, arXiv:1908.09855v3,
arXiv:2502.12296v2 and arXiv:1704.03081v1.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np

from qcml._validation import check_finite
from qcml.circuits.ir import GATES

__all__ = [
    "Channel",
    "GateError",
    "NoiseModel",
    "SlowNoise",
    "amplitude_damping_channel",
    "depolarizing_channel",
    "one_over_f_noise",
    "pauli_channel",
    "thermal_relaxation_channel",
]

_PAULI = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1, -1]),
}
_TOLERANCE = 1e-9
_LISTS = (list, tuple, np.ndarray)
# Operations without a matrix that noise is attached to in another way.
_VIRTUAL = ("rz", "p", "z", "s", "t", "gphase")  # no pulse on the hardware
_NOT_GATES = ("delay", "barrier", "amplitudes", "set", "if", "while")


def _is_one(value) -> bool:
    """Whether ``value`` is a single value, not a string or a list of values."""
    return not isinstance(value, (str, list, tuple)) and getattr(value, "ndim", 0) == 0


def _probability(name: str, value) -> None:
    try:
        inside = bool(0 <= value <= 1)
    except (TypeError, ValueError):
        raise ValueError(
            f"{name} must be a number from 0 to 1, got a {type(value).__name__}"
        ) from None
    if not inside:
        raise ValueError(f"{name} must be between 0 and 1, got {value}")


class Channel:
    r"""An error on ``k`` qubits, given by its Kraus operators.

    The first qubit is the most significant bit of the matrices.

    Args:
        kraus: Matrices of shape ``(2**k, 2**k)`` with
            :math:`\sum_i K_i^\dagger K_i = 1`.

    Raises:
        ValueError: If the matrices do not describe a possible error.

    Example:
        >>> import numpy as np
        >>> from qcml.noise import Channel
        >>> flip = Channel([np.sqrt(0.9) * np.eye(2), np.sqrt(0.1) * np.eye(2)[::-1]])
        >>> flip.n_qubits
        1
    """

    def __init__(self, kraus: Sequence) -> None:
        matrices = [np.array(k, dtype=complex) for k in kraus]
        if not matrices:
            raise ValueError("a channel needs at least one matrix")
        d = len(matrices[0]) if matrices[0].ndim == 2 else 0
        if d < 2 or d & (d - 1) or any(m.shape != (d, d) for m in matrices):
            raise ValueError("the matrices must all be 2**k by 2**k")
        total = sum(m.conj().T @ m for m in matrices)
        if not np.allclose(total, np.eye(d), rtol=0, atol=_TOLERANCE):
            raise ValueError(
                "the matrices do not keep the total probability 1: "
                "the sum of K^dagger K must be the identity"
            )
        for matrix in matrices:
            matrix.setflags(write=False)
        self.kraus = tuple(matrices)
        self.n_qubits = d.bit_length() - 1

    def __repr__(self) -> str:
        return f"Channel(n_qubits={self.n_qubits}, {len(self.kraus)} matrices)"

    def choi(self) -> np.ndarray:
        r""":math:`\sum_{ij} |i\rangle\langle j| \otimes E(|i\rangle\langle j|)`.

        Eq. 3.22 of Wood, Biamonte and Cory.
        """
        # vec(K) stacks the columns: sum_i |i> (K|i>).
        columns = [k.T.reshape(-1) for k in self.kraus]
        return sum(np.outer(v, v.conj()) for v in columns)

    @classmethod
    def from_choi(cls, choi) -> Channel:
        """The channel with this Choi matrix, see :meth:`choi`.

        Raises:
            ValueError: If the map is not completely positive (the matrix has a
                negative eigenvalue) or does not keep probability.
        """
        choi = np.asarray(choi, dtype=complex)
        size = len(choi) if choi.ndim == 2 else 0
        d = round(size**0.5)
        if d < 2 or d * d != size or choi.shape != (size, size):
            raise ValueError("the Choi matrix must be 4**k by 4**k")
        if not np.allclose(choi, choi.conj().T, rtol=0, atol=_TOLERANCE):
            raise ValueError("the map is not completely positive: not Hermitian")
        values, vectors = np.linalg.eigh(choi)
        if values[0] < -_TOLERANCE:
            raise ValueError(
                f"the map is not completely positive: eigenvalue {values[0]:.3g}"
            )
        keep = values > 1e-14
        return cls(
            [
                np.sqrt(value) * vector.reshape(d, d).T
                for value, vector in zip(values[keep], vectors[:, keep].T, strict=True)
            ]
        )


def pauli_channel(probabilities: dict[str, float]) -> Channel:
    """Pauli errors with given chances, such as ``{"XI": 0.01, "ZZ": 0.02}``.

    The leftmost letter belongs to the first qubit; with the remaining chance
    nothing happens.

    Raises:
        ValueError: For unknown letters, words of different lengths or
            probabilities that do not fit.
    """
    words = list(probabilities)
    if not words or any(
        set(w) - set(_PAULI) or len(w) != len(words[0]) or not w for w in words
    ):
        raise ValueError("give Pauli words of I, X, Y, Z, all of one length")
    for word, value in probabilities.items():
        _probability(word, value)
    identity = "I" * len(words[0])
    rest = 1 - sum(v for w, v in probabilities.items() if w != identity)
    if rest < -_TOLERANCE:
        raise ValueError("the probabilities add up to more than 1")
    chances = {**probabilities, identity: max(rest, 0.0)}
    matrices = []
    for word, chance in chances.items():
        if not chance:
            continue
        matrix = np.eye(1)
        for letter in word:
            matrix = np.kron(matrix, _PAULI[letter])
        matrices.append(np.sqrt(chance) * matrix)
    return Channel(matrices)


def depolarizing_channel(probability: float, n_qubits: int = 1) -> Channel:
    """With ``probability``, one of the ``4**n - 1`` Pauli errors, all alike."""
    _probability("probability", probability)
    if n_qubits < 1:
        raise ValueError(f"n_qubits must be at least 1, got {n_qubits}")
    words = ["".join(w) for w in product("IXYZ", repeat=n_qubits)][1:]
    return pauli_channel(dict.fromkeys(words, probability / len(words)))


def amplitude_damping_channel(probability: float) -> Channel:
    """An excited qubit (``1``) falls to ``0`` with ``probability``."""
    _probability("probability", probability)
    return Channel(_damping(probability))


def thermal_relaxation_channel(
    duration: float,
    t1: float,
    t2: float | None = None,
    excited_population: float = 0.0,
) -> Channel:
    r"""Relaxation and dephasing of one qubit during ``duration``.

    The chance of ``1`` moves towards ``excited_population`` as
    :math:`e^{-t/T_1}` and superpositions shrink as :math:`e^{-t/T_2}`
    (Georgopoulos, Emary and Zuliani, 2021, arXiv:2101.02109, section II.C and
    appendix A). Built from its Choi matrix, so ``t2`` may be anything up to
    ``2 * t1``.

    Raises:
        ValueError: For times or a population that do not fit.
    """
    t2 = 2 * t1 if t2 is None else t2
    if not (duration >= 0 and t1 > 0 and 0 < t2 <= 2 * t1):
        raise ValueError("need duration >= 0 and 0 < t2 <= 2 * t1")
    _probability("excited_population", excited_population)
    reset = 1 - np.exp(-duration / t1)
    up = excited_population * reset
    down = (1 - excited_population) * reset
    choi = np.diag([1 - up, up, down, 1 - down]).astype(complex)
    choi[0, 3] = choi[3, 0] = np.exp(-duration / t2)
    return Channel.from_choi(choi)


def _damping(probability: float) -> list[np.ndarray]:
    return [
        np.array([[1, 0], [0, np.sqrt(1 - probability)]]),
        np.array([[0, np.sqrt(probability)], [0, 0]]),
    ]


def _check_gate_names(names) -> None:
    unknown = [g for g in names if g not in GATES or g in _NOT_GATES]
    if unknown:
        raise ValueError(f"not gates that take noise: {unknown}")


@dataclass(frozen=True, eq=False)
class GateError:
    """An error that follows chosen gates on chosen qubits.

    A channel on one qubit is applied to each qubit of the gate. A channel on
    several qubits is applied to gates on exactly that many qubits.

    Args:
        channel: The error.
        gates: Names of the gates it follows (``None``: all gates).
        qubits: For a one-qubit channel, the qubits that suffer it. For a larger
            channel, the qubits of the gate in the gate's order, so a ``cx``
            from 0 to 1 and one from 1 to 0 differ. ``None``: all.
        on: Crosstalk: the error hits these other qubits instead of the ones of
            the gate (Sarovar et al., 2019, arXiv:1908.09855: an operation that
            acts outside its own qubits). ``qubits`` then says which gate causes
            it. A one-qubit channel hits each qubit of ``on``; a larger one the
            qubits of ``on`` in order.

    Raises:
        ValueError: For an unknown gate or qubits that do not fit the channel.
    """

    channel: Channel
    gates: tuple[str, ...] | None = None
    qubits: tuple[int, ...] | None = None
    on: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.channel, Channel):
            raise ValueError(f"channel must be a Channel, got {self.channel!r}")
        for name in ("gates", "qubits", "on"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, tuple(value))
        if self.gates is not None:
            _check_gate_names(self.gates)
        k = self.channel.n_qubits
        if k > 1 and self.on is None:
            if self.qubits is not None and len(self.qubits) != k:
                raise ValueError(f"a channel on {k} qubits needs {k} qubits")
        elif self.on is not None:
            if len(set(self.on)) != len(self.on) or min(self.on, default=-1) < 0:
                raise ValueError(f"on must be different qubits, got {self.on}")
            if k > 1 and len(self.on) != k:
                raise ValueError(f"a channel on {k} qubits needs {k} qubits in on")

    def _caused_by(self, name: str, qubits: tuple) -> bool:
        """Whether this gate causes the crosstalk error."""
        return (self.gates is None or name in self.gates) and (
            self.qubits is None or tuple(qubits) == self.qubits
        )


@dataclass(frozen=True)
class SlowNoise:
    r"""A qubit frequency that wanders: errors linked in time.

    The qubit turns about Z at a random speed :math:`x(t)` (radians per second),
    an *Ornstein-Uhlenbeck process*: around 0 with standard deviation ``sigma``,
    forgetting its value over ``correlation_time``. It is the noise model of
    Albash, Young and Jacobson (2025, arXiv:2502.12296). Only
    :func:`qcml.trajectories.simulate_trajectories` can simulate it, and time
    passes only during ``delay`` and ``durations``.

    Args:
        sigma: Size of the frequency changes, in radians per second.
        correlation_time: In seconds; infinity (default) keeps one random value
            for a whole run (*quasi-static* noise).
        qubits: The qubits that have it, each its own process (``None``: all).

    Raises:
        ValueError: For a negative ``sigma`` or a time that is not positive.
    """

    sigma: float
    correlation_time: float = np.inf
    qubits: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not 0 <= self.sigma < np.inf:
            raise ValueError(f"sigma cannot be negative, got {self.sigma}")
        if not self.correlation_time > 0:
            raise ValueError("correlation_time must be positive")
        if self.qubits is not None:
            object.__setattr__(self, "qubits", tuple(self.qubits))


def one_over_f_noise(
    sigma: float,
    shortest_time: float,
    longest_time: float,
    per_decade: int = 1,
    qubits=None,
) -> tuple[SlowNoise, ...]:
    """Noise with a ``1/f`` spectrum, as a sum of slow noises.

    Processes with correlation times spread evenly on a logarithmic scale and
    equal strengths give a spectrum close to ``1/f`` between the frequencies of
    the longest and shortest time.

    Args:
        sigma: Standard deviation of the sum, in radians per second.
        shortest_time: Shortest correlation time, in seconds.
        longest_time: Longest one.
        per_decade: Processes for each factor of 10 in time.
        qubits: As for :class:`SlowNoise`.

    Raises:
        ValueError: If the times do not fit.
    """
    if not 0 < shortest_time < longest_time < np.inf or per_decade < 1:
        raise ValueError("need 0 < shortest_time < longest_time, per_decade >= 1")
    count = int(round(np.log10(longest_time / shortest_time) * per_decade)) + 1
    times = np.geomspace(shortest_time, longest_time, max(count, 2))
    each = sigma / np.sqrt(len(times))
    return tuple(SlowNoise(each, float(t), qubits) for t in times)


@dataclass(frozen=True)
class NoiseModel:
    """Errors added while simulating.

    After each gate, every qubit it acts on suffers the errors below.

    Args:
        depolarizing: Probability ``p`` after a one-qubit gate: an ``X``, ``Y``
            or ``Z`` error, each with chance ``p / 3``.
        two_qubit_depolarizing: The same after a gate on two or more qubits
            (default: ``depolarizing``).
        amplitude_damping: Probability that an excited qubit (``1``) falls to
            ``0``.
        readout: Probability that a measurement reports the wrong bit. Or a list
            with one entry per qubit, each a probability or a pair
            ``(chance of reading 1 for a 0, chance of reading 0 for a 1)``.
        t1: Time in seconds in which an excited qubit mostly decays (relaxation).
        t2: Time in which a superposition mostly loses its phase (at most
            ``2 * t1``; default ``2 * t1``). ``t1`` and ``t2`` may be lists with
            one time per qubit. Without ``durations`` they act only during
            ``delay``.
        leakage: Chance per gate that a qubit leaves its two states for a third
            one (the leakage rate L1 of Wood and Gambetta, 2017,
            arXiv:1704.03081, Eq. 44). Only :mod:`qcml.leakage` simulates it.
        seepage: Chance per gate that a leaked qubit returns (their L2).
        slow: :class:`SlowNoise` objects, errors linked in time.
        native: The gates the hardware has, as ``{name: [qubit tuples]}``.
            Simulating another gate is then an error, because no error is known
            for it. ``rz``, ``p``, ``z``, ``s``, ``t`` and ``gphase`` are only
            changes of the control's clock and always allowed. ``None``: every
            gate is allowed.
        two_qubit_zz: A systematic error: every gate on two qubits is followed
            by ``rzz`` with this angle (in radians).
        detuning: A systematic error: during ``delay`` every waiting qubit turns
            about Z by ``detuning`` radians per second.
        errors: :class:`GateError` objects, applied after the errors above, in
            the order given.
        durations: Seconds that operations take, by name (``"cx"``,
            ``"measure"``, ``"reset"``) or by name and qubits
            (``("cx", (0, 1))``, which wins). Others take no time. With
            durations, gates start as early as their qubits are free; ``t1`` and
            ``t2`` act on a qubit during its gates and while it waits for the
            others, and ``detuning`` while it waits.

    Raises:
        ValueError: If a probability is outside ``[0, 1]`` or a time does not
            fit.
    """

    depolarizing: float = 0.0
    two_qubit_depolarizing: float | None = None
    amplitude_damping: float = 0.0
    readout: float | Sequence = 0.0
    t1: float | Sequence[float] | None = None
    t2: float | Sequence[float] | None = None
    two_qubit_zz: float = 0.0
    detuning: float = 0.0
    errors: tuple[GateError, ...] = ()
    durations: dict | tuple | None = None
    leakage: float = 0.0
    seepage: float = 0.0
    slow: tuple[SlowNoise, ...] = ()
    native: dict | tuple | None = None

    def __post_init__(self) -> None:
        for name in (
            "depolarizing",
            "two_qubit_depolarizing",
            "amplitude_damping",
            "leakage",
            "seepage",
        ):
            value = getattr(self, name)
            if value is not None:
                _probability(name, value)
        for name in ("two_qubit_zz", "detuning"):
            value = getattr(self, name)
            if not _is_one(value):
                raise ValueError(
                    f"{name} must be a number, got a {type(value).__name__}"
                )
            check_finite(name, value)
        for name in ("readout", "t1", "t2"):
            value = getattr(self, name)
            if isinstance(value, _LISTS):
                # kept as a tuple, so that the model stays hashable
                value = tuple(tuple(v) if isinstance(v, _LISTS) else v for v in value)
                object.__setattr__(self, name, value)
        readouts = self.readout
        for entry in readouts if isinstance(readouts, tuple) else (readouts,):
            for value in entry if isinstance(entry, tuple) else (entry,):
                _probability("readout", value)
            if isinstance(entry, tuple) and len(entry) != 2:
                raise ValueError("a readout pair has two probabilities")
        for name in ("t1", "t2"):
            value = getattr(self, name)
            for time in value if isinstance(value, tuple) else (value,):
                if time is not None and not (_is_one(time) and time > 0):
                    raise ValueError(f"{name} must be a positive time, got {time}")
        if self.t1 is not None and self.t2 is not None:
            times = np.broadcast_arrays(np.array(self.t1), np.array(self.t2))
            if np.any(times[1] > 2 * times[0]):
                raise ValueError("t2 cannot be longer than 2 * t1")
        object.__setattr__(self, "errors", tuple(self.errors))
        if not all(isinstance(e, GateError) for e in self.errors):
            raise ValueError("errors must be GateError objects")
        object.__setattr__(self, "slow", tuple(self.slow))
        if not all(isinstance(p, SlowNoise) for p in self.slow):
            raise ValueError("slow must be SlowNoise objects")
        if self.durations is not None:
            durations = dict(self.durations)
            _check_gate_names(k if isinstance(k, str) else k[0] for k in durations)
            if not all(v >= 0 for v in durations.values()):
                raise ValueError("durations cannot be negative")
            object.__setattr__(self, "durations", tuple(durations.items()))
        if self.native is not None:
            native = dict(self.native)
            _check_gate_names(native)
            object.__setattr__(
                self,
                "native",
                tuple((k, frozenset(map(tuple, v))) for k, v in native.items()),
            )

    def check_gate(self, name: str, qubits: tuple) -> None:
        """Raise ``ValueError`` if the hardware does not have this gate."""
        if self.native is None or name in _VIRTUAL:
            return
        if tuple(qubits) not in dict(self.native).get(name, ()):
            raise ValueError(
                f"the noise model has no gate {name!r} on qubits {tuple(qubits)}; "
                "rewrite the circuit to the hardware's gates"
            )

    def check_qubits(self, n_qubits: int) -> None:
        """Raise ``ValueError`` if a per-qubit list is too short for a circuit."""
        for name in ("readout", "t1", "t2"):
            value = getattr(self, name)
            if isinstance(value, tuple) and len(value) < n_qubits:
                raise ValueError(
                    f"{name} has {len(value)} values, the circuit {n_qubits} qubits"
                )
        used = [q for error in self.errors for q in error.on or ()]
        if used and max(used) >= n_qubits:
            raise ValueError(
                f"an error on qubit {max(used)}, the circuit {n_qubits} qubits"
            )

    def readout_of(self, qubit: int) -> tuple[float, float]:
        """``(chance of reading 1 for a 0, chance of reading 0 for a 1)``."""
        entry = self.readout
        if isinstance(entry, tuple):
            entry = entry[qubit]
        return entry if isinstance(entry, tuple) else (entry, entry)

    def duration_of(self, name: str, qubits: tuple) -> float:
        """Seconds the operation takes, 0 if not given."""
        durations = dict(self.durations or ())
        return durations.get((name, tuple(qubits)), durations.get(name, 0.0))

    def neighbours_of(self, name: str, qubits: tuple) -> list[int]:
        """Other qubits that this gate disturbs (crosstalk)."""
        found = {
            q
            for error in self.errors
            if error.on is not None and error._caused_by(name, qubits)
            for q in error.on
        }
        return sorted(found - set(qubits))

    def gate_channels(self, name: str, qubits: tuple) -> list[tuple[list, tuple]]:
        """``(Kraus matrices, qubits)`` of everything that follows this gate."""
        base = self.channels(len(qubits))
        out = [(kraus, (q,)) for q in qubits for kraus in base]
        for error in self.errors:
            if error.gates is not None and name not in error.gates:
                continue
            kraus = list(error.channel.kraus)
            if error.on is not None:
                if not error._caused_by(name, qubits):
                    continue
                if error.channel.n_qubits == 1:
                    out += [(kraus, (q,)) for q in error.on if q not in qubits]
                elif not set(error.on) & set(qubits):
                    out.append((kraus, error.on))
            elif error.channel.n_qubits == 1:
                out += [
                    (kraus, (q,))
                    for q in qubits
                    if error.qubits is None or q in error.qubits
                ]
            elif len(qubits) == error.channel.n_qubits and (
                error.qubits is None or tuple(qubits) == error.qubits
            ):
                out.append((kraus, tuple(qubits)))
        return out

    def relaxation_channels(self, duration: float, qubit: int) -> list:
        """T1 and T2 of ``qubit`` during ``duration`` seconds, as Kraus matrices."""
        t1, t2 = (
            value[qubit] if isinstance(value, tuple) else value
            for value in (self.t1, self.t2)
        )
        out = []
        decay = 0.0 if t1 is None else duration / t1
        if decay:
            out.append(_damping(1 - np.exp(-decay)))
        if t2 is not None:
            # Damping already shrinks the phase by exp(-t / (2 t1)).
            flip = (1 - np.exp(-(duration / t2 - decay / 2))) / 2
            out.append(
                [np.sqrt(1 - flip) * np.eye(2), np.sqrt(flip) * np.diag([1, -1])]
            )
        return out

    def delay_channels(self, duration: float, qubit: int = 0) -> list[list[np.ndarray]]:
        """Kraus matrices for ``qubit`` while it waits ``duration`` seconds."""
        out = []
        if self.detuning:
            half = np.exp(-0.5j * self.detuning * duration)
            out.append([np.diag([half, half.conjugate()])])
        return out + self.relaxation_channels(duration, qubit)

    def channels(self, n_qubits: int) -> list[list[np.ndarray]]:
        """Error channels, as Kraus matrices, for each qubit of a gate."""
        p = self.depolarizing
        if n_qubits > 1 and self.two_qubit_depolarizing is not None:
            p = self.two_qubit_depolarizing
        out = []
        if p:
            x = np.array([[0, 1], [1, 0]])
            y = np.array([[0, -1j], [1j, 0]])
            z = np.diag([1, -1])
            out.append(
                [np.sqrt(1 - p) * np.eye(2)] + [np.sqrt(p / 3) * m for m in (x, y, z)]
            )
        if self.amplitude_damping:
            out.append(_damping(self.amplitude_damping))
        return out
