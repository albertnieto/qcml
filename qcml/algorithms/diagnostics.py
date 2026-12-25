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

"""Checks of a circuit before training it.

Expressibility and entangling capability follow Sim, Johnson and Aspuru-Guzik
(arXiv:1905.10876); the barren plateau test follows McClean et al.
(arXiv:1803.11173).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from qcml.algorithms.common import as_backend
from qcml.backends import Backend
from qcml.circuits import Circuit, Parameter

_SHIFTABLE = frozenset({"rx", "ry", "rz", "p", "rxx", "ryy", "rzz"})


def _random_states(circuit: Circuit, count: int, rng, backend) -> np.ndarray:
    backend = as_backend(backend)
    if circuit.n_params == 0:
        return np.tile(np.asarray(backend.state(circuit)), (count, 1))
    params = rng.uniform(0, 2 * np.pi, (count, circuit.n_params))
    return np.asarray(backend.state(circuit, params))


def expressibility(
    circuit: Circuit,
    n_pairs: int = 5000,
    bins: int = 75,
    seed: int = 0,
    backend: str | Backend = "pennylane",
) -> float:
    r"""How close the states of a circuit are to random states (Sec. II A).

    The fidelities ``F = |<psi(a)|psi(b)>|^2`` of random parameter pairs are
    counted in ``bins`` bins, and compared with those of Haar random states,
    ``P(F) = (N - 1) (1 - F)^(N - 2)`` with ``N = 2**n``, by the
    Kullback-Leibler divergence. **Lower means more expressible**; 0 is the best.
    The value depends on ``bins`` and ``n_pairs``, so compare circuits with the
    same ones. The paper uses 75 bins and 5000 fidelities.

    Args:
        circuit: Its parameters are drawn uniformly from ``[0, 2 pi)``.
        n_pairs: Number of fidelities.
        bins: Number of equal bins between 0 and 1.
        seed: Seed of the parameters.
        backend: Name or :class:`~qcml.backends.Backend`.

    Raises:
        ValueError: If ``n_pairs`` or ``bins`` is too small.

    Examples:
        >>> from qcml.algorithms import expressibility
        >>> from qcml.circuits import Circuit
        >>> round(expressibility(Circuit(1, [])), 2)  # one state only
        4.32
    """
    if n_pairs < 1:
        raise ValueError(f"n_pairs must be at least 1, got {n_pairs}")
    if bins < 2:
        raise ValueError(f"bins must be at least 2, got {bins}")
    rng = np.random.default_rng(seed)
    first = _random_states(circuit, n_pairs, rng, backend)
    second = _random_states(circuit, n_pairs, rng, backend)
    fidelities = np.abs(np.sum(first.conj() * second, axis=1)) ** 2
    counts, edges = np.histogram(np.clip(fidelities, 0, 1), bins=bins, range=(0, 1))
    used = counts > 0
    seen = counts[used] / n_pairs
    low, high = edges[:-1][used], edges[1:][used]
    # Chance of a bin for Haar states: (1 - low)^(N-1) - (1 - high)^(N-1).
    # In logarithms, because it gets too small for floating point numbers.
    power = 2**circuit.n_qubits - 1
    with np.errstate(divide="ignore"):
        log_haar = power * np.log1p(-low) + np.log1p(
            -(((1 - high) / (1 - low)) ** power)
        )
    return float(np.sum(seen * (np.log(seen) - log_haar)))


def meyer_wallach(states) -> np.ndarray:
    """The entanglement measure ``Q`` of each state (Eq. 19).

    ``Q = 2 (1 - mean_j tr(rho_j^2))``, with ``rho_j`` the state of qubit ``j``
    alone: 0 when no qubit is entangled, 1 at most.

    Args:
        states: State vectors, shape ``(..., 2**n)``.
    """
    states = np.asarray(states)
    n = states.shape[-1].bit_length() - 1
    batch = states.shape[:-1]
    purity = 0.0
    for j in range(n):
        split = states.reshape(batch + (2**j, 2, -1))
        rho = np.einsum("...iaj,...ibj->...ab", split, split.conj())
        purity = purity + np.sum(np.abs(rho) ** 2, axis=(-2, -1))
    return 2 * (1 - purity / n)


def entangling_capability(
    circuit: Circuit,
    n_samples: int = 5000,
    seed: int = 0,
    backend: str | Backend = "pennylane",
) -> float:
    """Average :func:`meyer_wallach` over random parameters (Eq. 21).

    Raises:
        ValueError: If ``n_samples`` is below 1.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be at least 1, got {n_samples}")
    rng = np.random.default_rng(seed)
    return float(meyer_wallach(_random_states(circuit, n_samples, rng, backend)).mean())


def random_layered_circuit(
    n_qubits: int, layers: int, seed: int | np.random.Generator = 0
) -> Circuit:
    """The random circuit of McClean et al. (Fig. 2).

    ``ry(pi/4)`` on every qubit, then ``layers`` times: a rotation about a
    randomly chosen axis (X, Y or Z) on every qubit, and ``cz`` along the chain.
    Every rotation has its own parameter.

    Args:
        n_qubits: Number of qubits.
        layers: Number of layers.
        seed: Seed, or a generator, that picks the axes.
    """
    rng = np.random.default_rng(seed)
    gates: list[tuple] = [("ry", (q,), np.pi / 4) for q in range(n_qubits)]
    count = 0
    for _ in range(layers):
        for qubit in range(n_qubits):
            name = ("rx", "ry", "rz")[rng.integers(3)]
            gates.append((name, (qubit,), Parameter(count)))
            count += 1
        gates += [("cz", (q, q + 1)) for q in range(n_qubits - 1)]
    return Circuit(n_qubits, gates)


def _check_shift(circuit: Circuit, parameter: int) -> None:
    uses = [
        (gate[0], value)
        for gate in circuit.gates
        for value in gate[2:]
        if isinstance(value, Parameter) and value.index == parameter
    ]
    if not uses:
        raise ValueError(f"no parameter number {parameter} in the circuit")
    name, value = uses[0]
    if len(uses) != 1 or name not in _SHIFTABLE or abs(value.scale) != 1:
        raise ValueError(
            f"parameter {parameter} must be used once, unscaled, in one of "
            f"{sorted(_SHIFTABLE)}"
        )


def gradient_variance(
    circuit: Circuit | Callable[[np.random.Generator], Circuit],
    observable: Sequence[tuple[str, float]],
    parameter: int = 0,
    n_samples: int = 200,
    seed: int = 0,
    backend: str | Backend = "pennylane",
) -> tuple[float, float]:
    """Mean and variance of one gradient component at random points.

    A **barren plateau** is a variance that falls exponentially with the number
    of qubits: run this for growing sizes and see whether it does. McClean et
    al. show it for deep random circuits.

    Args:
        circuit: A circuit, or a function that takes a random generator and
            returns a circuit (to average over random circuits, as the paper
            does).
        observable: ``(word, coefficient)`` pairs.
        parameter: Which gradient component; used once, in a rotation.
        n_samples: Number of random points, uniform in ``[0, 2 pi)``.
        seed: Seed of the points.
        backend: Name or :class:`~qcml.backends.Backend`.

    Returns:
        ``(mean, variance)``.

    Raises:
        ValueError: If the parameter shift rule does not fit the parameter.
    """
    backend = as_backend(backend)
    rng = np.random.default_rng(seed)

    def slopes(made: Circuit, points: np.ndarray) -> np.ndarray:
        _check_shift(made, parameter)
        step = np.zeros(made.n_params)
        step[parameter] = np.pi / 2
        both = np.vstack([points + step, points - step])
        values = np.asarray(backend.expectation(made, observable, both))
        plus, minus = np.split(values, 2)
        return (plus - minus) / 2

    if isinstance(circuit, Circuit):
        _check_shift(circuit, parameter)
        found = slopes(
            circuit, rng.uniform(0, 2 * np.pi, (n_samples, circuit.n_params))
        )
    else:
        found = []
        for _ in range(n_samples):
            made = circuit(rng)
            found.append(slopes(made, rng.uniform(0, 2 * np.pi, (1, made.n_params))))
        found = np.concatenate(found)
    return float(np.mean(found)), float(np.var(found))
