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

r"""Solving ``A x = b``: HHL and the variational linear solver (VQLS).

Both make a quantum state proportional to the solution. Here the state is read
from the simulator, so the whole vector ``x`` is returned; on hardware only
averages of it could be measured.

* HHL: Harrow, Hassidim and Lloyd (2009, arXiv:0811.3171). No training; needs a
  clock register and long time evolution.
* VQLS: Bravo-Prieto et al. (2019, arXiv:1909.05820). A short circuit whose
  angles are trained.

Versions read: arXiv:0811.3171v3, section "Detailed description of the algorithm"
(appendix A), whose sine clock state (Eq. 2) is the default here, and arXiv:1909.05820v4
for the cost functions, the ansatz (Fig. 3) and the Hadamard tests. Differs: the solution
is read from the state vector; training computes the cost from state vectors, and
:func:`vqls_hadamard_cost` is the form with Hadamard tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

from qcml.algorithms.common import as_backend
from qcml.algorithms.phase_estimation import qft
from qcml.algorithms.state_preparation import state_preparation_circuit
from qcml.backends import Backend
from qcml.circuits import Circuit, Parameter
from qcml.circuits.decompose import multiplexed
from qcml.operators import PauliSum

__all__ = [
    "HHLResult",
    "VQLSResult",
    "hhl",
    "hhl_circuit",
    "ising_linear_system",
    "layered_ansatz",
    "vqls",
    "vqls_hadamard_cost",
]

_MAX_QUBITS = 14


def _system(matrix, vector) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(matrix, PauliSum):
        matrix = matrix.matrix()
    a = np.asarray(matrix, dtype=complex)
    b = np.asarray(vector, dtype=complex)
    n = len(a).bit_length() - 1
    if n < 1 or a.shape != (2**n, 2**n) or b.shape != (2**n,):
        raise ValueError(
            "need a square matrix of size 2**n (n >= 1) and a vector of the same "
            f"length, got shapes {a.shape} and {b.shape}"
        )
    if not (np.isfinite(a).all() and np.isfinite(b).all()) or not np.any(b):
        raise ValueError("the matrix and vector must be finite and b not zero")
    values = np.linalg.svd(a, compute_uv=False)
    if values[-1] <= 1e-12 * values[0]:
        raise ValueError("the matrix cannot be inverted")
    return a, b


def _shifted(gates, offset: int) -> list:
    return [(g[0], tuple(q + offset for q in g[1]), *g[2:]) for g in gates]


@dataclass
class HHLResult:
    """What :func:`hhl` returns.

    Attributes:
        solution: ``x``, scaled so that it solves ``A x = b``; approximate
            unless the clock can hold every eigenvalue exactly.
        success_probability: Chance that the extra qubit is read as 1.
        circuit: The circuit that was run.
        time: The evolution time ``t0`` that was used.
        constant: The number ``C`` of the rotation.
    """

    solution: np.ndarray
    success_probability: float
    circuit: Circuit
    time: float
    constant: float


def hhl_circuit(
    matrix,
    vector,
    n_clock: int,
    time: float | None = None,
    constant: float | None = None,
    clock_state: str = "sine",
) -> tuple[Circuit, float, float]:
    r"""The HHL circuit.

    Qubit 0 is the extra qubit that is rotated, qubits ``1 .. n_clock`` are the
    clock and the rest hold ``x``. A matrix that is not Hermitian is put in
    ``[[0, A], [A^+, 0]]`` (Eq. 1 of the paper), which adds one qubit.

    Args:
        matrix: ``A``, a matrix of size ``2**n`` or a :class:`PauliSum`.
        vector: ``b``.
        n_clock: Qubits of the clock, ``T = 2**n_clock`` time steps.
        time: ``t0``: the clock value ``k`` stands for the eigenvalue
            ``2 pi k / t0``, with ``k >= T/2`` read as ``k - T``. Default: the
            largest eigenvalue lands on ``k = T/4``. Eigenvalues near ``T/2``
            leak to the negative side and spoil the answer.
        constant: ``C``, at most the smallest clock eigenvalue ``2 pi / t0``
            (the default).
        clock_state: ``"sine"`` (Eq. 2) or ``"uniform"``, the start of
            ordinary phase estimation.

    Returns:
        The circuit, ``t0`` and ``C``.
    """
    a, b = _system(matrix, vector)
    if not np.allclose(a, a.conj().T, atol=1e-10):
        zero = np.zeros_like(a)
        a = np.block([[zero, a], [a.conj().T, zero]])
        b = np.concatenate([b, np.zeros_like(b)])
    if n_clock < 2:
        raise ValueError(f"n_clock must be at least 2, got {n_clock}")
    n = len(a).bit_length() - 1
    if 1 + n_clock + n > _MAX_QUBITS:
        raise ValueError(f"the circuit would need more than {_MAX_QUBITS} qubits")
    steps = 2**n_clock
    if time is None:
        time = 2 * np.pi * (steps / 4) / np.linalg.norm(a, 2)
    if time <= 0:
        raise ValueError("time must be positive")
    smallest = 2 * np.pi / time
    constant = smallest if constant is None else constant
    if not 0 < constant <= smallest * (1 + 1e-12):
        raise ValueError(f"constant must be in (0, {smallest:.6g}]")
    if clock_state == "sine":
        start = np.sin(np.pi * (np.arange(steps) + 0.5) / steps)
    elif clock_state == "uniform":
        start = np.ones(steps)
    else:
        raise ValueError(f"clock_state must be 'sine' or 'uniform': {clock_state!r}")

    clock = list(range(1, 1 + n_clock))
    system = list(range(1 + n_clock, 1 + n_clock + n))
    estimate = _shifted(state_preparation_circuit(start).gates, 1)
    for position, qubit in enumerate(clock):
        power = 2 ** (n_clock - 1 - position)
        step = expm(1j * a * time * power / steps)
        estimate.append(("controlled", (qubit, *system), 1, "unitary", step))
    estimate += _shifted(qft(n_clock).inverse().gates, 1)

    k = np.arange(steps)
    signed = np.where(k < steps / 2, k, k - steps)
    ratio = np.divide(
        constant * time, 2 * np.pi * signed, where=signed != 0, out=np.zeros(steps)
    )
    rotate = multiplexed("ry", 2 * np.arcsin(np.clip(ratio, -1, 1)), clock, 0)

    prepare = _shifted(state_preparation_circuit(b).gates, 1 + n_clock)
    undo = Circuit(1 + n_clock + n, estimate).inverse().gates
    gates = [*prepare, *estimate, *rotate, *undo]
    return Circuit(1 + n_clock + n, gates), float(time), float(constant)


def hhl(
    matrix,
    vector,
    n_clock: int = 6,
    time: float | None = None,
    constant: float | None = None,
    clock_state: str = "sine",
    *,
    backend: str | Backend = "qcml",
) -> HHLResult:
    """Solve ``A x = b`` with HHL; see :func:`hhl_circuit` for the arguments.

    The answer is taken from the runs where the extra qubit is 1 and the clock
    is back at zero, as in the paper.

    Examples:
        >>> from qcml.algorithms import hhl
        >>> result = hhl([[1.5, 0.5], [0.5, 1.5]], [1, 0], n_clock=3,
        ...              time=2 * 3.141592653589793, clock_state="uniform")
        >>> [round(float(v), 3) for v in result.solution.real]
        [0.75, -0.25]
    """
    a, b = _system(matrix, vector)
    circuit, time, constant = hhl_circuit(a, b, n_clock, time, constant, clock_state)
    state = np.asarray(as_backend(backend).state(circuit))
    half = len(state) // 2
    n_system = 2 ** (circuit.n_qubits - 1 - n_clock)
    kept = state[half : half + n_system]
    if len(kept) != len(b):  # the doubled system: x is the lower half
        kept = kept[len(b) :]
    return HHLResult(
        solution=kept * np.linalg.norm(b) / constant,
        success_probability=float(np.sum(np.abs(state[half:]) ** 2)),
        circuit=circuit,
        time=time,
        constant=constant,
    )


def layered_ansatz(n_qubits: int, n_layers: int = 4) -> Circuit:
    """The hardware-efficient circuit of Figure 3 of the VQLS paper.

    RY on every qubit, then ``n_layers`` times: CZ on the pairs (0,1), (2,3),
    ..., RY on those qubits, CZ on (1,2), (3,4), ..., RY on those qubits.
    """
    if n_qubits < 1 or n_layers < 0:
        raise ValueError("need n_qubits >= 1 and n_layers >= 0")
    count = 0

    def rotations(qubits):
        nonlocal count
        gates = [("ry", (q,), Parameter(count + i)) for i, q in enumerate(qubits)]
        count += len(gates)
        return gates

    gates = rotations(range(n_qubits))
    for _ in range(n_layers):
        for first in (0, 1):
            pairs = [(q, q + 1) for q in range(first, n_qubits - 1, 2)]
            gates += [("cz", pair) for pair in pairs]
            gates += rotations([q for pair in pairs for q in pair])
    return Circuit(n_qubits, gates)


def ising_linear_system(
    n_qubits: int, kappa: float, coupling: float = 0.1
) -> tuple[PauliSum, np.ndarray]:
    r"""The test problem of Eq. 26 of the VQLS paper.

    ``A = (sum X_j + J sum Z_j Z_{j+1} + eta) / zeta`` with largest eigenvalue 1
    and smallest ``1 / kappa``; ``b`` is the equal superposition.

    Returns:
        ``A`` and ``b``.
    """
    if not 1 <= n_qubits <= 10 or kappa <= 1:
        raise ValueError("need 1 <= n_qubits <= 10 and kappa > 1")
    n = n_qubits
    terms = [("I" * j + "X" + "I" * (n - j - 1), 1.0) for j in range(n)]
    terms += [("I" * j + "ZZ" + "I" * (n - j - 2), coupling) for j in range(n - 1)]
    values = np.linalg.eigvalsh(PauliSum(terms, n).matrix())
    eta = (values[-1] - kappa * values[0]) / (kappa - 1)
    zeta = values[-1] + eta
    terms = [(word, c / zeta) for word, c in [*terms, ("I" * n, eta)]]
    return PauliSum(terms, n), np.full(2**n, 2 ** (-n / 2))


def _local_projector(n: int) -> np.ndarray:
    """The diagonal of ``1 - 1/n sum_j |0_j><0_j|`` (Eq. 7)."""
    index = np.arange(2**n)
    return sum((index >> j) & 1 for j in range(n)) / n


def _recorder() -> tuple[list, object]:
    """A list, and the SciPy callback that adds each cost to it."""
    history: list[float] = []

    def record(intermediate_result):
        history.append(float(intermediate_result.fun))

    return history, record


@dataclass
class VQLSResult:
    """What :func:`vqls` found.

    Attributes:
        solution: ``x``, scaled to fit ``A x = b`` best.
        cost: The trained cost, 0 for an exact solution.
        error_bound: Upper limit of the trace distance between the state found
            and the true one (Eqs. 9 and 10).
        params: Angles of the ansatz.
        circuit: The ansatz with those angles.
        history: Cost after each optimizer step of the run that was kept.
    """

    solution: np.ndarray
    cost: float
    error_bound: float
    params: np.ndarray
    circuit: Circuit
    history: list[float]


def vqls(
    matrix,
    vector,
    ansatz: Circuit | None = None,
    *,
    cost: str = "local",
    n_layers: int = 4,
    n_starts: int = 3,
    initial_params=None,
    max_iterations: int = 500,
    seed: int = 0,
    backend: str | Backend = "qcml",
) -> VQLSResult:
    r"""Train a circuit whose state solves ``A x = b``.

    ``|psi> = A |x>``. The global cost is ``1 - |<b|psi>|^2 / <psi|psi>``
    (Eq. 5); the local cost averages over single qubits after undoing the
    preparation of ``b`` (Eqs. 6 and 7) and is easier to train for many qubits.
    Costs are computed exactly from the state vector and minimized with
    L-BFGS-B, using parameter-shift gradients. The paper uses other optimizers
    and measures the cost with Hadamard tests (:func:`vqls_hadamard_cost`).

    Args:
        matrix: ``A``, a matrix of size ``2**n`` or a :class:`PauliSum`.
        vector: ``b``.
        ansatz: Circuit of ``ry``/``rx``/``rz`` parameters, each used once
            (default: :func:`layered_ansatz`).
        cost: ``"local"`` or ``"global"``.
        n_layers: Layers of the default ansatz.
        n_starts: Random starting points tried; the best is kept.
        initial_params: Start here only.
        max_iterations: Limit of each optimization.
        seed: Seed of the starting points.
        backend: Name or :class:`~qcml.backends.Backend`.
    """
    a, b = _system(matrix, vector)
    n = len(b).bit_length() - 1
    if cost not in ("local", "global"):
        raise ValueError(f"cost must be 'local' or 'global', got {cost!r}")
    ansatz = layered_ansatz(n, n_layers) if ansatz is None else ansatz
    used = [v.index for g in ansatz.gates for v in g[2:] if isinstance(v, Parameter)]
    if (
        ansatz.n_qubits != n
        or sorted(used) != list(range(ansatz.n_params))
        or any(
            isinstance(v, Parameter)
            and (g[0] not in ("rx", "ry", "rz") or v.scale != 1)
            for g in ansatz.gates
            for v in g[2:]
        )
    ):
        raise ValueError(
            f"the ansatz needs {n} qubits, and parameters only as unscaled angles "
            "of rx, ry or rz, each used once"
        )
    backend = as_backend(backend)
    unit = b / np.linalg.norm(b)
    if cost == "global":
        middle = np.eye(len(b)) - np.outer(unit, unit.conj())
    else:
        prepare = state_preparation_circuit(unit)
        u = np.column_stack(
            [
                backend.state(
                    Circuit(
                        n,
                        [("x", (q,)) for q in range(n) if k >> (n - 1 - q) & 1]
                        + list(prepare.gates),
                    )
                )
                for k in range(len(b))
            ]
        )
        middle = (u * _local_projector(n)) @ u.conj().T
    hamiltonian = a.conj().T @ middle @ a
    gram = a.conj().T @ a
    p = ansatz.n_params
    shifts = np.vstack([np.zeros(p), np.eye(p), -np.eye(p)]) * np.pi / 2

    def value_and_gradient(params):
        states = np.asarray(backend.state(ansatz, params + shifts))
        top, bottom = (
            np.einsum("si,ij,sj->s", states.conj(), m, states).real
            for m in (hamiltonian, gram)
        )
        value = top[0] / bottom[0]
        d_top = (top[1 : p + 1] - top[p + 1 :]) / 2
        d_bottom = (bottom[1 : p + 1] - bottom[p + 1 :]) / 2
        return value, (d_top - value * d_bottom) / bottom[0]

    rng = np.random.default_rng(seed)
    if initial_params is None:
        starts = rng.uniform(-np.pi, np.pi, (max(1, n_starts), p))
    else:
        starts = [np.asarray(initial_params, dtype=float)]
    best = None
    for start in starts:
        history, record = _recorder()

        found = minimize(
            value_and_gradient,
            start,
            jac=True,
            method="L-BFGS-B",
            callback=record,
            options={"maxiter": max_iterations, "ftol": 1e-15, "gtol": 1e-10},
        )
        if best is None or found.fun < best[0].fun:
            best = found, history

    found, history = best
    state = np.asarray(backend.state(ansatz, found.x))
    psi = a @ state
    norm = np.vdot(psi, psi).real
    solution = state * np.vdot(psi, b) / norm
    # <x|H_G|x> >= eps^2 sigma_min^2, and H_G <= n H_L (Eqs. 8 and 9).
    hat = max(float(found.fun), 0.0) * norm * (n if cost == "local" else 1)
    smallest = np.linalg.svd(a, compute_uv=False)[-1]
    return VQLSResult(
        solution=solution,
        cost=float(found.fun),
        error_bound=float(min(1.0, np.sqrt(hat) / smallest)),
        params=found.x,
        circuit=ansatz.bind(found.x),
        history=history,
    )


def vqls_hadamard_cost(
    matrix: PauliSum,
    vector,
    circuit: Circuit,
    *,
    shots: int | None = None,
    seed: int = 0,
    backend: str | Backend = "qcml",
) -> float:
    r"""The local cost as hardware would measure it, with Hadamard tests.

    Every number ``<x| P_l U Z_j U^+ P_k |x>`` and ``<x| P_l P_k |x>`` (Eqs. 14
    to 18) is read from one extra qubit that controls the Pauli words.

    Args:
        matrix: ``A`` as a :class:`PauliSum` (its words are the unitaries).
        vector: ``b``.
        circuit: Ansatz with its values filled in, see :attr:`VQLSResult.circuit`.
        shots: Runs per circuit; ``None`` for exact chances.
        seed: Seed of the runs.
        backend: Name or :class:`~qcml.backends.Backend`.
    """
    if not isinstance(matrix, PauliSum):
        raise ValueError("the matrix must be a PauliSum")
    _, b = _system(matrix, vector)
    n = matrix.n_qubits
    backend = as_backend(backend)
    rng = np.random.default_rng(seed)
    prepare = Circuit(n + 1, _shifted(state_preparation_circuit(b).gates, 1))
    ansatz = _shifted(circuit.gates, 1)
    words = [word for word, _ in matrix]

    def controlled(word):
        return [
            ("controlled", (0, q + 1), 1, letter.lower())
            for q, letter in enumerate(word)
            if letter != "I"
        ]

    def test(middle) -> complex:
        parts = []
        for turn in ([], [("p", (0,), -np.pi / 2)]):  # real, imaginary part
            gates = [*ansatz, ("h", (0,)), *middle, *turn, ("h", (0,))]
            probs = np.asarray(backend.probabilities(Circuit(n + 1, gates)))
            zero = float(np.clip(probs[: 2**n].sum(), 0, 1))
            if shots is not None:
                zero = rng.binomial(shots, zero) / shots
            parts.append(2 * zero - 1)
        return complex(*parts)

    norm, ones = 0.0, 0.0
    for left, c_left in matrix:
        for right, c_right in zip(words, [c for _, c in matrix], strict=True):
            norm += c_left * c_right * test(controlled(right) + controlled(left)).real
            for j in range(n):
                middle = [
                    *controlled(right),
                    *prepare.inverse().gates,
                    ("controlled", (0, j + 1), 1, "z"),
                    *prepare.gates,
                    *controlled(left),
                ]
                ones += c_left * c_right * test(middle).real
    return float(0.5 - ones / (2 * n * norm))
