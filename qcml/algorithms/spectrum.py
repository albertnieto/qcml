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
r"""What a circuit can do: its frequencies and its Lie algebra.

**Fourier spectrum** (Schuld, Sweke and Meyer, arXiv:2008.08605). If data
enters a circuit through rotations, an expectation value is a sum of waves,
:math:`f(x) = \sum_\omega c_\omega e^{i\omega x}`. Which frequencies
:math:`\omega` appear is fixed by the circuit (:func:`frequencies`); training
only changes the :math:`c_\omega` (:func:`fourier_coefficients`).

**Dynamical Lie algebra** (Larocca et al., arXiv:2105.14377; Ragone et al.,
arXiv:2309.09342). The generators of the trainable gates, closed under
commutators, give the directions the circuit can ever move in. For many
circuits, costs vary about like ``1 / dimension``, so a dimension that grows
exponentially with the qubits means a barren plateau
(:func:`lie_algebra_dimension`).

Example:
    >>> from qcml.algorithms.spectrum import lie_algebra_dimension
    >>> lie_algebra_dimension(["X", "Z"])  # all rotations of one qubit
    3

Versions read: arXiv:2008.08605v2, arXiv:2105.14377v3 and arXiv:2309.09342v3.
Differs: the algebra is closed numerically, with a tolerance and a largest dimension.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import product

import numpy as np

from qcml.circuits import Circuit, Parameter
from qcml.circuits.matrices import gate_matrix
from qcml.operators import PauliSum

__all__ = ["fourier_coefficients", "frequencies", "lie_algebra_dimension"]

_MAX_QUBITS = 6
_ROTATIONS = ("rx", "ry", "rz", "rxx", "ryy", "rzz", "pauli_rot")
_CONTROLLED = ("crz", "cu", "controlled")


def frequencies(circuit: Circuit, inputs: Sequence[int]) -> list[np.ndarray]:
    r"""The frequencies each data parameter can have.

    Args:
        circuit: The circuit.
        inputs: Numbers of the parameters that hold data; the others are
            trainable.

    Returns:
        For each input, the sorted array of frequencies (negative and positive).
        Some may have coefficient zero for a particular circuit and
        measurement.

    Raises:
        ValueError: If an input is not a parameter, or enters a gate other than
            a rotation, ``p``, ``cp`` or ``crz``.

    Example:
        >>> from qcml.circuits import Circuit, Parameter
        >>> twice = Circuit(1, [("rx", (0,), Parameter(0))] * 2)
        >>> frequencies(twice, [0])[0].tolist()
        [-2.0, -1.0, 0.0, 1.0, 2.0]
    """
    out = []
    for index in inputs:
        if not 0 <= index < circuit.n_params:
            raise ValueError(f"the circuit has no parameter {index}")
        found = {0.0}
        for gate in circuit.gates:
            for value in gate[2:]:
                if not isinstance(value, Parameter) or value.index != index:
                    continue
                s = float(value.scale)
                if gate[0] in _ROTATIONS or gate[0] in ("p", "cp"):
                    steps = (-s, 0.0, s)
                elif gate[0] == "crz":  # eigenvalues 0, 0, -s/2, s/2
                    steps = (-s, -s / 2, 0.0, s / 2, s)
                else:
                    raise ValueError(
                        f"frequencies of data in {gate[0]!r} are not supported"
                    )
                found = {round(a + b, 10) for a, b in product(found, steps)}
        out.append(np.array(sorted(found)))
    return out


def fourier_coefficients(f: Callable, n_inputs: int, degree: int) -> np.ndarray:
    r"""The coefficients :math:`c_\omega` of ``f``, for whole-number frequencies.

    ``f`` is evaluated on ``2 degree + 1`` points per input. The result is exact
    if ``f`` has no frequency above ``degree`` (use the largest value of
    :func:`frequencies`); higher ones would be mixed into lower ones.

    Args:
        f: ``f(x) -> float`` for ``x`` of length ``n_inputs``.
        n_inputs: Number of inputs.
        degree: Highest frequency.

    Returns:
        Complex array with ``n_inputs`` axes of length ``2 degree + 1``; index
        ``k`` (also negative) holds frequency ``k``, as in ``numpy.fft``.

    Raises:
        ValueError: If the sizes are below 1 or need too many points.

    Example:
        >>> import numpy as np
        >>> c = fourier_coefficients(lambda x: float(np.cos(2 * x[0])), 1, 3)
        >>> [round(float(abs(v)), 3) for v in c]  # frequencies 0 1 2 3 -3 -2 -1
        [0.0, 0.0, 0.5, 0.0, 0.0, 0.5, 0.0]
    """
    if n_inputs < 1 or degree < 1:
        raise ValueError("n_inputs and degree must be at least 1")
    size = 2 * degree + 1
    if size**n_inputs > 100_000:
        raise ValueError(f"{size**n_inputs} points are too many")
    grid = 2 * np.pi * np.arange(size) / size
    values = np.array(
        [float(f(np.array(point))) for point in product(grid, repeat=n_inputs)]
    )
    return np.fft.fftn(values.reshape((size,) * n_inputs)) / size**n_inputs


def _on(matrix: np.ndarray, qubits: tuple, n: int) -> np.ndarray:
    """``matrix`` acting on ``qubits`` of ``n``, as a full matrix."""
    k = len(qubits)
    full = np.eye(2**n, dtype=complex).reshape((2,) * n + (2**n,))
    moved = np.tensordot(
        matrix.reshape((2,) * (2 * k)), full, axes=(range(k, 2 * k), qubits)
    )
    return np.moveaxis(moved, range(k), qubits).reshape(2**n, 2**n)


def _matrix_of(gate: tuple, values: list, n: int) -> np.ndarray:
    name, qubits = gate[0], gate[1]
    if name == "pauli_rot":
        word = values[1]
        flip = _on(np.eye(2 ** len(qubits)), qubits, n)
        pauli = PauliSum([(word, 1.0)]).matrix()
        angle = float(values[0])
        return np.cos(angle / 2) * flip - 1j * np.sin(angle / 2) * _on(pauli, qubits, n)
    if name == "unitary":
        return _on(np.asarray(values[0]), qubits, n)
    return _on(gate_matrix(name, len(qubits), values), qubits, n)


def _circuit_generators(circuit: Circuit) -> list[np.ndarray]:
    """``V^dagger G V`` of every trainable value, ``V`` the gates before it."""
    n = circuit.n_qubits
    circuit.require_static()
    before = np.eye(2**n, dtype=complex)
    out = []
    for gate in circuit.gates:
        name, _, *values = gate
        if name in ("gphase", "barrier", "delay"):
            continue
        if name == "amplitudes" or name == "controlled":
            raise ValueError(f"the Lie algebra of {name!r} gates is not supported")
        # the gate as it is when every parameter is zero
        fixed = [v.offset if isinstance(v, Parameter) else v for v in values]
        for slot, value in enumerate(values):
            if not isinstance(value, Parameter) or value.scale == 0:
                continue
            h = 1e-5
            moved = list(fixed)
            moved[slot] = fixed[slot] + h
            up = _matrix_of(gate, moved, n)
            moved[slot] = fixed[slot] - h
            down = _matrix_of(gate, moved, n)
            here = _matrix_of(gate, fixed, n)
            generator = 1j * (up - down) / (2 * h) @ here.conj().T
            out.append(before.conj().T @ generator @ before)
        before = _matrix_of(gate, fixed, n) @ before
    return out


def _vectors(matrices: np.ndarray) -> np.ndarray:
    """Hermitian matrices as real vectors, one per row, with the same lengths.

    The real part is symmetric and the imaginary part antisymmetric, so their sum
    holds both.
    """
    return (matrices.real + matrices.imag).reshape(len(matrices), -1)


def _matrices(vectors: np.ndarray, size: int) -> np.ndarray:
    """The inverse of :func:`_vectors`."""
    square = vectors.reshape(-1, size, size)
    other = square.transpose(0, 2, 1)
    return (square + other) / 2 + 0.5j * (square - other)


def lie_algebra_dimension(
    generators, max_dimension: int | None = None, tolerance: float = 1e-7
) -> int:
    """The dimension of the dynamical Lie algebra.

    Args:
        generators: A :class:`~qcml.circuits.Circuit` (its parameterised gates,
            as moved by the fixed gates before them), or a list of Pauli words
            or :class:`~qcml.operators.PauliSum` of the same size. A parameter
            used in several gates counts each gate on its own.
        max_dimension: Stop, and return this, when the dimension reaches it.
        tolerance: Smallest part that counts as a new direction.

    Returns:
        The dimension: at most ``4**n - 1``. The identity (a global phase) is
        not counted.

    Raises:
        ValueError: For more than 6 qubits or unsupported gates.

    Example:
        >>> from qcml.algorithms.spectrum import lie_algebra_dimension
        >>> # nearest-neighbour Ising chain: grows like n**2, trainable
        >>> lie_algebra_dimension(["XII", "IXI", "IIX", "ZZI", "IZZ"])
        15
    """
    if isinstance(generators, Circuit):
        if generators.n_qubits > _MAX_QUBITS:
            raise ValueError(f"at most {_MAX_QUBITS} qubits")
        start = _circuit_generators(generators)
        size = 2**generators.n_qubits
    else:
        sums = [PauliSum([(g, 1.0)]) if isinstance(g, str) else g for g in generators]
        if not sums or len({s.n_qubits for s in sums}) != 1:
            raise ValueError("give generators of one size")
        if sums[0].n_qubits > _MAX_QUBITS:
            raise ValueError(f"at most {_MAX_QUBITS} qubits")
        start = [s.matrix() for s in sums]
        size = 2 ** sums[0].n_qubits
    if not start:
        return 0
    start = np.stack(start)
    trace = np.einsum("kii->k", start) / size
    start = start - trace[:, None, None] * np.eye(size)

    limit = size**2 - 1 if max_dimension is None else max_dimension
    basis = np.zeros((0, size**2))
    elements: list[np.ndarray] = []

    def add(candidates: np.ndarray) -> None:
        nonlocal basis
        rows = _vectors(candidates)
        for _ in range(2):  # twice, against rounding
            rows = rows - (rows @ basis.T) @ basis
            rows = rows[np.linalg.norm(rows, axis=1) > tolerance]
        if not len(rows):
            return
        _, values, directions = np.linalg.svd(rows, full_matrices=False)
        new = directions[values > tolerance][: limit - len(basis)]
        if not len(new):
            return
        basis = np.vstack([basis, new])
        elements.extend(_matrices(new, size))

    add(start)
    seeds = np.stack(elements) if elements else np.zeros((0, size, size))
    done = 0
    # every element of the algebra is a chain of commutators with the generators
    while done < len(elements) < limit:
        batch = np.stack(elements[done : done + 32])
        done += len(batch)
        commutators = 1j * (seeds[:, None] @ batch[None] - batch[None] @ seeds[:, None])
        add(commutators.reshape(-1, size, size))
    return len(elements)
