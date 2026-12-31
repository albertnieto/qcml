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
"""Matrix product state (MPS) simulation.

The state of ``n`` qubits is kept as a chain of ``n`` arrays
``A[q]`` of shape ``(left, 2, right)``; its amplitude for bits ``s`` is the
product ``A[0][:, s0, :] @ A[1][:, s1, :] @ ...``. The size of the matrices
between two neighbours is the *bond dimension*. It stays small while the two
sides are little entangled, so circuits on many qubits fit; limiting it with
``max_bond`` makes the result approximate.

The methods are the standard ones:

* U. Schollwoeck, "The density-matrix renormalization group in the age of matrix
  product states" (2011, arXiv:1008.3477): the mixed canonical form
  (section 4), truncating the smallest singular values and the error bound
  (equation 58).
* G. Vidal, "Efficient classical simulation of slightly entangled quantum
  computations" (2003, arXiv:quant-ph/0301063): applying one- and two-qubit
  gates to neighbouring sites.
* A. Ferris and G. Vidal, "Perfect sampling with unitary tensor networks"
  (2012, arXiv:1201.3974): drawing samples one qubit after the other.

Versions read: arXiv:1008.3477v2, arXiv:quant-ph/0301063v2 and arXiv:1201.3974v3.
"""

from __future__ import annotations

import numpy as np

from qcml.backends.base import _check_words
from qcml.backends.density import MAX_LOOP
from qcml.circuits import Circuit
from qcml.circuits.classical import evaluate
from qcml.circuits.decompose import _prepare, rewrite
from qcml.circuits.matrices import gate_matrix

__all__ = ["MAX_BOND", "MatrixProductState", "simulate"]

# Without ``max_bond``, stop before the memory runs out.
MAX_BOND = 2048
_PAULI = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1, -1]),
}
_SWAP = np.eye(4)[[0, 2, 1, 3]]


class MatrixProductState:
    """A matrix product state that starts with all qubits 0.

    One array (the *centre*) holds the size of the state; all arrays left of it
    and right of it are isometries, which makes each truncation the best one.

    Args:
        n_qubits: Number of qubits.
        max_bond: Largest bond dimension to keep; ``None`` keeps everything.
        cutoff: Singular values smaller than this times the largest are dropped.

    Attributes:
        truncation_error: Sum over all truncations of the dropped share of the
            squared singular values. The exact state and this one differ by
            ``||exact - state||^2 <= 2 * truncation_error`` (Schollwoeck,
            equation 58).

    Raises:
        ValueError: For bad arguments.
    """

    def __init__(
        self, n_qubits: int, max_bond: int | None = None, cutoff: float = 1e-12
    ) -> None:
        if n_qubits < 1:
            raise ValueError(f"the number of qubits must be positive, got {n_qubits}")
        if max_bond is not None and (int(max_bond) != max_bond or max_bond < 1):
            raise ValueError(f"max_bond must be a positive integer, got {max_bond!r}")
        if not 0 <= cutoff < 1:
            raise ValueError(f"cutoff must be in [0, 1), got {cutoff!r}")
        self.n_qubits = int(n_qubits)
        self.max_bond = max_bond
        self.cutoff = float(cutoff)
        self.truncation_error = 0.0
        zero = np.array([1, 0], dtype=complex).reshape(1, 2, 1)
        self.tensors = [zero.copy() for _ in range(n_qubits)]
        self._centre = 0

    @property
    def bond_dimensions(self) -> list[int]:
        """The bond dimension between each pair of neighbours."""
        return [a.shape[2] for a in self.tensors[:-1]]

    def _move_centre(self, site: int) -> None:
        tensors = self.tensors
        while self._centre < site:
            i = self._centre
            left, _, right = tensors[i].shape
            q, r = np.linalg.qr(tensors[i].reshape(left * 2, right))
            tensors[i] = q.reshape(left, 2, -1)
            tensors[i + 1] = np.tensordot(r, tensors[i + 1], axes=1)
            self._centre += 1
        while self._centre > site:
            i = self._centre
            left, _, right = tensors[i].shape
            q, r = np.linalg.qr(tensors[i].reshape(left, 2 * right).conj().T)
            tensors[i] = q.conj().T.reshape(-1, 2, right)
            tensors[i - 1] = np.tensordot(tensors[i - 1], r.conj().T, axes=1)
            self._centre -= 1

    def _neighbours(self, matrix: np.ndarray, i: int) -> None:
        """A two-qubit gate on sites ``i`` and ``i + 1``, then truncate."""
        self._move_centre(i)
        a, b = self.tensors[i], self.tensors[i + 1]
        left, right = a.shape[0], b.shape[2]
        theta = np.tensordot(a, b, axes=1)  # (left, s, t, right)
        theta = np.einsum("uvst,lstr->luvr", matrix.reshape(2, 2, 2, 2), theta)
        u, values, vh = np.linalg.svd(
            theta.reshape(left * 2, 2 * right), full_matrices=False
        )
        keep = int(np.sum(values > self.cutoff * values[0]))
        if self.max_bond is not None:
            keep = min(keep, int(self.max_bond))
        elif keep > MAX_BOND:
            raise ValueError(
                f"the bond dimension passed {MAX_BOND}; set max_bond to approximate"
            )
        weights = values**2
        self.truncation_error += float(weights[keep:].sum() / weights.sum())
        kept = values[:keep] / np.linalg.norm(values[:keep])
        self.tensors[i] = u[:, :keep].reshape(left, 2, keep)
        self.tensors[i + 1] = (kept[:, None] * vh[:keep]).reshape(keep, 2, right)
        self._centre = i + 1

    def apply(self, matrix, qubits) -> None:
        """Apply a one- or two-qubit gate matrix.

        Qubits far apart are brought together with swaps and moved back.

        Raises:
            ValueError: For more than two qubits or a matrix that does not fit.
        """
        matrix = np.asarray(matrix, dtype=complex)
        qubits = [int(q) for q in qubits]
        if len(qubits) not in (1, 2) or matrix.shape != (2 ** len(qubits),) * 2:
            raise ValueError("apply takes a one- or two-qubit matrix")
        if len(set(qubits)) != len(qubits) or any(
            not 0 <= q < self.n_qubits for q in qubits
        ):
            raise ValueError(f"bad qubits {qubits}")
        if len(qubits) == 1:
            q = qubits[0]
            self.tensors[q] = np.einsum("st,ltr->lsr", matrix, self.tensors[q])
            return
        a, b = qubits
        if a > b:  # the matrix with its qubits the other way round
            matrix = _SWAP @ matrix @ _SWAP
            a, b = b, a
        for i in range(b - 1, a, -1):  # bring qubit b next to qubit a
            self._neighbours(_SWAP, i)
        self._neighbours(matrix, a)
        for i in range(a + 1, b):
            self._neighbours(_SWAP, i)

    def reduced_density_matrix(self, qubits) -> np.ndarray:
        """The density matrix of one or two qubits, the first most significant.

        Raises:
            ValueError: For other numbers of qubits or bad ones.
        """
        qubits = [int(q) for q in qubits]
        if len(qubits) not in (1, 2) or len(set(qubits)) != len(qubits):
            raise ValueError("give one or two different qubits")
        if any(not 0 <= q < self.n_qubits for q in qubits):
            raise ValueError(f"bad qubits {qubits}")
        if len(qubits) == 1:
            self._move_centre(qubits[0])
            tensor = self.tensors[qubits[0]]
            return np.einsum("lsr,ltr->st", tensor, tensor.conj())
        a, b = sorted(qubits)
        for i in range(b - 1, a, -1):  # bring qubit b next to qubit a
            self._neighbours(_SWAP, i)
        self._move_centre(a)
        theta = np.tensordot(self.tensors[a], self.tensors[a + 1], axes=1)
        rho = np.einsum("lstr,luvr->stuv", theta, theta.conj()).reshape(4, 4)
        for i in range(a + 1, b):
            self._neighbours(_SWAP, i)
        return rho if qubits[0] == a else _SWAP @ rho @ _SWAP

    def measure(self, qubit: int, rng: np.random.Generator) -> int:
        """Measure one qubit and update the state; returns 0 or 1."""
        self._move_centre(qubit)
        tensor = self.tensors[qubit]
        weights = np.sum(np.abs(tensor) ** 2, axis=(0, 2))
        outcome = int(rng.random() * weights.sum() >= weights[0])
        projected = np.zeros_like(tensor)
        projected[:, outcome] = tensor[:, outcome] / np.sqrt(weights[outcome])
        self.tensors[qubit] = projected
        return outcome

    def amplitude(self, bits: str) -> complex:
        """The amplitude of one basis state, such as ``"0110"``.

        Raises:
            ValueError: If ``bits`` does not fit the state.
        """
        if len(bits) != self.n_qubits or set(bits) - set("01"):
            raise ValueError(f"expected {self.n_qubits} bits, got {bits!r}")
        row = np.ones(1, dtype=complex)
        for tensor, bit in zip(self.tensors, bits, strict=True):
            row = row @ tensor[:, int(bit)]
        return complex(row[0])

    def state(self) -> np.ndarray:
        """The full state vector, for at most 20 qubits.

        Raises:
            ValueError: With more qubits.
        """
        if self.n_qubits > 20:
            raise ValueError(f"{self.n_qubits} qubits are too many for a state vector")
        out = np.ones((1, 1), dtype=complex)
        for tensor in self.tensors:
            out = np.tensordot(out, tensor, axes=1).reshape(-1, tensor.shape[2])
        return out[:, 0]

    def expectation(self, observable) -> float:
        """Expectation value of a Pauli word or of a sum of Pauli words.

        Args:
            observable: ``"ZIX"``, or pairs ``(word, coefficient)``.

        Raises:
            ValueError: If a word does not fit.
        """
        if isinstance(observable, str):
            observable = [(observable, 1.0)]
        observable = list(observable)
        _check_words(observable, self.n_qubits)
        total = 0.0
        for word, coefficient in observable:
            env = np.ones((1, 1), dtype=complex)
            for tensor, letter in zip(self.tensors, word, strict=True):
                ket = np.tensordot(env, tensor, axes=1)  # (bra, t, right)
                ket = np.einsum("st,btr->bsr", _PAULI[letter], ket)
                env = np.einsum("bsc,bsr->cr", tensor.conj(), ket)
            total += coefficient * env[0, 0].real
        return float(total)

    def sample(self, shots: int = 1024, seed: int = 0) -> np.ndarray:
        """Simulated measurements of all qubits; the state is not changed.

        Each qubit is drawn given the ones before it (Ferris and Vidal).

        Returns:
            Bits of shape ``(shots, n_qubits)``.

        Raises:
            ValueError: If ``shots`` is not a positive integer.
        """
        if int(shots) != shots or shots < 1:
            raise ValueError(f"shots must be a positive integer, got {shots!r}")
        self._move_centre(0)
        rng = np.random.default_rng(seed)
        shots = int(shots)
        rows = np.ones((shots, 1), dtype=complex)
        out = np.zeros((shots, self.n_qubits), dtype=np.int64)
        for q, tensor in enumerate(self.tensors):
            both = np.einsum("kl,lsr->ksr", rows, tensor)
            weights = np.sum(np.abs(both) ** 2, axis=2)
            ones = rng.random(shots) * weights.sum(axis=1) >= weights[:, 0]
            out[:, q] = ones
            chosen = np.arange(shots), out[:, q]
            rows = both[chosen] / np.sqrt(weights[chosen])[:, None]
        return out


def _apply_gate(mps: MatrixProductState, name: str, qubits, values) -> None:
    if name == "gphase":
        centre = mps._centre
        mps.tensors[centre] = mps.tensors[centre] * np.exp(1j * values[0])
    elif name in ("delay", "barrier"):
        return
    elif len(qubits) <= 2 and name != "amplitudes":
        mps.apply(gate_matrix(name, len(qubits), values), qubits)
    else:  # larger gates: write them with one- and two-qubit gates
        parts = (
            _prepare(values[0], qubits)
            if name == "amplitudes"
            else rewrite(name, qubits, tuple(values))
        )
        for part, wires, *angles in parts:
            _apply_gate(mps, part, wires, angles)


def _run(gates, mps: MatrixProductState, bits: list, rng) -> None:
    for name, qubits, *values in gates:
        if name == "measure":
            bits[values[0]] = mps.measure(qubits[0], rng)
        elif name == "reset":
            if mps.measure(qubits[0], rng):
                mps.apply(_PAULI["X"], qubits)
        elif name == "set":
            index, expression = values
            bits[index] = int(evaluate(expression, bits)) & 1
        elif name == "if":
            condition, then, other = values
            _run(then if evaluate(condition, bits) else other, mps, bits, rng)
        elif name == "while":
            condition, body = values
            for _ in range(MAX_LOOP):
                if not evaluate(condition, bits):
                    break
                _run(body, mps, bits, rng)
            else:
                raise ValueError(
                    f"a while loop does not end: still running after {MAX_LOOP} rounds"
                )
        else:
            _apply_gate(mps, name, qubits, values)


def simulate(
    circuit: Circuit,
    params=None,
    *,
    max_bond: int | None = None,
    cutoff: float = 1e-12,
    seed: int = 0,
) -> MatrixProductState:
    """Run a circuit as a matrix product state.

    Args:
        circuit: The circuit; measurements and ``if`` are allowed.
        params: Values of the parameters, one set.
        max_bond: Largest bond dimension to keep; ``None`` keeps everything.
        cutoff: Singular values smaller than this times the largest are dropped.
        seed: Seed of the measurement results inside the circuit.

    Returns:
        The state after one run.

    Raises:
        ValueError: For bad arguments, or a bond dimension above 2048 without
            ``max_bond``.

    Examples:
        >>> from qcml.circuits import Circuit
        >>> from qcml.mps import simulate
        >>> ghz = [("h", (0,))] + [("cx", (q, q + 1)) for q in range(49)]
        >>> state = simulate(Circuit(50, ghz))
        >>> max(state.bond_dimensions), round(state.expectation("Z" * 50), 6)
        (2, 1.0)
    """
    params = np.asarray(circuit.check_params(params), dtype=float)
    if params.ndim != 1:
        raise ValueError("the MPS simulator takes no batch of parameters")
    mps = MatrixProductState(circuit.n_qubits, max_bond, cutoff)
    bits = [0] * circuit.n_bits
    _run(circuit.resolved(params), mps, bits, np.random.default_rng(seed))
    return mps
