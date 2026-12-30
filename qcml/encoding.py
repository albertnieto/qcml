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
r"""Data encodings: how a data point is written into qubits.

An :class:`Encoding` is a circuit whose rotation angles depend on the data. You
define only :meth:`Encoding.gates`; from it you get

* the circuit for a data point, to run on any backend,
* its quantum kernel :math:`k(x, y) = |\langle\psi(y)|\psi(x)\rangle|^2`, which
  every qcml kernel model accepts (``SVCCustom(kernel=AngleEncoding())``),
* exact derivatives with respect to the data, and
* :meth:`Encoding.apply`, to use it inside your own PennyLane circuit.

The derivatives use that every rotation :math:`R(\theta) = e^{-i\theta P/2}`
obeys :math:`\partial_\theta R(\theta) = \tfrac12 R(\theta + \pi)`, together
with the chain rule for the angles. The slopes of the angles of your own encodings
come from JAX; the encodings in this file do not need it.

Example:
    >>> import numpy as np
    >>> from qcml.encoding import AngleEncoding
    >>> encoding = AngleEncoding()
    >>> round(float(encoding([0.3], [1.0])), 6)  # cos((1.0 - 0.3) / 2) ** 2
    0.882421
    >>> encoding.expectation_derivative([0.3], [("Z", 1.0)]).round(6)  # -sin(0.3)
    array([-0.29552])
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from qcml._extras import needed_for
from qcml.backends import get_backend
from qcml.circuits import Circuit, Parameter

__all__ = [
    "AngleEncoding",
    "ChebyshevEncoding",
    "Encoding",
    "HardwareEfficientEncoding",
    "IQPEncoding",
]

# Names in qcml and in PennyLane.
_ROTATIONS = {
    "rx": "RX",
    "ry": "RY",
    "rz": "RZ",
    "rxx": "IsingXX",
    "ryy": "IsingYY",
    "rzz": "IsingZZ",
    "pauli_rot": "PauliRot",
}
_FIXED = {
    "h": "Hadamard",
    "x": "PauliX",
    "y": "PauliY",
    "z": "PauliZ",
    "cx": "CNOT",
    "cz": "CZ",
    "swap": "SWAP",
}
_TINY = 1e-30


def _jax():
    """JAX with 64-bit numbers."""
    with needed_for("the derivative of your own encoding"):
        import jax

    jax.config.update("jax_enable_x64", True)
    return jax


def _arccos(value):
    if isinstance(value, (np.ndarray, np.generic)):
        with np.errstate(invalid="ignore"):  # not a number outside [-1, 1]
            return np.arccos(value)
    return _jax().numpy.arccos(value)


class Encoding(ABC):
    """Base class of data encodings; see the module for what you get.

    To write your own, define :meth:`gates` (and :meth:`n_qubits` if it is not
    one qubit per feature).

    Example:
        >>> from qcml.encoding import Encoding
        >>> class Product(Encoding):
        ...     def gates(self, x):
        ...         return [("ry", (0,), x[0] * x[1]), ("ry", (1,), x[1])]
        >>> Product().circuit([2.0, 0.5]).n_qubits
        2
    """

    def n_qubits(self, n_features: int) -> int:
        """Qubits used for data with ``n_features`` features."""
        return n_features

    @abstractmethod
    def gates(self, x) -> list[tuple]:
        """The gates for one data point, as in a :class:`~qcml.circuits.Circuit`.

        Rotations are ``rx``, ``ry``, ``rz``, ``rxx``, ``ryy``, ``rzz`` and
        ``pauli_rot``; their angle may be any expression of ``x`` written with
        ``jax.numpy``. Fixed gates are ``h``, ``x``, ``y``, ``z``, ``cx``,
        ``cz`` and ``swap``. Which gates there are may depend on the number of
        features, not on their values.
        """

    def _checked_gates(self, x) -> list[tuple]:
        gates = self.gates(x)
        for gate in gates:
            if gate[0] not in _ROTATIONS and gate[0] not in _FIXED:
                raise ValueError(f"an encoding cannot use the gate {gate[0]!r}")
        return gates

    @property
    def _plain(self) -> bool:
        """Whether :meth:`gates` is one of this file, which works on NumPy arrays."""
        return type(self).gates.__module__ == __name__

    def _given(self, x):
        """``x`` as :meth:`gates` gets it: a JAX array for encodings of users."""
        if not self._plain:
            try:
                return _jax().numpy.asarray(x, dtype=float)
            except ModuleNotFoundError:
                pass
        return np.asarray(x, dtype=float)

    @property
    def __name__(self) -> str:
        return type(self).__name__

    # ------------------------------------------------------------ one point

    def template(self, n_features: int) -> Circuit:
        """The circuit with a :class:`~qcml.circuits.Parameter` for each angle."""
        gates, index = [], 0
        for name, qubits, *values in self._checked_gates(
            self._given(np.zeros(n_features))
        ):
            if name in _ROTATIONS:
                gates.append((name, qubits, Parameter(index), *values[1:]))
                index += 1
            else:
                gates.append((name, qubits))
        return Circuit(self.n_qubits(n_features), gates)

    def _angle_values(self, x) -> list:
        return [g[2] for g in self._checked_gates(x) if g[0] in _ROTATIONS]

    def angles(self, x) -> np.ndarray:
        """The rotation angles for ``x``, in the order of :meth:`template`."""
        return np.array(self._angle_values(self._given(x)), dtype=float)

    def angle_jacobian(self, x) -> np.ndarray:
        """How each angle changes with each feature, ``(n_angles, n_features)``."""
        if self._plain:
            # f(x + ih) = f(x) + ih f'(x): exact to rounding for a tiny h.
            moved = np.asarray(x, dtype=float) + 1j * _TINY * np.eye(len(x))
            slopes = np.array([self._angle_values(row) for row in moved]).imag / _TINY
            # Beyond this, the slope is infinite: 1e8 is the largest that numbers
            # just below 1 can give for arccos.
            jacobian = np.where(np.abs(slopes) < 1e10, slopes, np.inf).T
        else:
            jax = _jax()

            def angles(x):
                values = self._angle_values(x)
                return jax.numpy.stack([jax.numpy.asarray(v, float) for v in values])

            jacobian = np.asarray(jax.jacfwd(angles)(self._given(x)))
        if not np.isfinite(jacobian).all():
            raise ValueError(f"the angles have no derivative at x = {np.asarray(x)}")
        return jacobian

    def circuit(self, x) -> Circuit:
        """The circuit that prepares the state of ``x``."""
        x = np.asarray(x, dtype=float)
        angles = self.angles(x)
        if not np.isfinite(angles).all():
            raise ValueError(f"the encoding is not defined at x = {x}")
        return self.template(len(x)).bind(angles)

    def apply(self, x, wires: Sequence | None = None) -> None:
        """Apply the gates inside a PennyLane circuit; ``x`` may be a JAX value."""
        with needed_for("Encoding.apply"):
            import pennylane as qml

        wires = list(range(self.n_qubits(len(x)))) if wires is None else list(wires)
        for name, qubits, *values in self._checked_gates(x):
            targets = [wires[q] for q in qubits]
            if name == "pauli_rot":
                qml.PauliRot(values[0], values[1], wires=targets)
            elif name in _ROTATIONS:
                getattr(qml, _ROTATIONS[name])(values[0], wires=targets)
            else:
                getattr(qml, _FIXED[name])(wires=targets)

    def state_derivative(self, x, backend=None) -> np.ndarray:
        r""":math:`\partial\psi(x)/\partial x_i`, shape ``(n_features, 2**n)``.

        Needs a simulator: a hardware backend gives no state.
        """
        x = np.asarray(x, dtype=float)
        backend = _backend(backend)
        angles, jacobian = self.angles(x), self.angle_jacobian(x)
        template = self.template(len(x))
        used = np.flatnonzero(np.abs(jacobian).sum(axis=1))
        out = np.zeros((len(x), 2**template.n_qubits), dtype=complex)
        if len(used):
            moved = np.tile(angles, (len(used), 1))
            moved[np.arange(len(used)), used] += np.pi
            states = np.asarray(backend.state(template, moved))
            out = 0.5 * jacobian[used].T @ states
        return out

    def expectation(self, x, observable, backend=None) -> float:
        """The average of ``observable`` (Pauli words with weights) for ``x``."""
        backend = _backend(backend)
        return float(backend.expectation(self.circuit(x), observable))

    def expectation_derivative(self, x, observable, backend=None) -> np.ndarray:
        """How :meth:`expectation` changes with each feature.

        Uses the parameter-shift rule, so it also works on a hardware backend.
        """
        x = np.asarray(x, dtype=float)
        backend = _backend(backend)
        by_angle = backend.gradient(self.template(len(x)), observable, self.angles(x))
        return by_angle @ self.angle_jacobian(x)

    # ------------------------------------------------------------ kernel

    def _states(self, X: np.ndarray, backend) -> np.ndarray:
        angles = np.stack([self.angles(x) for x in X])
        if not np.isfinite(angles).all():
            raise ValueError("the encoding is not defined at some data points")
        return np.asarray(backend.state(self.template(X.shape[1]), angles))

    def gram_matrix(self, X1, X2, backend=None) -> np.ndarray:
        """The kernel between every point of ``X1`` and of ``X2``."""
        X1, X2 = _points(X1, X2)
        backend = _backend(backend)
        if getattr(backend, "counts_only", False):
            return backend.overlaps(
                [self.circuit(x) for x in X1], [self.circuit(x) for x in X2]
            )
        states1 = self._states(X1, backend)
        states2 = states1 if np.array_equal(X1, X2) else self._states(X2, backend)
        return np.abs(states1 @ states2.conj().T) ** 2

    def __call__(self, x1, x2, backend=None):
        """The kernel of one pair of points."""
        return self.gram_matrix([x1], [x2], backend=backend)[0, 0]

    def kernel_derivative(self, X1, X2, backend=None) -> np.ndarray:
        r""":math:`\partial k(x, y)/\partial x_i` for ``x`` in ``X1``, ``y`` in ``X2``.

        Returns:
            Shape ``(n1, n2, n_features)``.
        """
        X1, X2 = _points(X1, X2)
        backend = _backend(backend)
        states1, states2 = self._states(X1, backend), self._states(X2, backend)
        slopes = np.stack([self.state_derivative(x, backend) for x in X1])
        overlap = states1 @ states2.conj().T
        change = np.einsum("ias,js->ija", slopes, states2.conj())
        return 2 * np.real(overlap.conj()[:, :, None] * change)


def _backend(backend):
    """A backend object from a name, an object or ``None`` (qcml's own)."""
    if backend is None or isinstance(backend, str):
        return get_backend(backend or "qcml")
    return backend


def _points(X1, X2) -> tuple[np.ndarray, np.ndarray]:
    X1, X2 = (np.atleast_2d(np.asarray(X, dtype=float)) for X in (X1, X2))
    if X1.ndim != 2 or X2.ndim != 2 or X1.shape[1] != X2.shape[1]:
        raise ValueError("X1 and X2 must be tables with the same number of features")
    return X1, X2


class _Repeated(Encoding):
    """Encodings that may use more qubits than features, repeating them."""

    def __init__(self, n_qubits: int | None = None, layers: int = 1):
        if layers < 1 or (n_qubits is not None and n_qubits < 1):
            raise ValueError("n_qubits and layers must be at least 1")
        self.qubits = n_qubits
        self.layers = layers

    def n_qubits(self, n_features: int) -> int:
        if self.qubits is None:
            return n_features
        if self.qubits < n_features:
            raise ValueError(f"{n_features} features need at least {n_features} qubits")
        return self.qubits

    def __repr__(self) -> str:
        arguments = ", ".join(f"{k}={v!r}" for k, v in vars(self).items())
        return f"{type(self).__name__}({arguments})"


class AngleEncoding(_Repeated):
    """One rotation per qubit by a feature (feature ``q mod d`` on qubit ``q``).

    Args:
        rotation: ``"X"``, ``"Y"`` or ``"Z"``.
        n_qubits: Qubits (default: one per feature).
        layers: How often it is repeated, with a chain of ``CNOT`` between.
    """

    def __init__(self, rotation: str = "Y", n_qubits=None, layers: int = 1):
        super().__init__(n_qubits, layers)
        if rotation not in ("X", "Y", "Z"):
            raise ValueError(f"rotation must be X, Y or Z, got {rotation!r}")
        self.rotation = rotation

    def gates(self, x):
        n, out = self.n_qubits(len(x)), []
        for layer in range(self.layers):
            if layer:
                out += [("cx", (q, q + 1)) for q in range(n - 1)]
            name = "r" + self.rotation.lower()
            out += [(name, (q,), x[q % len(x)]) for q in range(n)]
        return out


class ChebyshevEncoding(_Repeated):
    r""":math:`RY(m \arccos x)`: expectation values become Chebyshev polynomials.

    Qubit ``q`` gets feature ``q mod d`` with degree ``m = q // d + 1``. The
    features must lie strictly between -1 and 1 where derivatives are needed
    (Kyriienko, Paine and Elfving, 2021).

    Args:
        n_qubits, layers: As for :class:`AngleEncoding`.
    """

    def gates(self, x):
        d, n, out = len(x), self.n_qubits(len(x)), []
        for layer in range(self.layers):
            if layer:
                out += [("cx", (q, q + 1)) for q in range(n - 1)]
            out += [("ry", (q,), (q // d + 1) * _arccos(x[q % d])) for q in range(n)]
        return out


class IQPEncoding(_Repeated):
    """Hadamards, ``RZ(x_i)``, then ``RZZ(x_i x_j)`` for every pair of qubits.

    Gives the values of ``iqp_embedding_kernel``.

    Args:
        n_qubits, layers: As for :class:`AngleEncoding`.
    """

    def gates(self, x):
        n, d, out = self.n_qubits(len(x)), len(x), []
        for _ in range(self.layers):
            out += [("h", (q,)) for q in range(n)]
            out += [("rz", (q,), x[q % d]) for q in range(n)]
            out += [
                ("rzz", (i, j), x[i % d] * x[j % d])
                for i in range(n)
                for j in range(i + 1, n)
            ]
        return out


class HardwareEfficientEncoding(_Repeated):
    """``RY(x_i)``, ``RZ(x_i)`` and a chain of ``CNOT``, repeated.

    Args:
        n_qubits, layers: As for :class:`AngleEncoding`.
    """

    def __init__(self, n_qubits=None, layers: int = 2):
        super().__init__(n_qubits, layers)

    def gates(self, x):
        n, out = self.n_qubits(len(x)), []
        for _ in range(self.layers):
            for q in range(n):
                out += [(name, (q,), x[q % len(x)]) for name in ("ry", "rz")]
            out += [("cx", (q, q + 1)) for q in range(n - 1)]
        return out
