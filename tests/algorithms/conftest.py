"""Helpers for the algorithm tests."""

from __future__ import annotations

import numpy as np
import pytest

from qcml.backends import get_backend
from qcml.circuits import Circuit


@pytest.fixture
def circuit_matrix():
    """The full matrix of a circuit, column by column from a backend."""

    def matrix(circuit: Circuit, backend: str = "pennylane") -> np.ndarray:
        n = circuit.n_qubits
        columns = []
        for index in range(2**n):
            flips = [("x", (q,)) for q in range(n) if index >> (n - 1 - q) & 1]
            prepared = Circuit(n, [*flips, *circuit.gates])
            columns.append(np.asarray(get_backend(backend).state(prepared)))
        return np.stack(columns, axis=1)

    return matrix
