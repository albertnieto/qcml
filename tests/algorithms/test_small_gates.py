"""The algorithms' circuits can be rewritten in the small gates of hardware."""

from __future__ import annotations

import numpy as np
import pytest

from qcml.algorithms import (
    block_encode,
    grover,
    qsvt_circuit,
    szegedy_walk_circuit,
    trotter_circuit,
)
from qcml.circuits.decompose import decompose
from qcml.operators import PauliSum

HAMILTONIAN = PauliSum([("ZZ", 0.7), ("XI", -0.5), ("II", -0.2)])
MATRIX = np.array([[0.3, 0.2 - 0.1j], [0.5j, -0.4]])

CIRCUITS = {
    "trotter": trotter_circuit(HAMILTONIAN, 0.8, 2, 2),
    "grover": grover(3, ["011"]).circuit,
    "block_encoding_of_a_matrix": block_encode(MATRIX).circuit,
    "qsvt": qsvt_circuit(block_encode(HAMILTONIAN), [0.1, 0.2, 0.3]),
    "szegedy": szegedy_walk_circuit([[0.2, 0.8], [0.6, 0.4]]),
}


@pytest.mark.parametrize("name", CIRCUITS)
def test_decomposed_circuit_is_the_same(circuit_matrix, name):
    small = decompose(CIRCUITS[name])
    assert {gate[0] for gate in small.gates} <= {"rz", "ry", "cx", "gphase"}
    np.testing.assert_allclose(
        circuit_matrix(small), circuit_matrix(CIRCUITS[name]), atol=1e-9
    )
