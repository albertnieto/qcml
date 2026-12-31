"""Kernels of an :class:`qcml.encoding.Encoding` against the same circuit written in PennyLane."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from qcml import kernels
from qcml.encoding import Encoding


class Written(Encoding):
    def gates(self, x):
        return [
            ("ry", (0,), x[0]),
            ("ry", (1,), x[1]),
            ("h", (2,)),
            ("cx", (0, 1)),
            ("rzz", (1, 2), x[0] * x[1]),
            ("rx", (2,), x[2]),
        ]


def written(x, wires):
    qml = pytest.importorskip("pennylane")
    qml.RY(x[0], wires[0])
    qml.RY(x[1], wires[1])
    qml.Hadamard(wires[2])
    qml.CNOT([wires[0], wires[1]])
    qml.IsingZZ(x[0] * x[1], [wires[1], wires[2]])
    qml.RX(x[2], wires[2])


@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("fidelity_kernel", {}),
        (
            "noisy_fidelity_kernel",
            {
                "single_qubit_error": 0.03,
                "two_qubit_error": 0.08,
                "readout_error": 0.02,
            },
        ),
        ("shadow_kernel", {"shots": 50}),
        ("projected_kernel", {}),
        ("projected_kernel", {"gamma": 0.3}),
    ],
)
def test_an_encoding_gives_the_kernel_of_the_pennylane_circuit(name, options):
    pytest.importorskip("pennylane")
    pytest.importorskip("jax")
    rng = np.random.default_rng(0)
    X, Y = rng.uniform(-2, 2, (5, 3)), rng.uniform(-2, 2, (4, 3))
    ours = getattr(kernels, name)(Written(), **options)
    theirs = getattr(kernels, name)(written, **options)
    for A, B in ((X, X), (X, Y)):
        np.testing.assert_allclose(
            ours.gram_matrix(A, B), theirs.gram_matrix(A, B), atol=1e-10
        )


def test_an_encoding_needs_no_pennylane_or_jax():
    code = """
import sys
import numpy as np
from qcml import kernels
from qcml.encoding import AngleEncoding

X = np.array([[0.1, 0.2], [0.5, 0.6]])
for build in ("fidelity_kernel", "noisy_fidelity_kernel", "shadow_kernel",
              "projected_kernel"):
    assert getattr(kernels, build)(AngleEncoding()).gram_matrix(X, X).shape == (2, 2)
assert not {"jax", "pennylane"} & set(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_what_an_encoding_does_not_take():
    with pytest.raises(ValueError, match="number of qubits"):
        kernels.fidelity_kernel(Written(), n_qubits=3)
    with pytest.raises(ValueError, match="no params"):
        kernels.fidelity_kernel(Written()).gram_matrix([[0.0] * 3], [[0.0] * 3], 1.0)
    with pytest.raises(ValueError, match="Pauli words"):
        kernels.projected_kernel(Written(), observables=[3]).features([[0.0] * 3])
