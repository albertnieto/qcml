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

"""M1: how far are the numbers of qcml from an independent reference?

Every row compares qcml with something that does not use qcml: scikit-learn, Qiskit,
a formula from a paper or a direct matrix calculation in NumPy. The script fails when
a difference is larger than the tolerance of its row.

    python paper/experiments/agreement.py OUTPUT_DIR
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import common
import jax
import numpy as np
from common import X, Y, Z
from numpy.polynomial import chebyshev
from scipy.linalg import expm
from sklearn.gaussian_process import kernels as gp
from sklearn.metrics import pairwise

jax.config.update("jax_enable_x64", True)

EXACT = 1e-10  # rounding only
SOLVED = 1e-5  # the result of an optimizer or of a numerical solve
CHECKS: list[tuple[str, str, str, float, Callable]] = []


def check(area: str, name: str, reference: str, tolerance: float = EXACT):
    """Register a function that returns ``(qcml values, reference values)``."""

    def register(function):
        CHECKS.append((area, name, reference, tolerance, function))
        return function

    return register


# ------------------------------------------------------------------ classical kernels
N_POINTS, N_FEATURES = 40, 5
_rng = np.random.default_rng(0)
A, B = _rng.normal(size=(2, N_POINTS, N_FEATURES))
P, Q = np.abs(A), np.abs(B)
LAG = A[:, None] - B[None]


def _spectral(weights, means, variances):
    return sum(
        w
        * np.prod(
            np.exp(-2 * np.pi**2 * LAG**2 * v) * np.cos(2 * np.pi * LAG * m), axis=-1
        )
        for w, m, v in zip(weights, means, variances, strict=True)
    )


def _arc_cosine():
    """Cho and Saul (2009), order 1."""
    lengths = np.outer(np.linalg.norm(A, axis=1), np.linalg.norm(B, axis=1))
    angle = np.arccos(np.clip(A @ B.T / lengths, -1, 1))
    return lengths / np.pi * (np.sin(angle) + (np.pi - angle) * np.cos(angle))


MIX = {
    "weights": np.array([0.3, 1.2]),
    "means": np.linspace(0.1, 0.6, 2 * N_FEATURES).reshape(2, -1),
    "variances": np.linspace(0.02, 0.2, 2 * N_FEATURES).reshape(2, -1),
}
SKLEARN, FORMULA = "scikit-learn", "formula"
CLASSICAL = {
    "linear": ({}, (A, B), SKLEARN, lambda: pairwise.linear_kernel(A, B)),
    "polynomial": (
        {"degree": 3, "coef0": 1},
        (A, B),
        SKLEARN,
        lambda: pairwise.polynomial_kernel(A, B, degree=3, gamma=1, coef0=1),
    ),
    "sigmoid": (
        {"alpha": 0.1, "c": 0.5},
        (A, B),
        SKLEARN,
        lambda: pairwise.sigmoid_kernel(A, B, gamma=0.1, coef0=0.5),
    ),
    "rbf": ({"gamma": 0.3}, (A, B), SKLEARN, lambda: pairwise.rbf_kernel(A, B, 0.3)),
    "gaussian": (
        {"gamma": 0.3},
        (A, B),
        SKLEARN,
        lambda: pairwise.rbf_kernel(A, B, 0.3),
    ),
    "laplacian": (
        {"gamma": 0.3},
        (A, B),
        SKLEARN,
        lambda: pairwise.laplacian_kernel(A, B, 0.3),
    ),
    "cosine": ({}, (A, B), SKLEARN, lambda: pairwise.cosine_similarity(A, B)),
    "matern": (
        {"length_scale": 1.3, "nu": 1.5},
        (A, B),
        SKLEARN,
        lambda: gp.Matern(1.3, nu=1.5)(A, B),
    ),
    "rational_quadratic": (
        {"length_scale": 1.3, "alpha": 0.7},
        (A, B),
        SKLEARN,
        lambda: gp.RationalQuadratic(1.3, 0.7)(A, B),
    ),
    "periodic": (
        {"length_scale": 1.3, "periodicity": 2.1},
        (A, B),
        SKLEARN,
        lambda: gp.ExpSineSquared(1.3, 2.1)(A, B),
    ),
    "exponential_chi2": (
        {"gamma": 0.7},
        (P, Q),
        SKLEARN,
        lambda: pairwise.chi2_kernel(P, Q, gamma=0.7),
    ),
    "chi_squared": (
        {"eps": 0.0},
        (P, Q),
        FORMULA,
        lambda: (2 * P[:, None] * Q[None] / (P[:, None] + Q[None])).sum(-1),
    ),
    "histogram_intersection": (
        {},
        (P, Q),
        FORMULA,
        lambda: np.minimum(P[:, None], Q[None]).sum(-1),
    ),
    "anova": (
        {"d": 2, "sigma": 0.5},
        (A, B),
        FORMULA,
        lambda: np.exp(-0.5 * LAG**2).sum(-1) ** 2,
    ),
    "inverse_multiquadric": (
        {"c": 1.5, "beta": 0.8},
        (A, B),
        FORMULA,
        lambda: ((LAG**2).sum(-1) + 2.25) ** -0.8,
    ),
    "cauchy": (
        {"length_scale": 1.3},
        (A, B),
        FORMULA,
        lambda: 1 / (1 + (LAG**2).sum(-1) / 1.69),
    ),
    "arc_cosine": ({"degree": 1}, (A, B), FORMULA, _arc_cosine),
    "spectral_mixture": (MIX, (A, B), FORMULA, lambda: _spectral(**MIX)),
}


def _to(backend, array):
    if backend == "torch":
        import torch

        return torch.as_tensor(array, dtype=torch.float64)
    return jax.numpy.asarray(array) if backend == "jax" else array


def _classical(name, backend):
    from qcml import kernels

    params, (left, right), _, reference = CLASSICAL[name]
    kernel = getattr(kernels, f"{name}_kernel")
    left, right = _to(backend, left), _to(backend, right)
    params = {
        k: _to(backend, v) if isinstance(v, np.ndarray) else v
        for k, v in params.items()
    }
    # Row by row: the kernels are defined for pairs and broadcast over a batch.
    got = [np.asarray(kernel(left, row, backend=backend, **params)) for row in right]
    return np.stack(got, axis=1), reference()


for _name, (_, _, _reference, _) in CLASSICAL.items():
    for _backend in ("numpy", "jax", "torch"):
        check("classical kernel", f"{_name} ({_backend})", _reference)(
            lambda name=_name, backend=_backend: _classical(name, backend)
        )

# -------------------------------------------------------------------- quantum kernels
N_QUBITS = 4
U, V = np.random.default_rng(1).uniform(0, np.pi, size=(2, 12, N_QUBITS))


def _states(points, repeats, phase):
    return [common.diagonal_map_state(x, repeats, phase) for x in points]


@check("quantum kernel", "IQP embedding", "direct matrices")
def _():
    from qcml.kernels import iqp_embedding_kernel

    want = common.overlaps(
        _states(U, 2, common.iqp_phase), _states(V, 2, common.iqp_phase)
    )
    return iqp_embedding_kernel.gram_matrix(U, V, repeats=2), want


@check("quantum kernel", "ZZ feature map", "direct matrices")
def _():
    from qcml.kernels import zz_feature_map_kernel

    want = common.overlaps(
        _states(U, 2, common.havlicek_phase), _states(V, 2, common.havlicek_phase)
    )
    return zz_feature_map_kernel.gram_matrix(U, V), want


@check("quantum kernel", "Z feature map", "closed form")
def _():
    from qcml.kernels import z_feature_map_kernel

    want = np.prod(np.cos(U[:, None] - V[None]) ** 2, axis=-1)
    return z_feature_map_kernel.gram_matrix(U, V, repeats=1), want


@check("quantum kernel", "Pauli feature map (Y, YZ, ZX)", "Qiskit")
def _():
    from qiskit.circuit.library import pauli_feature_map
    from qiskit.quantum_info import Statevector

    from qcml.kernels import pauli_feature_map_kernel

    paulis = ("Y", "YZ", "ZX")
    circuit = pauli_feature_map(N_QUBITS, reps=2, paulis=list(paulis))
    left, right = (
        [Statevector(circuit.assign_parameters(x)).data for x in M] for M in (U, V)
    )
    got = pauli_feature_map_kernel.gram_matrix(U, V, paulis=paulis)
    return got, common.overlaps(left, right)


@check("quantum kernel", "angle embedding", "closed form")
def _():
    from qcml.kernels import angle_embedding_kernel

    want = np.prod(np.cos((U[:, None] - V[None]) / 2) ** 2, axis=-1)
    return angle_embedding_kernel.gram_matrix(U, V), want


@check("quantum kernel", "amplitude embedding", "closed form")
def _():
    from qcml.kernels import amplitude_embedding_kernel

    left, right = (M / np.linalg.norm(M, axis=1, keepdims=True) for M in (U, V))
    return amplitude_embedding_kernel.gram_matrix(U, V), (left @ right.T) ** 2


@check("quantum kernel", "separable", "direct matrices")
def _():
    from qcml.kernels import separable_kernel

    def state(x):
        qubits = []
        for value in x:
            layer = expm(-0.5j * value * Y) @ expm(-0.125j * np.pi * X)
            qubits.append((layer @ layer)[:, 0])
        return common.kron(*qubits)

    want = common.overlaps([state(x) for x in U], [state(x) for x in V])
    return separable_kernel.gram_matrix(U, V, encoding_layers=2), want


@check("quantum kernel", "projected (IQP)", "direct matrices")
def _():
    from qcml.kernels import projected_quantum_kernel

    observables = [
        common.on_qubit(P, q, N_QUBITS) for P in (X, Y, Z) for q in range(N_QUBITS)
    ]

    def features(points):
        states = _states(points, 2, common.iqp_phase)
        return np.array([[np.vdot(s, O @ s).real for O in observables] for s in states])

    gap = features(U)[:, None] - features(V)[None]
    got = projected_quantum_kernel.gram_matrix(U, V, embedding="IQP", gamma=0.4)
    return got, np.exp(-0.4 * (gap**2).sum(-1))


# ------------------------------------------------------------------------- algorithms
def _tfim(n, field=1.0):
    from qcml.problems import transverse_field_ising

    return transverse_field_ising(n, field=field)


@check("algorithm", "VQE, 3-qubit Ising chain", "exact diagonalisation", SOLVED)
def _():
    from qcml.algorithms import hardware_efficient, vqe

    problem = _tfim(3)
    result = vqe(problem, hardware_efficient(3, layers=3), n_starts=4)
    return result.energy, np.linalg.eigvalsh(problem.matrix())[0]


@check("algorithm", "ADAPT-VQE, 3-qubit Ising chain", "exact diagonalisation", SOLVED)
def _():
    from qcml.algorithms import adapt_vqe

    problem = _tfim(3)
    return adapt_vqe(problem).energy, np.linalg.eigvalsh(problem.matrix())[0]


@check("algorithm", "VQD, all 4 levels", "exact diagonalisation", 1e-4)
def _():
    from qcml.algorithms import hardware_efficient, vqd

    problem = _tfim(2, 0.7)
    result = vqd(problem, hardware_efficient(2, layers=2), k=4, n_starts=4)
    return result.energies, np.linalg.eigvalsh(problem.matrix())


@check("algorithm", "QAOA on a ring, 1 and 2 layers", "$(2p+1)/(2p+2)$", SOLVED)
def _():
    from qcml.algorithms import qaoa
    from qcml.problems import maxcut

    ring = maxcut([(i, (i + 1) % 6) for i in range(6)])
    got = [qaoa(ring, layers=p, n_starts=4).energy for p in (1, 2)]
    return got, [-6 * 3 / 4, -6 * 5 / 6]


@check("algorithm", "UCCSD energy of H$_2$", "exact diagonalisation", SOLVED)
def _():
    from qcml.algorithms import (
        hydrogen_integrals,
        molecular_hamiltonian,
        uccsd_circuit,
        vqe,
    )

    h2 = hydrogen_integrals([(0, 0, 0), (0, 0, 1.401)])
    operator = molecular_hamiltonian(h2.one_body, h2.two_body, h2.nuclear_repulsion)
    result = vqe(operator, uccsd_circuit(2, 4), initial_params=np.zeros(3))
    return result.energy, np.linalg.eigvalsh(operator.matrix())[0]


@check("algorithm", "Trotter, order 4, 40 steps", "matrix exponential", 1e-6)
def _():
    from qcml.algorithms import trotter_circuit

    problem = _tfim(3)
    got = common.circuit_matrix(trotter_circuit(problem, 1.0, steps=40, order=4))
    return got, expm(-1j * problem.matrix())


@check("algorithm", "QFT, 4 qubits", "Fourier matrix")
def _():
    from qcml.algorithms import qft

    k = np.arange(16)
    return common.circuit_matrix(qft(4)), np.exp(2j * np.pi * np.outer(k, k) / 16) / 4


@check("algorithm", "phase estimation", "Nielsen and Chuang, Eq. 5.26")
def _():
    from qcml.algorithms import phase_estimation
    from qcml.circuits import Circuit

    gate = Circuit(1, [("p", (0,), 2 * np.pi * 0.3)])
    one = Circuit(1, [("x", (0,))])
    k = np.arange(16)
    want = [abs(np.exp(2j * np.pi * k * (0.3 - m / 16)).sum() / 16) ** 2 for m in k]
    got = [
        phase_estimation(gate, 4, one, iterative=i).probabilities for i in (False, True)
    ]
    return got, [want, want]


@check("algorithm", "Grover search, 0 to 5 steps", r"$\sin^2((2m+1)\theta)$")
def _():
    from qcml.algorithms import grover

    theta = np.arcsin(np.sqrt(2 / 32))
    steps = np.arange(6)
    got = [grover(5, ["01101", "11010"], iterations=int(m)).probability for m in steps]
    return got, np.sin((2 * steps + 1) * theta) ** 2


@check("algorithm", "QSVT of a random matrix", "singular values", 1e-7)
def _():
    from qcml.algorithms import block_encode, qsp_phases, qsvt_circuit

    rng = np.random.default_rng(3)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    encoding = block_encode(matrix)
    coefficients = [0, 0.5, 0, -0.3]
    circuit = qsvt_circuit(encoding, qsp_phases(coefficients))
    u, s, vh = np.linalg.svd(matrix / encoding.alpha)
    want = u @ np.diag(chebyshev.chebval(s, coefficients)) @ vh
    return common.circuit_matrix(circuit)[:4, :4], want


@check("algorithm", "continuous walk on a ring of 5", "matrix exponential")
def _():
    from qcml.algorithms import continuous_walk

    ring = np.roll(np.eye(5), 1, axis=0) + np.roll(np.eye(5), -1, axis=0)
    got = continuous_walk(ring, 1.7, start=2).probabilities
    return got, np.abs(expm(-1.7j * ring)[:, 2]) ** 2


@check("algorithm", "quantum Krylov, lowest level", "exact diagonalisation", SOLVED)
def _():
    from qcml.algorithms import quantum_krylov
    from qcml.circuits import Circuit

    hamiltonian = _tfim(3)
    start = Circuit(3, [("ry", (q,), 0.4 + 0.3 * q) for q in range(3)])
    result = quantum_krylov(hamiltonian, start, n_steps=7, time_step=0.4)
    return [min(result.energies)], [np.linalg.eigvalsh(hamiltonian.matrix())[0]]


@check("algorithm", "order finding, 8 pairs", "repeated multiplication")
def _():
    from qcml.algorithms import order_finding

    pairs = [(2, 15), (4, 15), (7, 15), (11, 15), (2, 7), (3, 7), (2, 5), (5, 6)]
    want = [next(r for r in range(1, m) if pow(a, r, m) == 1) for a, m in pairs]
    return [order_finding(a, m).order for a, m in pairs], want


@check("algorithm", "HHL, 2 equations, exact eigenvalues", "linear solve")
def _():
    from qcml.algorithms import hhl

    matrix, vector = np.array([[1.5, 0.5], [0.5, 1.5]]), np.array([1.0, 0.0])
    result = hhl(matrix, vector, n_clock=3, time=2 * np.pi, clock_state="uniform")
    return result.solution, np.linalg.solve(matrix, vector)


@check("algorithm", "quantum metric tensor", "finite differences", 1e-6)
def _():
    from qcml.algorithms import metric_tensor
    from qcml.circuits import Circuit, Parameter

    gates = [("ry", (q,), Parameter(q)) for q in range(3)]
    gates += [("cx", (0, 1)), ("cx", (1, 2))]
    gates += [("rx", (q,), Parameter(3 + q)) for q in range(3)]
    circuit = Circuit(3, gates)
    values, step = np.linspace(0.3, 1.9, 6), 1e-4

    def state(params):
        return _numpy_state(circuit.bind(list(params)))

    psi = state(values)
    slopes = [
        (state(values + step * e) - state(values - step * e)) / (2 * step)
        for e in np.eye(6)
    ]
    want = [
        [(np.vdot(a, b) - np.vdot(a, psi) * np.vdot(psi, b)).real for b in slopes]
        for a in slopes
    ]
    return metric_tensor(circuit, values), want


# -------------------------------------------------------------------------- chemistry
MOLECULES = {
    "H$_2$": [("H", (0, 0, 0)), ("H", (0, 0, 1.4))],
    "LiH": [("Li", (0, 0, 0)), ("H", (0, 0, 3.015))],
    "H$_2$O": [("O", (0, 0, 0)), ("H", (0, 1.43, 1.1)), ("H", (0, -1.43, 1.1))],
}


def _pyscf(atoms):
    from pyscf import gto, scf

    molecule = gto.M(atom=atoms, basis="sto-3g", unit="Bohr", verbose=0)
    return scf.RHF(molecule).run(conv_tol=1e-13, conv_tol_grad=1e-9)


@check("chemistry", "Hartree--Fock energy of H$_2$, LiH, H$_2$O", "PySCF", 1e-6)
def _():
    from qcml.algorithms.integrals import molecule_integrals

    atoms = MOLECULES.values()
    return (
        [molecule_integrals(a).hartree_fock_energy for a in atoms],
        [_pyscf(a).e_tot for a in atoms],
    )


@check("chemistry", "exact energy of H$_2$ and LiH, tapered", "PySCF", 1e-6)
def _():
    from pyscf import fci

    from qcml.algorithms.chemistry import molecular_hamiltonian
    from qcml.algorithms.integrals import molecule_integrals
    from qcml.algorithms.tapering import taper

    got, want = [], []
    for name, electrons in (("H$_2$", 2), ("LiH", 4)):
        m = molecule_integrals(MOLECULES[name])
        full = molecular_hamiltonian(m.one_body, m.two_body, m.nuclear_repulsion)
        small = taper(full, occupied=range(electrons)).hamiltonian
        got.append(small.ground_energy())
        want.append(fci.FCI(_pyscf(MOLECULES[name])).kernel()[0])
    return got, want


# ------------------------------------------------------------------------------ noise
def _noisy(circuit, one, two, damping):
    """The density matrix from Qiskit's channels, qubit 0 first."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import DensityMatrix, Kraus

    n = circuit.n_qubits
    decay = Kraus([np.diag([1, np.sqrt(1 - damping)]), [[0, np.sqrt(damping)], [0, 0]]])
    rho = DensityMatrix.from_label("0" * n)
    for name, qubits, *values in circuit.gates:
        gate = QuantumCircuit(len(qubits))
        getattr(gate, name)(*values, *range(len(qubits)))
        wires = [n - 1 - q for q in qubits]
        rho = rho.evolve(gate, wires)
        p = one if len(qubits) == 1 else two
        paulis = [np.sqrt(p / 3) * P for P in (X, Y, Z)]
        flip = Kraus([np.sqrt(1 - p) * np.eye(2), *paulis])
        for wire in wires:
            rho = rho.evolve(flip, [wire]).evolve(decay, [wire])
    return rho.data


NOISY_GATES = [
    ("h", (0,)),
    ("cx", (0, 1)),
    ("ry", (1,), 0.7),
    ("cz", (1, 2)),
    ("rx", (2,), 1.1),
    ("cx", (2, 0)),
]


@check("noise", "density matrix, 6 noisy gates", "Qiskit")
def _():
    from qcml.backends import get_backend
    from qcml.circuits import Circuit
    from qcml.noise import NoiseModel

    circuit = Circuit(3, NOISY_GATES)
    model = NoiseModel(
        depolarizing=0.02, two_qubit_depolarizing=0.05, amplitude_damping=0.03
    )
    got = get_backend("pennylane").density_matrix(circuit, noise=model)
    return got, _noisy(circuit, 0.02, 0.05, 0.03)


@check("noise", "Lindblad equation, relaxation", "closed form")
def _():
    from qcml.lindblad import lindblad_channel, relaxation_operators

    t1, t2, time = 80e-6, 50e-6, 13e-6
    channel = lindblad_channel(None, relaxation_operators(t1, t2), time)
    rho = np.array([[0.3, 0.2 - 0.1j], [0.2 + 0.1j, 0.7]])
    got = sum(K @ rho @ K.conj().T for K in channel.kraus)
    excited = 0.7 * np.exp(-time / t1)
    off = (0.2 - 0.1j) * np.exp(-time / t2)
    return got, [[1 - excited, off], [np.conj(off), excited]]


@check("noise", "surface code: every single error corrected", "no logical error")
def _():
    from qcml.error_correction import decode, surface_code, syndrome

    code = surface_code(3)
    errors = np.eye(code.n_qubits, dtype=int)
    left = [(e + decode(code, syndrome(code, e))) % 2 for e in errors]
    # corrected: no check fails, and the logical bit is not flipped
    logical = list(code.logical_z)
    got = [[np.sum(syndrome(code, r)), np.sum(r[logical]) % 2] for r in left]
    return got, np.zeros((len(errors), 2))


# ------------------------------------------------------------------------- simulators
def _numpy_state(circuit):
    """Qiskit runs the circuit through OpenQASM 3, not through qcml's backend."""
    from qiskit import qasm3
    from qiskit.quantum_info import Statevector

    from qcml.circuits import to_openqasm3

    n = circuit.n_qubits
    data = Statevector(qasm3.loads(to_openqasm3(circuit))).data
    # Qiskit puts qubit 0 last; qcml puts it first.
    return data.reshape([2] * n).transpose(range(n)[::-1]).ravel()


@check("simulator", "matrix product state, 10 circuits", "Qiskit", 1e-9)
def _():
    from qcml.mps import simulate

    rng = np.random.default_rng(5)
    circuits = [common.random_circuit(rng, 5, 30) for _ in range(10)]
    # Compare projectors: a global phase has no physical meaning.
    got = [np.outer(s, s.conj()) for s in (simulate(c).state() for c in circuits)]
    want = [np.outer(s, s.conj()) for s in map(_numpy_state, circuits)]
    return got, want


@check("simulator", "stabilizer, all Pauli words, 10 circuits", "direct matrices")
def _():
    from itertools import product

    from qcml.circuits import Circuit
    from qcml.stabilizer import simulate

    rng = np.random.default_rng(6)
    letters = {"I": np.eye(2), "X": X, "Y": Y, "Z": Z}
    words = list(map("".join, product("IXYZ", repeat=3)))
    dense = [common.kron(*[letters[c] for c in word]) for word in words]
    got, want = [], []
    for _ in range(10):
        gates = []
        for _ in range(30):
            a, b = (int(q) for q in rng.permutation(3)[:2])
            choices = [("h", (a,)), ("s", (a,)), ("cx", (a, b)), ("cz", (a, b))]
            gates.append(choices[int(rng.integers(4))])
        circuit = Circuit(3, gates)
        state = _numpy_state(circuit)
        run = simulate(circuit)
        got.append([run.expectation(word) for word in words])
        want.append([np.vdot(state, O @ state).real for O in dense])
    return got, want


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    rows, failed = [], []
    for area, name, reference, tolerance, function in CHECKS:
        got, want = (np.asarray(v) for v in function())
        if got.shape != want.shape:
            raise ValueError(f"{name}: shapes {got.shape} and {want.shape} differ")
        difference = float(np.max(np.abs(got - want)))
        rows.append(
            {
                "area": area,
                "name": name,
                "reference": reference,
                "n_values": got.size,
                "max_abs_diff": difference,
                "tolerance": tolerance,
            }
        )
        if not difference <= tolerance:  # also catches NaN
            failed.append(name)
        print(f"{difference:9.1e}  {area}: {name}", flush=True)
    common.save(rows, output, "agreement")
    if failed:
        print("ABOVE TOLERANCE:", ", ".join(failed))
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main())
