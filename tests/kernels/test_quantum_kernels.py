# Copyright 2024 Albert Nieto

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Quantum kernels: validity, agreement with PennyLane circuits and with the papers."""

from __future__ import annotations

import functools
import subprocess
import sys

import jax.numpy as jnp
import numpy as np
import pennylane as qml
import pytest
from scipy.linalg import expm

from qcml.kernels import feature_maps
from qcml.kernels import quantum_kernels as qk
from qcml.utils.kernel import compute_gram_matrix

CASES = [
    (qk.separable_kernel, {}),
    (qk.separable_kernel, {"encoding_layers": 3}),
    (qk.projected_quantum_kernel, {}),
    (qk.projected_quantum_kernel, {"embedding": "IQP"}),
    (qk.projected_quantum_kernel, {"paulis": "XZ", "subsystem": 2}),
    (qk.iqp_embedding_kernel, {}),
    (qk.iqp_embedding_kernel, {"repeats": 2}),
    (qk.iqp_embedding_kernel, {"repeats": 2, "feature_map": "havlicek"}),
    (qk.angle_embedding_kernel, {}),
    (qk.angle_embedding_kernel, {"rotation": "X"}),
    (qk.amplitude_embedding_kernel, {}),
    (qk.pauli_feature_map_kernel, {"paulis": ("X", "YZ"), "repeats": 1}),
    (qk.z_feature_map_kernel, {}),
    (qk.zz_feature_map_kernel, {"entanglement": "linear", "scale": 0.5}),
    (qk.hardware_efficient_kernel, {}),
    (qk.hardware_efficient_kernel, {"entangler": "CZ", "entanglement": "circular"}),
]
IDS = [
    f.__name__ + ("-" + "-".join(map(str, k.values())) if k else "") for f, k in CASES
]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(7)
    return rng.uniform(-1, 1, size=(6, 3)), rng.uniform(-1, 1, size=(4, 3))


@pytest.mark.parametrize(("kernel", "params"), CASES, ids=IDS)
def test_gram_matrix_is_a_valid_kernel(data, kernel, params):
    X, _ = data
    K = np.asarray(compute_gram_matrix(X, X, kernel, **params))
    np.testing.assert_allclose(K, K.T, atol=1e-12, err_msg="not symmetric")
    np.testing.assert_allclose(np.diag(K), 1.0, atol=1e-12, err_msg="K(x, x) != 1")
    assert K.min() >= -1e-12
    assert K.max() <= 1 + 1e-12
    assert np.linalg.eigvalsh(K).min() > -1e-10, "not positive semi-definite"


@pytest.mark.parametrize(("kernel", "params"), CASES, ids=IDS)
def test_pairwise_matches_gram_matrix(data, kernel, params):
    X, Y = data
    params = dict(params)
    if kernel is qk.projected_quantum_kernel:
        params["gamma"] = 0.7
    K = np.asarray(kernel.gram_matrix(X, Y, **params))
    assert K.shape == (6, 4)
    assert float(kernel(X[2], Y[1], **params)) == pytest.approx(K[2, 1], abs=1e-12)


# --------------------------------------------------------------------------- #
# Fidelity kernels agree with the overlap circuit run in PennyLane
# --------------------------------------------------------------------------- #


def _overlap_circuit_gram(template, n_wires, X, Y, **template_kwargs):
    """Probability of |0...0> after U(x) U(y)^dagger, as on a quantum computer."""
    dev = qml.device("default.qubit", wires=n_wires)

    @qml.qnode(dev)
    def circuit(a, b):
        template(a, wires=range(n_wires), **template_kwargs)
        qml.adjoint(template)(b, wires=range(n_wires), **template_kwargs)
        return qml.probs()

    return np.array([[circuit(a, b)[0] for b in Y] for a in X])


@pytest.mark.parametrize(
    ("kernel", "params", "template", "template_kwargs"),
    [
        (qk.iqp_embedding_kernel, {"repeats": 1}, qml.IQPEmbedding, {"n_repeats": 1}),
        (qk.iqp_embedding_kernel, {"repeats": 3}, qml.IQPEmbedding, {"n_repeats": 3}),
        (
            qk.angle_embedding_kernel,
            {"rotation": "X"},
            qml.AngleEmbedding,
            {"rotation": "X"},
        ),
        (
            qk.angle_embedding_kernel,
            {"rotation": "Y"},
            qml.AngleEmbedding,
            {"rotation": "Y"},
        ),
    ],
)
def test_fidelity_kernel_matches_overlap_circuit(
    data, kernel, params, template, template_kwargs
):
    X, Y = data
    expected = _overlap_circuit_gram(template, 3, X, Y, **template_kwargs)
    np.testing.assert_allclose(kernel.gram_matrix(X, Y, **params), expected, atol=1e-12)


def test_amplitude_kernel_matches_overlap_circuit(data):
    X, Y = data  # 3 features -> padded to 4 amplitudes on 2 qubits
    expected = _overlap_circuit_gram(
        qml.AmplitudeEmbedding, 2, X, Y, pad_with=0.3, normalize=True
    )
    got = qk.amplitude_embedding_kernel.gram_matrix(X, Y, pad_with=0.3)
    np.testing.assert_allclose(got, expected, atol=1e-12)


@pytest.mark.parametrize("layers", [1, 2, 3])
def test_separable_kernel_matches_circuit(data, layers):
    """Layers of RX(pi/4) then RY(x_i) on each qubit (Bowles et al., App. C.18)."""
    X, Y = data

    def embedding(x, wires):
        for _ in range(layers):
            for i in wires:
                qml.RX(np.pi / 4, wires=i)
                qml.RY(x[i], wires=i)

    expected = _overlap_circuit_gram(embedding, 3, X, Y)
    got = qk.separable_kernel.gram_matrix(X, Y, encoding_layers=layers)
    np.testing.assert_allclose(got, expected, atol=1e-12)


def _havlicek_state(x, repeats=2):
    """|Phi(x)> = [U_Phi(x) H^n]^r |0> from Eq. 26 of Havlicek et al. (2019)."""
    n = len(x)
    s = 1 - 2 * np.array(list(np.ndindex(*(2,) * n)))  # (-1)^z for every bit string
    phase = s @ x + sum(
        (np.pi - x[i]) * (np.pi - x[j]) * s[:, i] * s[:, j]
        for i in range(n)
        for j in range(i + 1, n)
    )
    hadamard = functools.reduce(np.kron, [np.array([[1, 1], [1, -1]]) / np.sqrt(2)] * n)
    state = np.zeros(2**n, dtype=complex)
    state[0] = 1.0
    for _ in range(repeats):
        state = np.exp(1j * phase) * (hadamard @ state)
    return state


@pytest.mark.parametrize("repeats", [1, 2])
def test_havlicek_feature_map_matches_paper(data, repeats):
    X, Y = data
    X, Y = X + np.pi, Y + np.pi  # the paper uses data in (0, 2 pi]
    states_x = np.array([_havlicek_state(x, repeats) for x in X])
    states_y = np.array([_havlicek_state(y, repeats) for y in Y])
    expected = np.abs(states_x @ states_y.conj().T) ** 2
    got = qk.iqp_embedding_kernel.gram_matrix(
        X, Y, repeats=repeats, feature_map="havlicek"
    )
    np.testing.assert_allclose(got, expected, atol=1e-12)
    assert not np.allclose(got, qk.iqp_embedding_kernel.gram_matrix(X, Y))


def test_angle_kernel_closed_form():
    """For RY angle encoding, |<phi(y)|phi(x)>|^2 = prod_i cos^2((x_i - y_i) / 2)."""
    x, y = np.array([0.3, -1.2]), np.array([1.0, 0.4])
    expected = float(np.prod(np.cos((x - y) / 2) ** 2))
    assert float(qk.angle_embedding_kernel(x, y)) == pytest.approx(expected)
    assert float(qk.angle_embedding_kernel(x, y, rotation="Z")) == pytest.approx(1.0)


def test_input_validation():
    with pytest.raises(ValueError, match="Unknown rotation"):
        qk.angle_embedding_kernel(np.zeros(2), np.zeros(2), rotation="W")
    with pytest.raises(ValueError, match="norm 1"):
        qk.amplitude_embedding_kernel(
            np.array([1.0, 1.0]), np.array([1.0, 0.0]), normalize=False
        )
    with pytest.raises(ValueError, match="Unknown feature_map"):
        qk.iqp_embedding_kernel(np.zeros(2), np.zeros(2), feature_map="qiskit")
    with pytest.raises(ValueError, match="2D array"):
        qk.iqp_embedding_kernel.gram_matrix(np.zeros(3), np.zeros((2, 3)))


def test_kernels_work_under_jax_vmap(data):
    import jax

    X, Y = data
    row = jax.vmap(lambda y: qk.iqp_embedding_kernel(X[0], y))(jnp.asarray(Y))
    np.testing.assert_allclose(row, qk.iqp_embedding_kernel.gram_matrix(X, Y)[0])


# --------------------------------------------------------------------------- #
# Projected quantum kernel (Huang et al., 2021)
# --------------------------------------------------------------------------- #

_PAULIS = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1.0, -1.0]).astype(complex),
}


def _op(pauli_by_qubit: dict[int, str], n_qubits: int) -> np.ndarray:
    return functools.reduce(
        np.kron, [_PAULIS[pauli_by_qubit.get(q, "I")] for q in range(n_qubits)]
    )


def _huang_hamiltonian_features(x, t, trotter_steps, seed):
    """Eq. (L4) of Huang et al. with dense matrices, independent of PennyLane."""
    n = len(x)
    n_qubits = n + 1
    angles = feature_maps.haar_random_rotation_angles(n_qubits, seed)
    state = functools.reduce(
        np.kron,
        [qml.matrix(qml.Rot(*angles[q], wires=0))[:, 0] for q in range(n_qubits)],
    )
    tau = t * n
    step = np.eye(2**n_qubits, dtype=complex)
    for j in range(n):
        heisenberg = sum(_op({j: p, j + 1: p}, n_qubits) for p in "XYZ")
        step = expm(-1j * tau / trotter_steps * x[j] * heisenberg) @ step
    state = np.linalg.matrix_power(step, trotter_steps) @ state
    return np.array(
        [
            np.real(state.conj() @ _op({q: p}, n_qubits) @ state)
            for p in "XYZ"
            for q in range(n_qubits)
        ]
    )


def test_hamiltonian_embedding_matches_paper_formula():
    x = np.array([0.4, -0.9, 0.25])
    features = qk.projected_quantum_features(x[None], t=0.6, trotter_steps=3, seed=11)[
        0
    ]
    expected = _huang_hamiltonian_features(x, t=0.6, trotter_steps=3, seed=11)
    np.testing.assert_allclose(features, expected, atol=1e-10)


def test_initial_states_are_haar_random():
    """Haar-random qubits have <Z> uniform in [-1, 1]: mean 0, mean square 1/3."""
    angles = feature_maps.haar_random_rotation_angles(20_000, seed=0)
    z = np.cos(angles[:, 1])
    assert abs(z.mean()) < 0.02
    assert (z**2).mean() == pytest.approx(1 / 3, abs=0.01)


def test_projected_kernel_default_gamma_uses_reference_set(data):
    X, Y = data
    F_X = qk.projected_quantum_features(X)
    F_Y = qk.projected_quantum_features(Y)
    gamma0 = 1.0 / (X.shape[1] * np.var(F_Y))
    sq = ((F_X[:, None, :] - F_Y[None, :, :]) ** 2).sum(-1)
    expected = np.exp(-2.0 * gamma0 * sq)
    got = qk.projected_quantum_kernel.gram_matrix(X, Y, gamma_factor=2.0)
    np.testing.assert_allclose(got, expected, atol=1e-12)


def test_projected_kernel_is_deterministic_for_a_seed():
    x, y = np.array([0.1, 0.5]), np.array([-0.3, 0.8])
    first = float(qk.projected_quantum_kernel(x, y, gamma=1.0, seed=3))
    assert float(qk.projected_quantum_kernel(x, y, gamma=1.0, seed=3)) == first
    assert float(qk.projected_quantum_kernel(y, x, gamma=1.0, seed=3)) == (
        pytest.approx(first)
    )
    assert float(qk.projected_quantum_kernel(x, y, gamma=1.0, seed=4)) != first


def test_projected_kernel_input_validation():
    with pytest.raises(ValueError, match="explicit gamma"):
        qk.projected_quantum_kernel(np.zeros(2), np.zeros(2))
    with pytest.raises(ValueError, match="Unknown embedding"):
        qk.projected_quantum_kernel(
            np.zeros(2), np.zeros(2), gamma=1.0, embedding="QAOA"
        )


def test_amplitude_kernel_closed_form():
    """Amplitude encoding gives |<x|y>|^2 / (|x|^2 |y|^2) = cos^2 of the angle."""
    a, b = np.array([1.0, 2.0, 3.0]), np.array([0.5, -1.0, 2.0])
    expected = float((a @ b) ** 2 / ((a @ a) * (b @ b)))
    assert float(qk.amplitude_embedding_kernel(a, b)) == pytest.approx(expected)


def test_projected_kernel_matches_one_qubit_closed_form():
    """One-qubit IQP embedding (H RZ(x) H RZ(x)|0>) has the Bloch vector
    (sin^2 x, -sin x cos x, cos x); the projected kernel is the Gaussian of the
    squared distance between Bloch vectors (Huang et al., 2021, Eq. 9)."""

    def bloch(x):
        return np.array([np.sin(x) ** 2, -np.sin(x) * np.cos(x), np.cos(x)])

    x, y, gamma = 0.7, -0.4, 0.5
    expected = np.exp(-gamma * np.sum((bloch(x) - bloch(y)) ** 2))
    got = qk.projected_quantum_kernel(
        np.array([x]), np.array([y]), embedding="IQP", gamma=gamma
    )
    assert float(got) == pytest.approx(float(expected))


def test_projected_kernel_on_equal_points_is_one():
    x = np.array([0.3, -0.8])
    got = qk.projected_quantum_kernel(x, x, embedding="Hamiltonian", gamma=2.0)
    assert float(got) == pytest.approx(1.0)


def test_iqp_kernel_one_qubit_matches_state_overlap():
    """Two IQP layers on one qubit: K = (1 + r(x) . r(y)) / 2 for Bloch vectors r."""

    def bloch(x):
        return np.array([np.sin(x) ** 2, -np.sin(x) * np.cos(x), np.cos(x)])

    x, y = 0.7, -0.4
    expected = (1 + bloch(x) @ bloch(y)) / 2
    got = qk.iqp_embedding_kernel(np.array([x]), np.array([y]), repeats=2)
    assert float(got) == pytest.approx(float(expected))


@pytest.mark.parametrize("entanglement", ["full", "linear", "circular"])
@pytest.mark.parametrize(
    "paulis", [("Z",), ("Z", "ZZ"), ("X", "XY"), ("Y", "YZ", "ZX"), ("XYZ",)]
)
def test_pauli_feature_map_matches_qiskit(data, paulis, entanglement):
    library = pytest.importorskip("qiskit.circuit.library")
    from qiskit.quantum_info import Statevector

    X, Y = data
    circuit = library.pauli_feature_map(
        3, reps=2, paulis=list(paulis), entanglement=entanglement
    )
    A, B = (
        np.array([Statevector(circuit.assign_parameters(x)).data for x in M])
        for M in (X, Y)
    )
    got = qk.pauli_feature_map_kernel.gram_matrix(
        X, Y, paulis=paulis, entanglement=entanglement
    )
    np.testing.assert_allclose(got, np.abs(A @ B.conj().T) ** 2, atol=1e-10)


@pytest.mark.parametrize("entangler", ["CNOT", "CZ"])
@pytest.mark.parametrize("entanglement", ["linear", "circular", "full"])
def test_hardware_efficient_kernel_matches_pennylane(data, entangler, entanglement):
    X, Y = data
    n = 3
    pairs = {
        "linear": [(0, 1), (1, 2)],
        "circular": [(2, 0), (0, 1), (1, 2)],
        "full": [(0, 1), (0, 2), (1, 2)],
    }[entanglement]
    gate = {"CNOT": qml.CNOT, "CZ": qml.CZ}[entangler]

    @qml.qnode(qml.device("default.qubit", wires=n))
    def state(x):
        for _ in range(2):
            for i in range(n):
                qml.RX(x[i], wires=i)
                qml.RZ(x[i], wires=i)
            for pair in pairs:
                gate(wires=pair)
        return qml.state()

    A, B = (np.array([state(x) for x in M]) for M in (X, Y))
    got = qk.hardware_efficient_kernel.gram_matrix(
        X, Y, rotations=("X", "Z"), entangler=entangler, entanglement=entanglement
    )
    np.testing.assert_allclose(got, np.abs(A @ B.conj().T) ** 2, atol=1e-12)


def test_zz_feature_map_is_the_havlicek_map(data):
    X, Y = data
    np.testing.assert_allclose(
        qk.zz_feature_map_kernel.gram_matrix(X, Y),
        qk.iqp_embedding_kernel.gram_matrix(X, Y, repeats=2, feature_map="havlicek"),
        atol=1e-12,
    )


def test_z_feature_map_closed_form(data):
    X, Y = data
    expected = np.prod(np.cos(X[:, None, :] - Y[None, :, :]) ** 2, axis=-1)
    got = qk.z_feature_map_kernel.gram_matrix(X, Y, repeats=1)
    np.testing.assert_allclose(got, expected, atol=1e-12)


@pytest.mark.parametrize(
    ("kernel", "params"),
    [case for case in CASES if case[0] is not qk.amplitude_embedding_kernel],
    ids=[i for i in IDS if not i.startswith("amplitude")],
)
def test_scale_multiplies_the_data(data, kernel, params):
    X, Y = data
    params = {k: v for k, v in params.items() if k != "scale"}
    np.testing.assert_allclose(
        kernel.gram_matrix(X, Y, scale=0.3, **params),
        kernel.gram_matrix(0.3 * X, 0.3 * Y, **params),
        atol=1e-12,
    )
    if kernel is not qk.projected_quantum_kernel:
        assert kernel(X[0], Y[0], scale=0.3, **params) == pytest.approx(
            float(kernel(0.3 * X[0], 0.3 * Y[0], **params))
        )


@pytest.mark.parametrize(
    ("kernel", "params", "message"),
    [
        (qk.pauli_feature_map_kernel, {"paulis": ("ZI",)}, "only X, Y and Z"),
        (qk.pauli_feature_map_kernel, {"paulis": ("ZZZZ",)}, "at least 4"),
        (qk.zz_feature_map_kernel, {"entanglement": "ring"}, "entanglement"),
        (qk.hardware_efficient_kernel, {"rotations": ()}, "rotations"),
        (qk.hardware_efficient_kernel, {"entangler": "SWAP"}, "entangler"),
    ],
)
def test_bad_circuit_settings(data, kernel, params, message):
    X, _ = data
    with pytest.raises(ValueError, match=message):
        kernel.gram_matrix(X, X, **params)


def test_one_feature_hardware_efficient(data):
    X = data[0][:, :1]
    K = qk.hardware_efficient_kernel.gram_matrix(X, X, rotations=("Y",), layers=1)
    np.testing.assert_allclose(K, np.cos((X - X.T) / 2) ** 2, atol=1e-12)


def _reduced(state, keep, n):
    """Reduced density matrix of the qubits ``keep`` (qubit 0 most significant)."""
    psi = np.moveaxis(state.reshape((2,) * n), keep, range(len(keep)))
    psi = psi.reshape(2 ** len(keep), -1)
    return psi @ psi.conj().T


@pytest.mark.parametrize(
    ("subsystem", "groups", "pairs"),
    [
        (1, "linear", [(0,), (1,), (2,)]),
        (2, "linear", [(0, 1), (1, 2)]),
        (2, "circular", [(2, 0), (0, 1), (1, 2)]),
        (2, "full", [(0, 1), (0, 2), (1, 2)]),
        (3, "linear", [(0, 1, 2)]),
    ],
)
def test_projected_kernel_compares_reduced_states(data, subsystem, groups, pairs):
    X, _ = data

    @qml.qnode(qml.device("default.qubit", wires=3))
    def state(x):
        qml.IQPEmbedding(x, wires=range(3), n_repeats=2)
        return qml.state()

    states = [np.asarray(state(x)) for x in X]
    reduced = [[_reduced(s, list(g), 3) for g in pairs] for s in states]
    distance = np.array(
        [
            [sum(np.sum(np.abs(a - b) ** 2) for a, b in zip(r, s, strict=True))
             for s in reduced]
            for r in reduced
        ]
    )  # fmt: skip
    got = qk.projected_quantum_kernel.gram_matrix(
        X, X, embedding="IQP", gamma=0.4, subsystem=subsystem, groups=groups
    )
    np.testing.assert_allclose(got, np.exp(-0.4 * 2**subsystem * distance), atol=1e-12)


def test_projected_features_with_fewer_measurements(data):
    X, _ = data
    full = qk.projected_quantum_features(X)
    only_z = qk.projected_quantum_features(X, paulis="Z")
    np.testing.assert_allclose(only_z, full[:, 8:], atol=1e-12)  # 4 qubits
    for settings in (
        {"paulis": "XX"},
        {"paulis": "XA"},
        {"subsystem": 0},
        {"subsystem": 5},
        {"subsystem": 2, "groups": "ring"},
    ):
        with pytest.raises(ValueError, match="paulis|subsystem|entanglement"):
            qk.projected_quantum_features(X, **settings)


@pytest.mark.parametrize(
    ("edges", "angle"), [(None, np.pi / 2), ([(0, 2), (1, 2)], 0.7)]
)
def test_covariant_kernel_matches_pennylane(rng, edges, angle):
    X = rng.uniform(-3, 3, (4, 6))

    @qml.qnode(qml.device("default.qubit", wires=3))
    def state(x):
        for q in range(3):
            qml.RY(angle, wires=q)
        for pair in edges or [(0, 1), (1, 2)]:
            qml.CZ(wires=pair)
        for q in range(3):
            qml.RZ(x[2 * q + 1], wires=q)
            qml.RX(x[2 * q], wires=q)
        return qml.state()

    S = np.array([state(x) for x in X])
    got = qk.covariant_kernel.gram_matrix(X, X, edges=edges, fiducial_angle=angle)
    np.testing.assert_allclose(got, np.abs(S @ S.conj().T) ** 2, atol=1e-12)
    assert float(
        qk.covariant_kernel(X[0], X[1], edges=edges, fiducial_angle=angle)
    ) == pytest.approx(float(got[0, 1]))


@pytest.mark.parametrize("edges", [None, [(0, 1), (0, 2), (1, 2)]])
def test_covariant_kernel_solves_labeling_cosets(edges):
    from qcml.data import generate_labeling_cosets

    X, y = generate_labeling_cosets(40, 6, noise=0.0, edges=edges, random_state=1)
    K = np.asarray(qk.covariant_kernel.gram_matrix(X, X, edges=edges))
    same = y[:, None] == y[None, :]
    np.testing.assert_allclose(K[same], 1.0, atol=1e-12)  # one state per coset
    assert np.ptp(K[~same]) < 1e-12
    assert K[~same].max() < 0.9
    assert len(np.unique(X.round(8), axis=0)) > 10  # the angles themselves differ


def test_covariant_kernel_input_validation(rng):
    with pytest.raises(ValueError, match="two features"):
        qk.covariant_kernel.gram_matrix(
            rng.normal(size=(2, 3)), rng.normal(size=(2, 3))
        )
    X = rng.normal(size=(2, 4))
    with pytest.raises(ValueError, match="Edge"):
        qk.covariant_kernel.gram_matrix(X, X, edges=[(0, 2)])


@pytest.mark.parametrize(
    "kernel",
    [
        qk.separable_kernel,
        qk.angle_embedding_kernel,
        qk.iqp_embedding_kernel,
        qk.zz_feature_map_kernel,
        qk.hardware_efficient_kernel,
        qk.covariant_kernel,
        qk.projected_quantum_kernel,
    ],
)
def test_the_same_data_is_simulated_once(monkeypatch, kernel):
    simulated = []
    from qcml.kernels import _quantum_jax

    original = _quantum_jax.map_in_chunks

    def counting(fn, X):
        simulated.append(len(X))
        return original(fn, X)

    monkeypatch.setattr(_quantum_jax, "map_in_chunks", counting)
    X = jnp.asarray(np.random.default_rng(0).uniform(0, 3, (5, 4)))
    same = np.asarray(kernel.gram_matrix(X, X.copy()))
    assert simulated == [5]
    simulated.clear()
    # different data is still simulated separately, and gives the same values
    other = np.asarray(
        kernel.gram_matrix(
            X,
            np.vstack([X, X[:1] + 0.1]),
            **({"gamma": 1.0} if kernel is qk.projected_quantum_kernel else {}),
        )
    )
    assert simulated == [5, 6]
    if kernel is not qk.projected_quantum_kernel:
        np.testing.assert_allclose(same, other[:, :5], atol=1e-12)


def test_the_same_data_runs_once_on_a_backend():
    from qcml.backends import get_backend

    backend = get_backend("pennylane")

    class Counting(type(backend)):
        runs = 0

        def state(self, *args, **kwargs):
            type(self).runs += 1
            return super().state(*args, **kwargs)

    X = np.random.default_rng(0).uniform(0, 3, (4, 2))
    K = qk.zz_feature_map_kernel.gram_matrix(X, X, backend=Counting())
    assert Counting.runs == 1  # one table with all points, not two
    np.testing.assert_allclose(
        K, qk.zz_feature_map_kernel.gram_matrix(X, X), atol=1e-12
    )


@pytest.mark.parametrize("entanglement", ["full", "linear", "circular"])
@pytest.mark.parametrize("paulis", [("Z",), ("Z", "ZZ"), ("ZZ",), ("Z", "ZZ", "ZZZ")])
def test_diagonal_pauli_maps_match_the_gate_by_gate_simulation(paulis, entanglement):
    """Maps with only Z use one phase per layer; the states must not change."""
    X = np.random.default_rng(1).uniform(-4, 4, (3, 4))
    terms = [
        (group, pauli)
        for pauli in paulis
        for group in feature_maps.qubit_groups(4, len(pauli), entanglement)
    ]
    from qcml.backends import get_backend
    from qcml.kernels import _quantum_jax
    from qcml.kernels.feature_maps import pauli_circuit

    states = _quantum_jax.pauli_states_fn(4, tuple(terms), 3)(X)
    for x, state in zip(X, states, strict=True):
        expected = np.asarray(
            get_backend("pennylane").state(pauli_circuit(x, terms, 3))
        )
        overlap = np.abs(np.vdot(expected, np.asarray(state)))
        np.testing.assert_allclose(overlap, 1.0, atol=1e-12)


KERNELS = [
    (qk.separable_kernel, {"encoding_layers": 3}),
    (qk.angle_embedding_kernel, {"rotation": "X"}),
    (qk.angle_embedding_kernel, {"rotation": "Y"}),
    (qk.angle_embedding_kernel, {"rotation": "Z"}),
    (qk.amplitude_embedding_kernel, {"pad_with": 0.3}),
    (qk.iqp_embedding_kernel, {"repeats": 2}),
    (qk.iqp_embedding_kernel, {"feature_map": "havlicek"}),
    (qk.pauli_feature_map_kernel, {"paulis": ("X", "YZ"), "entanglement": "circular"}),
    (qk.z_feature_map_kernel, {}),
    (qk.zz_feature_map_kernel, {"scale": 0.7}),
    (qk.hardware_efficient_kernel, {"rotations": ("X", "Z"), "entangler": "CZ"}),
    (qk.covariant_kernel, {"edges": [(0, 1)], "fiducial_angle": 0.4}),
    (qk.projected_quantum_kernel, {}),
    (qk.projected_quantum_kernel, {"embedding": "IQP", "subsystem": 2}),
]


@pytest.mark.parametrize(("kernel", "settings"), KERNELS)
def test_the_simulator_and_jax_give_the_same_values(kernel, settings):
    """NumPy data run on qcml's simulator, JAX data on JAX."""
    rng = np.random.default_rng(3)
    X, Y = rng.uniform(-2, 2, (7, 4)), rng.uniform(-2, 2, (5, 4))
    ours = kernel.gram_matrix(X, Y, **settings)
    assert type(ours) is np.ndarray
    for theirs in (
        kernel.gram_matrix(jnp.asarray(X), Y, **settings),
        kernel.gram_matrix(X, Y, backend="pennylane", **settings),
    ):
        assert not isinstance(theirs, np.ndarray)
        np.testing.assert_allclose(ours, np.asarray(theirs), atol=1e-12)


def test_numpy_data_need_no_jax_or_pennylane():
    """In a new process, because the other tests have loaded both."""
    code = """
import sys
import numpy as np
from qcml.kernels import quantum_kernels as qk
from qcml.utils.kernel import compute_gram_matrix
X = np.random.default_rng(0).uniform(-1, 1, (3, 4))
for name in qk.__all__:
    if name.endswith("_kernel"):
        assert compute_gram_matrix(X, X[:2], getattr(qk, name)).shape == (3, 2)
print(sorted({"jax", "pennylane"} & set(sys.modules)))
"""
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "[]"
