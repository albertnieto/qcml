"""Tests for kernels built from the user's own circuit (qcml.kernels.custom)."""

import jax
import jax.numpy as jnp
import numpy as np
import pennylane as qml
import pytest

from qcml.kernels import (
    fidelity_kernel,
    iqp_embedding_kernel,
    kernel_target_alignment,
    pauli_observables,
    projected_kernel,
    projected_quantum_kernel,
    train_kernel_alignment,
)
from qcml.kernels.custom import _alignment


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, np.pi, size=(10, 3))
    y = np.where(np.sin(X[:, 0]) + 0.3 * X[:, 1] > 1.2, 1, -1)
    return X, y


def iqp(x, wires):
    qml.IQPEmbedding(x, wires=wires, n_repeats=2)


def angle_then_rotations(x, wires, params):
    """Trainable rotations BEFORE the data gates (after them they would cancel)."""
    for w in wires:
        qml.RY(params[w], wires=w)
        qml.RZ(params[len(wires) + w], wires=w)
    qml.AngleEmbedding(x, wires=wires, rotation="Y")


def test_fidelity_kernel_reproduces_the_builtin_iqp_kernel(data):
    X, _ = data
    mine = np.asarray(fidelity_kernel(iqp).gram_matrix(X, X[:6]))
    reference = np.asarray(iqp_embedding_kernel.gram_matrix(X, X[:6], repeats=2))
    np.testing.assert_allclose(mine, reference, atol=1e-10)


def test_projected_kernel_reproduces_the_builtin_projected_kernel(data):
    X, _ = data
    mine = np.asarray(projected_kernel(iqp, gamma=0.7).gram_matrix(X, X[:6]))
    reference = np.asarray(
        projected_quantum_kernel.gram_matrix(X, X[:6], embedding="IQP", gamma=0.7)
    )
    np.testing.assert_allclose(mine, reference, atol=1e-10)


def test_projected_kernel_default_gamma_matches_the_builtin_rule(data):
    X, _ = data
    mine = np.asarray(projected_kernel(iqp).gram_matrix(X, X))
    reference = np.asarray(projected_quantum_kernel.gram_matrix(X, X, embedding="IQP"))
    np.testing.assert_allclose(mine, reference, atol=1e-10)


def test_a_trainable_fidelity_kernel_is_a_valid_kernel(data):
    X, _ = data
    kernel = fidelity_kernel(angle_then_rotations)
    params = np.random.default_rng(1).uniform(0, 2 * np.pi, 6)
    K = np.asarray(kernel.gram_matrix(X, X, params=params))
    np.testing.assert_allclose(K, K.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(K), 1.0, atol=1e-12)
    assert K.min() >= -1e-12
    assert K.max() <= 1 + 1e-12
    assert np.linalg.eigvalsh(K).min() > -1e-10


def test_pairwise_form_matches_gram_matrix(data):
    X, _ = data
    kernel = fidelity_kernel(angle_then_rotations)
    params = np.arange(6) * 0.3
    gram = np.asarray(kernel.gram_matrix(X[:3], X[:3], params=params))
    assert float(kernel(X[0], X[2], params=params)) == pytest.approx(gram[0, 2])
    projected = projected_kernel(angle_then_rotations, gamma=0.5)
    pgram = np.asarray(projected.gram_matrix(X[:3], X[:3], params=params))
    assert float(projected(X[1], X[2], params=params)) == pytest.approx(pgram[1, 2])


def test_the_one_qubit_angle_kernel_has_the_known_closed_form():
    kernel = fidelity_kernel(lambda x, wires: qml.RY(x[0], wires=wires[0]))
    X = np.array([[0.3], [1.1]])
    assert float(kernel(X[0], X[1])) == pytest.approx(np.cos((0.3 - 1.1) / 2) ** 2)


def test_you_choose_what_is_measured():
    """Product state RY(x_i) on each qubit: <Z_0 Z_1> = cos(x_0) cos(x_1)."""

    def embedding(x, wires):
        qml.AngleEmbedding(x, wires=wires, rotation="Y")

    zz = [qml.PauliZ(0) @ qml.PauliZ(1)]
    kernel = projected_kernel(embedding, observables=zz, gamma=1.0)
    X = np.array([[0.4, 1.0], [1.3, 0.2], [2.0, 2.5]])
    f = np.cos(X[:, 0]) * np.cos(X[:, 1])
    expected = np.exp(-((f[:, None] - f[None, :]) ** 2))
    np.testing.assert_allclose(
        np.asarray(kernel.gram_matrix(X, X)), expected, atol=1e-12
    )
    np.testing.assert_allclose(np.asarray(kernel.features(X)).ravel(), f, atol=1e-12)


def test_observables_can_be_given_as_a_function_of_the_number_of_qubits(data):
    X, _ = data
    kernel = projected_kernel(
        iqp, observables=lambda n: pauli_observables(n, "Z"), gamma=1.0
    )
    assert np.asarray(kernel.features(X)).shape == (len(X), 3)
    both = projected_kernel(
        iqp, observables=lambda n: pauli_observables(n, "Z", pairs=True)
    )
    assert np.asarray(both.features(X)).shape == (len(X), 3 + 2)


def test_pauli_observables_counts_and_validation():
    assert len(pauli_observables(4)) == 12
    assert len(pauli_observables(4, "XZ", pairs=True)) == 8 + 6
    with pytest.raises(ValueError, match="letters"):
        pauli_observables(3, "XQ")
    with pytest.raises(ValueError, match="letters"):
        pauli_observables(3, "")


def test_more_qubits_than_features_is_allowed(data):
    X, _ = data

    def embedding(x, wires):
        qml.AngleEmbedding(x, wires=wires[: len(x)], rotation="Y")
        qml.CNOT(wires=[wires[0], wires[-1]])  # entangle with an extra qubit

    K = np.asarray(fidelity_kernel(embedding, n_qubits=4).gram_matrix(X, X))
    np.testing.assert_allclose(np.diag(K), 1.0, atol=1e-12)


def test_params_are_checked(data):
    X, _ = data
    trainable = fidelity_kernel(angle_then_rotations)
    with pytest.raises(ValueError, match="trainable parameters"):
        trainable.gram_matrix(X, X)
    fixed = fidelity_kernel(iqp)
    with pytest.raises(ValueError, match="no params"):
        fixed.gram_matrix(X, X, params=np.zeros(3))
    with pytest.raises(ValueError, match="signature"):
        fidelity_kernel(lambda x: None)
    with pytest.raises(ValueError, match="function"):
        fidelity_kernel("not callable")
    with pytest.raises(ValueError, match="gamma"):
        projected_kernel(iqp)(X[0], X[1])


def test_the_gradient_through_the_simulation_is_exact(data):
    X, y = data
    kernel = fidelity_kernel(angle_then_rotations)
    target = jnp.asarray(y, dtype=float)

    def alignment(p):
        return _alignment(kernel.gram_matrix(X, X, params=p), target, True)

    p0 = jnp.asarray(np.random.default_rng(2).uniform(0, 2 * np.pi, 6))
    grad = np.asarray(jax.grad(alignment)(p0))
    step = 1e-6
    numeric = np.array(
        [
            (alignment(p0.at[i].add(step)) - alignment(p0.at[i].add(-step)))
            / (2 * step)
            for i in range(6)
        ]
    )
    np.testing.assert_allclose(grad, numeric, atol=1e-6)


def test_the_jax_alignment_equals_the_numpy_one(data):
    X, y = data
    K = np.asarray(fidelity_kernel(iqp).gram_matrix(X, X))
    for centered in (False, True):
        assert float(
            _alignment(jnp.asarray(K), jnp.asarray(y, dtype=float), centered)
        ) == (pytest.approx(kernel_target_alignment(K, y, centered=centered)))


def test_training_increases_the_alignment(data):
    X, y = data
    kernel = fidelity_kernel(angle_then_rotations)
    start = np.random.default_rng(3).uniform(0, 2 * np.pi, 6)
    params, history = train_kernel_alignment(
        kernel, X, y, start, steps=40, learning_rate=0.1
    )
    assert len(history) == 40
    assert history[-1] > history[0] + 0.01
    final = kernel_target_alignment(
        np.asarray(kernel.gram_matrix(X, X, params=params)), y, centered=True
    )
    assert final > history[0]


def test_train_kernel_alignment_validation(data):
    X, y = data
    kernel = fidelity_kernel(angle_then_rotations)
    with pytest.raises(ValueError, match="two classes"):
        train_kernel_alignment(kernel, X, np.zeros(len(X)), np.zeros(6))
    with pytest.raises(ValueError, match="steps"):
        train_kernel_alignment(kernel, X, y, np.zeros(6), steps=-1)
    with pytest.raises(ValueError, match="gram_matrix"):
        train_kernel_alignment(lambda a, b: 0, X, y, np.zeros(6))


def test_a_custom_kernel_plugs_into_svccustom(data):
    from qcml.models import SVCCustom

    X, y = data
    kernel = fidelity_kernel(angle_then_rotations)
    params = np.linspace(0.1, 1.0, 6)
    model = SVCCustom(kernel=kernel, kernel_params={"params": params}, C=10).fit(X, y)
    assert model.score(X, y) > 0.8
    assert set(model.predict(X)) <= {-1, 1}


def test_gates_after_the_last_data_gate_do_not_change_the_fidelity_kernel(data):
    """V(theta) applied after the embedding cancels: |<phi'|V^+ V|phi>|^2 = |<phi'|phi>|^2."""
    X, _ = data

    def trailing(x, wires, params):
        qml.AngleEmbedding(x, wires=wires, rotation="Y")
        for w in wires:
            qml.RZ(params[w], wires=w)
            qml.RY(params[len(wires) + w], wires=w)

    kernel = fidelity_kernel(trailing)
    rng = np.random.default_rng(5)
    K1 = np.asarray(kernel.gram_matrix(X, X, params=rng.uniform(0, 6, 6)))
    K2 = np.asarray(kernel.gram_matrix(X, X, params=rng.uniform(0, 6, 6)))
    np.testing.assert_allclose(K1, K2, atol=1e-10)


def test_trailing_gates_change_a_projected_kernel_only_if_observables_are_incomplete(
    data,
):
    """With X, Y and Z measured on every qubit, a one-qubit rotation only permutes the
    three expectation values, so the distance (and the kernel) is unchanged. With Z
    alone the rotation matters."""
    X, _ = data

    def trailing(x, wires, params):
        qml.AngleEmbedding(x, wires=wires, rotation="Y")
        for w in wires:
            qml.RX(params[w], wires=w)

    def gram(observables, angle):
        kernel = projected_kernel(trailing, observables=observables, gamma=1.0)
        return np.asarray(kernel.gram_matrix(X, X, params=np.full(3, angle)))

    z_only = pauli_observables(3, paulis="Z")
    assert np.abs(gram(z_only, 0.0) - gram(z_only, 1.0)).max() > 1e-3
    np.testing.assert_allclose(gram(None, 0.0), gram(None, 1.0), atol=1e-10)
