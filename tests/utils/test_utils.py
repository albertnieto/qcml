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

"""Shared helpers: circuit broadcasting, kernel utilities and training."""

from __future__ import annotations

import warnings

import jax.numpy as jnp
import numpy as np
import optax
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import rbf_kernel as sk_rbf
from sklearn.svm import SVC

from qcml.kernels import exponential_chi2_kernel
from qcml.kernels.classical.jax import rbf_kernel
from qcml.models.classical.kernel_perceptron import KernelPerceptron
from qcml.utils.circuits import _pattern_wires, broadcast
from qcml.utils.kernel import compute_gram_matrix, kernel_transform
from qcml.utils.model import make_kernel_classifier, train


# --------------------------------------------------------------------------- #
# broadcast (replacement for the removed qml.broadcast)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("pattern", "n", "expected"),
    [
        ("single", 3, [[0], [1], [2]]),
        ("double", 5, [[0, 1], [2, 3]]),
        ("double_odd", 5, [[1, 2], [3, 4]]),
        ("chain", 4, [[0, 1], [1, 2], [2, 3]]),
        ("ring", 4, [[0, 1], [1, 2], [2, 3], [3, 0]]),
        ("ring", 2, [[0, 1]]),
        ("ring", 1, []),
        ("all_to_all", 3, [[0, 1], [0, 2], [1, 2]]),
        ([[0, 2], [1, 3]], 4, [[0, 2], [1, 3]]),
    ],
)
def test_broadcast_patterns_match_pennylane(pattern, n, expected):
    assert _pattern_wires(range(n), pattern) == expected


def test_broadcast_queues_parametrised_gates():
    qml = pytest.importorskip("pennylane")
    params = np.array([0.1, 0.2, 0.3])
    with qml.tape.QuantumTape() as tape:
        broadcast(qml.CRZ, wires=range(3), pattern="ring", parameters=params)
    assert [op.name for op in tape.operations] == ["CRZ"] * 3
    assert [op.wires.tolist() for op in tape.operations] == [[0, 1], [1, 2], [2, 0]]
    np.testing.assert_allclose([op.parameters[0] for op in tape.operations], params)


def test_broadcast_checks_parameter_count():
    qml = pytest.importorskip("pennylane")
    with pytest.raises(ValueError, match="parameter sets"):
        broadcast(qml.CRZ, wires=range(3), pattern="ring", parameters=[0.1])


# --------------------------------------------------------------------------- #
# Kernel utilities
# --------------------------------------------------------------------------- #
def test_compute_gram_matrix_matches_sklearn(rng):
    X1 = rng.normal(size=(7, 3))
    X2 = rng.normal(size=(5, 3))
    K = compute_gram_matrix(jnp.asarray(X1), jnp.asarray(X2), rbf_kernel, gamma=0.5)
    np.testing.assert_allclose(K, sk_rbf(X1, X2, gamma=0.5), rtol=1e-5)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_compute_gram_matrix_works_with_every_backend(rng, backend):
    from qcml import kernels

    if backend == "torch":
        pytest.importorskip("torch")
    X1 = rng.normal(size=(7, 3))
    X2 = rng.normal(size=(5, 3))
    for name, sk_kernel, params in [
        ("rbf_kernel", sk_rbf, {"gamma": 0.5}),
    ]:
        K = compute_gram_matrix(
            X1, X2, getattr(kernels, name), backend=backend, **params
        )
        assert tuple(K.shape) == (7, 5)
        np.testing.assert_allclose(
            np.asarray(K), sk_kernel(X1, X2, **params), rtol=1e-5
        )


def test_compute_gram_matrix_falls_back_to_vmap_for_single_vector_kernels(rng):
    def dot_kernel(x1, x2):  # works only for single vectors
        return jnp.dot(x1, x2)

    X1, X2 = rng.normal(size=(4, 3)), rng.normal(size=(6, 3))
    np.testing.assert_allclose(
        compute_gram_matrix(X1, X2, dot_kernel), X1 @ X2.T, rtol=1e-6
    )


def test_kernel_transform_with_a_numpy_kernel(rng):
    from qcml.kernels import polynomial_kernel

    X_train, X_val = rng.normal(size=(20, 3)), rng.normal(size=(6, 3))
    out = kernel_transform(
        X_train, X_val, None, None, polynomial_kernel, {"degree": 2}, n_centers=4
    )
    assert out[0].shape == (20, 4)
    assert out[1].shape == (6, 4)


def test_kernel_transform_is_reproducible_with_random_state(rng):
    X_train, X_val = rng.normal(size=(20, 3)), rng.normal(size=(6, 3))
    y_train, y_val = rng.integers(2, size=20), rng.integers(2, size=6)
    kwargs = {"kernel_func": rbf_kernel, "n_centers": 4, "random_state": 0}
    a = kernel_transform(X_train, X_val, y_train, y_val, **kwargs)
    b = kernel_transform(X_train, X_val, y_train, y_val, **kwargs)
    assert a[0].shape == (20, 4)
    assert a[1].shape == (6, 4)
    np.testing.assert_allclose(a[0], b[0])


def test_kernel_transform_caps_centers_at_number_of_samples(rng):
    X = rng.normal(size=(3, 2))
    out, *_ = kernel_transform(X, X, None, None, rbf_kernel, n_centers=10)
    assert out.shape == (3, 3)


# --------------------------------------------------------------------------- #
# make_kernel_classifier
# --------------------------------------------------------------------------- #
def test_default_kernel_classifier_is_a_probabilistic_precomputed_svc(rng):
    clf = make_kernel_classifier(None, C=2.0, random_state=1)
    assert clf.C == 2.0
    assert clf.random_state == 1

    X = rng.normal(size=(30, 3))
    y = (X[:, 0] > 0).astype(int)
    proba = clf.fit(X @ X.T, y).predict_proba(X @ X.T)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert isinstance(clf.svc_, SVC)
    assert clf.svc_.kernel == "precomputed"
    assert clf.svc_.C == 2.0


def test_perceptron_option():
    assert isinstance(make_kernel_classifier("perceptron"), KernelPerceptron)


def test_custom_estimator_is_cloned_not_shared():
    template = LogisticRegression(C=5.0)
    clf = make_kernel_classifier(template, C=0.5)
    assert clf is not template
    assert clf.C == 0.5
    assert template.C == 5.0


def test_unknown_classifier_name():
    with pytest.raises(ValueError, match="Unknown classifier"):
        make_kernel_classifier("forest")


# --------------------------------------------------------------------------- #
# train
# --------------------------------------------------------------------------- #
class _TinyModel:
    """Minimal object with the attributes train expects."""

    batch_size = 4
    max_vmap = 4
    max_steps = 3
    learning_rate = 0.1
    jit = False

    def __init__(self):
        self.params_ = {"w": jnp.array(0.0)}


def test_train_warns_and_keeps_parameters_when_not_converged():
    model = _TinyModel()
    X, y = jnp.ones((8, 1)), jnp.ones(8)

    def loss(params, X, y):
        return jnp.mean((params["w"] * X[:, 0] - 3 * y) ** 2)

    keys = iter(range(100))

    def key_gen():
        import jax

        return jax.random.PRNGKey(next(keys))

    with pytest.warns(ConvergenceWarning, match="has not converged"):
        params = train(model, loss, optax.adam, X, y, key_gen)
    assert float(params["w"]) > 0  # parameters moved towards the optimum
    assert model.loss_history_.shape == (3,)


def test_train_rejects_incompatible_batch_size():
    model = _TinyModel()
    model.max_vmap = 3
    with warnings.catch_warnings(), pytest.raises(ValueError, match="multiple"):
        train(model, None, optax.adam, None, None, None)


def test_gram_matrix_keeps_the_kernel_s_own_error():
    X = np.array([[-1.0, 0.5], [0.5, 1.0]])
    with pytest.raises(ValueError, match="non-negative"):
        compute_gram_matrix(X, X, exponential_chi2_kernel)


@pytest.mark.parametrize("shape", [(4, 4), (5, 3), (8, 8)])
def test_gram_matrix_of_a_single_vector_kernel_for_any_shape(shape):
    import jax.numpy as jnp

    from qcml.utils.kernel import compute_gram_matrix

    def first_feature_rbf(x, y):  # written for two single vectors
        return jnp.exp(-((x[0] - y[0]) ** 2))

    X = np.random.default_rng(0).uniform(-2, 2, shape)
    expected = np.exp(-((X[:, None, 0] - X[None, :, 0]) ** 2))
    K = np.asarray(compute_gram_matrix(X, X, first_feature_rbf))
    np.testing.assert_allclose(K, expected, atol=1e-6)


def _first_feature_rbf(x, y):  # written for two single vectors
    return jnp.exp(-((x[0] - y[0]) ** 2))


def _first_feature_reference(X):
    X = np.asarray(X)
    return np.exp(-((X[:, None, 0] - X[None, :, 0]) ** 2))


def test_gram_matrix_of_a_single_vector_kernel_on_sparse_data():
    from qcml.utils.kernel import compute_gram_matrix

    X = (np.random.default_rng(0).random((6, 6)) < 0.3).astype(float)
    X[0] = X[-1] = 0
    X[:, -1] = 0  # the corner entries of the wrong matrix are right
    K = np.asarray(compute_gram_matrix(X, X, _first_feature_rbf))
    np.testing.assert_allclose(K, _first_feature_reference(X), atol=1e-6)


def test_gram_matrix_of_a_single_vector_kernel_inside_jit():
    import jax

    from qcml.utils.kernel import compute_gram_matrix

    X = jnp.asarray(np.random.default_rng(1).uniform(-2, 2, (4, 4)))
    K = jax.jit(lambda A: compute_gram_matrix(A, A, _first_feature_rbf))(X)
    np.testing.assert_allclose(np.asarray(K), _first_feature_reference(X), atol=1e-6)
