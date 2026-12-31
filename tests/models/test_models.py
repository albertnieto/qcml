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

"""Every model in qcml.models must fit and predict on a tiny dataset.

These are smoke tests: they run very few optimisation steps and only check
that the full fit / predict path works end to end with current PennyLane, JAX
and scikit-learn releases.
"""

from __future__ import annotations

import inspect
import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

import qcml.models as M

FAST_SETTINGS = {
    "max_steps": 3,
    "n_episodes": 2,
    "max_iter": 20,
    "batch_size": 4,
    "max_vmap": 4,
    "n_layers": 1,
    "convergence_interval": 2,
}
IMAGE_MODELS = {"ConvolutionalNeuralNetwork", "QuanvolutionalNeuralNetwork", "WeiNet"}
PRECOMPUTED = {"KernelPerceptron"}
REQUIRED_ARGS = {
    "KernelMLPClassifier": {
        "hidden_layer_sizes": [8],
        "learning_rate_init": 0.01,
        "num_classes": 2,
    }
}


def build(name):
    cls = getattr(M, name)
    params = inspect.signature(cls.__init__).parameters
    kwargs = {k: v for k, v in FAST_SETTINGS.items() if k in params}
    kwargs.update(REQUIRED_ARGS.get(name, {}))
    return cls(**kwargs)


def dataset(name):
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(16, 16 if name in IMAGE_MODELS else 4))
    y = np.where(X[:, 0] + X[:, 1] > 0, 1, -1)
    return X, y


@pytest.mark.slow
@pytest.mark.parametrize("name", M.__all__)
def test_fit_and_predict(name):
    model = build(name)
    X, y = dataset(name)
    if name in PRECOMPUTED:
        X = X @ X.T
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence warnings are expected here
        model.fit(X, y)
        predictions = np.asarray(model.predict(X)).ravel()
    assert predictions.shape == (len(y),)
    assert set(np.unique(predictions)) <= set(np.unique(y))


@pytest.mark.parametrize("name", [n for n in M.__all__ if n != "KernelMLPClassifier"])
def test_models_follow_the_scikit_learn_parameter_api(name):
    """get_params / clone must work so models can be used in grid searches."""
    model = build(name)
    assert clone(model).get_params().keys() == model.get_params().keys()


@pytest.mark.slow
def test_quantum_kitchen_sinks_instances_do_not_share_state():
    X, y = dataset("QuantumKitchenSinks")
    a = M.QuantumKitchenSinks(n_episodes=2, random_state=0).fit(X, y)
    b = M.QuantumKitchenSinks(n_episodes=2, random_state=1).fit(X, y)
    assert a.linear_model_ is not b.linear_model_


@pytest.mark.slow
def test_projected_quantum_kernel_predictions_do_not_depend_on_the_test_batch():
    """The bandwidth must come from the training data, not from the points we predict.

    It used to be recomputed from the variance of the test batch, so the prediction
    for a point changed depending on which other points were passed with it.
    """
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 3))
    y = np.where(X[:, 0] + 0.5 * X[:, 1] > 0, 1, -1)
    model = M.ProjectedQuantumKernel(trotter_steps=2).fit(X, y)
    X_test = rng.normal(size=(8, 3))
    batch = model.predict_proba(X_test)
    one_by_one = np.vstack([model.predict_proba(x[None]) for x in X_test])
    np.testing.assert_allclose(batch, one_by_one, atol=1e-10)


SEEDED_MODELS = [
    n
    for n in M.__all__
    if "random_state" in inspect.signature(getattr(M, n).__init__).parameters
]


def _outputs(model, X):
    if hasattr(model, "predict_proba"):
        try:
            return np.asarray(model.predict_proba(X))
        except (AttributeError, NotImplementedError):
            pass
    return np.asarray(model.predict(X))


@pytest.mark.slow
@pytest.mark.parametrize("name", SEEDED_MODELS)
def test_fitting_twice_gives_the_same_model(name):
    """With a fixed random_state, every fit must start from the same random numbers.

    The random number generator used to be created in __init__, so a second fit
    continued its sequence and started from different initial weights.
    """
    model = build(name)
    if model.get_params()["random_state"] is None:
        model.set_params(random_state=0)  # scikit-learn models default to None
    X, y = dataset(name)
    if name in PRECOMPUTED:
        X = X @ X.T
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = _outputs(model.fit(X, y), X)
        second = _outputs(model.fit(X, y), X)
    np.testing.assert_allclose(first, second, atol=1e-10)


@pytest.mark.parametrize("labels", [(-1, 1), (0, 1), (3, 7)])
def test_custom_perceptron_learns_separable_data_with_any_labels(labels):
    """Labels -1/1 used to be mapped to +1/+1, so nothing was learned."""
    from qcml.models import PerceptronCustom

    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 2))
    y = np.where(X[:, 0] - X[:, 1] > 0, labels[1], labels[0])
    model = PerceptronCustom(max_iter=50).fit(X, y)
    assert model.score(X, y) == 1.0
    assert set(np.unique(model.predict(X))) == set(labels)


# --- Checks of individual models against the papers they implement -------------


def test_weinet_uses_all_nine_shift_operators():
    """Wei et al. (2021), Eqs. 9-10: Q_k = S(a) (x) S(b) for all 9 pairs (a, b)."""
    model = M.WeiNet()
    model.rng_ = np.random.default_rng(0)
    model.initialize(16)  # 4x4 images, 4 qubits
    x = np.random.default_rng(1).uniform(size=16)
    outputs = model._means(x[None])[0]
    assert len(outputs) == len(model.circuits) == 9
    for i in range(9):
        for j in range(i):
            assert not np.allclose(outputs[i], outputs[j]), (i, j)


def test_weinet_rejects_an_unknown_filter():
    with pytest.raises(ValueError, match="Unknown filter_name"):
        M.WeiNet(filter_name="blur").fit(np.zeros((4, 16)), np.array([-1, 1, -1, 1]))


def _qbm_reference(thetas, x, n_qubits, n_visible, observable_type, temperature):
    """Dense Gibbs-state expectation of Bowles et al. (2024), Eq. C8."""
    from functools import reduce
    from itertools import combinations

    from scipy.linalg import expm

    Z = np.diag([1.0, -1.0])
    X = np.array([[0.0, 1.0], [1.0, 0.0]])

    def on(ops):
        return reduce(np.kron, [ops.get(q, np.eye(2)) for q in range(n_qubits)])

    H = np.zeros((2**n_qubits, 2**n_qubits))
    count = 0
    for i in range(n_qubits):
        H += thetas[count] @ x * on({i: Z})
        H += thetas[count + 1] @ x * on({i: X})
        count += 2
    for i, j in combinations(range(n_qubits), 2):
        H += thetas[count] @ x * on({i: Z, j: Z})
        count += 1
    rho = expm(-H / temperature)
    rho /= np.trace(rho)
    if observable_type == "sum":
        obs = sum(on({i: Z}) for i in range(n_visible)) / n_visible
    else:
        obs = on(dict.fromkeys(range(n_visible), Z))
    return np.trace(rho @ obs).real


@pytest.mark.parametrize(
    ("visible_qubits", "observable_type"),
    [("full", "sum"), ("half", "sum"), ("half", "product"), ("single", "product")],
)
def test_quantum_boltzmann_machine_matches_the_paper(visible_qubits, observable_type):
    model = M.QuantumBoltzmannMachine(
        visible_qubits=visible_qubits, observable_type=observable_type
    )
    model.rng_ = np.random.default_rng(0)
    model.initialize(4)
    thetas = model.params_["thetas"] * 0.3
    X = np.random.default_rng(1).normal(size=(3, 4))
    got = model.forward({"thetas": thetas}, X)
    want = [
        _qbm_reference(thetas, x, 4, model.n_visible, observable_type, 1.0) for x in X
    ]
    np.testing.assert_allclose(got, want, atol=1e-8)


def test_metric_learning_pairs_are_drawn_independently():
    from qcml.models.quantum.quantum_metric_learning import _random_pairs
    from qcml.utils import random

    A = np.arange(50.0)[:, None]
    B = 100 + np.arange(3.0)[:, None]
    A_pairs, B_pairs = _random_pairs(A, B, random.key(0), 64)
    assert A_pairs.shape == (64, 2, 1)
    assert B_pairs.shape == (64, 2, 1)
    # within-class pairs are not just a point with itself (that overlap is always 1)
    assert np.mean(A_pairs[:, 0] != A_pairs[:, 1]) > 0.5
    # every point of the small class is used, whatever the size of the other class
    assert set(np.asarray(B_pairs).ravel()) == {100.0, 101.0, 102.0}


def test_data_reuploading_uses_one_rotation_per_qubit_and_layer():
    """Perez-Salinas et al. (2020), Eq. 5: L(i) = U(theta_i + w_i * x)."""
    from qcml.models import DataReuploadingClassifier

    model = DataReuploadingClassifier(n_layers=2)
    model.rng_ = np.random.default_rng(0)
    model.initialize(3)
    assert [gate[0] for gate in model.circuit.gates] == ["rz", "ry", "rz"] * 3
    x = np.array([0.1, 0.2, 0.3])
    angles = model._angles(model.params_, x[None], np)[0].reshape(3, 3)
    thetas, omegas = model.params_["thetas"][0], model.params_["omegas"]
    np.testing.assert_allclose(angles, thetas + omegas * x)


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
@pytest.mark.parametrize("name", ["CircuitCentricClassifier", "TreeTensorClassifier"])
def test_predict_proba_returns_probabilities(name):
    model = build(name)
    X, y = dataset(name)
    model.fit(X, y)
    bias = "b" if "b" in model.params_ else "bias"
    model.params_[bias] = model.params_[bias] + 5.0  # push the output outside [-1, 1]
    proba = model.predict_proba(X)
    assert np.all(proba >= 0)
    assert np.all(proba <= 1)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_quanvolutional_filters_have_different_layouts():
    import pennylane as qml

    model = M.QuanvolutionalNeuralNetwork(jit=False)
    model.rng_ = np.random.default_rng(0)
    layouts = []
    for _ in range(3):
        model.construct_random_circuit()
        x = np.zeros(model.qkernel_shape**2)
        tape = qml.workflow.construct_tape(model.circuit)(x)
        (layers,) = [op for op in tape.operations if op.name == "RandomLayers"]
        gates = layers.decomposition()
        layouts.append(tuple((op.name, tuple(op.wires)) for op in gates))
    assert len(set(layouts)) == 3


@pytest.mark.slow
@pytest.mark.parametrize("labels", [(-1, 1), (3, 7)])
def test_kernel_mlp_learns_and_returns_the_original_labels(labels):
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(200, 2))
    y = np.where(X[:, 0] + X[:, 1] > 0, labels[1], labels[0])
    model = M.KernelMLPClassifier(
        hidden_layer_sizes=[16], learning_rate_init=0.05, num_classes=2, max_iter=200
    )
    predictions = np.asarray(model.fit(X, y).predict(X))
    assert set(np.unique(predictions)) <= set(labels)
    assert np.mean(predictions == y) > 0.9


@pytest.mark.parametrize(
    ("qcml_kernel", "sk_kernel", "params"),
    [
        ("rbf", "rbf", {"gamma": "scale"}),
        ("rbf", "rbf", {"gamma": 0.3}),
        ("sigmoid", "sigmoid", {"gamma": 0.2, "coef0": 0.5}),
        ("polynomial", "poly", {"degree": 2, "coef0": 1.0}),
    ],
)
def test_svc_custom_matches_scikit_learn(qcml_kernel, sk_kernel, params):
    from sklearn.svm import SVC as SkSVC

    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    y = np.where(X[:, 0] * X[:, 1] > 0, 1, -1)
    sk_params = {"gamma": 1.0, **params} if sk_kernel == "poly" else params
    ours = M.SVCCustom(kernel=qcml_kernel, **params).fit(X, y)
    theirs = SkSVC(kernel=sk_kernel, **sk_params).fit(X, y)
    np.testing.assert_allclose(
        ours.decision_function(X), theirs.decision_function(X), atol=1e-6
    )


def test_svc_custom_passes_gamma_and_kernel_params_to_the_kernel():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    y = np.where(X[:, 0] > 0, 1, -1)

    def decision(**kwargs):
        return M.SVCCustom(**kwargs).fit(X, y).decision_function(X)

    assert not np.allclose(
        decision(kernel="laplacian", gamma=0.01),
        decision(kernel="laplacian", gamma=100),
    )
    assert not np.allclose(
        decision(kernel="anova", kernel_params={"d": 1}),
        decision(kernel="anova", kernel_params={"d": 3}),
    )
    model = clone(M.SVCCustom(kernel="anova", kernel_params={"d": 3}))
    assert model.get_params()["kernel"] == "anova"
    with pytest.raises(TypeError, match="kernel_params"):
        M.SVCCustom(kernel="anova", d=3)


def test_svc_defaults_to_the_rbf_kernel_and_accepts_raw_features():
    from sklearn.svm import SVC as SkSVC

    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    y = np.where(X[:, 0] * X[:, 1] > 0, 1, -1)
    ours = M.SVC().fit(X, y)  # failed before: the default was "precomputed"
    theirs = SkSVC(kernel="rbf", max_iter=2000).fit(X, y)
    np.testing.assert_allclose(
        ours.decision_function(X), theirs.decision_function(X), atol=1e-8
    )


def test_svc_still_accepts_a_precomputed_kernel():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    y = np.where(X[:, 0] > 0, 1, -1)
    model = M.SVC(kernel="precomputed").fit(X @ X.T, y)
    assert np.mean(model.predict(X @ X.T) == y) > 0.9


def test_every_sklearn_model_is_recognised_as_a_classifier():
    """``ClassifierMixin`` must come before ``BaseEstimator``: otherwise scikit-learn
    (>= 1.6) does not see a classifier, uses unstratified folds in
    ``GridSearchCV(cv=k)`` and refuses scorers such as ``roc_auc``."""
    from sklearn.base import is_classifier

    import qcml.models as qm

    not_estimators = {
        "KernelMLPClassifier"
    }  # a plain PyTorch wrapper, not an estimator
    for name in qm.__all__:
        if name in not_estimators:
            continue
        assert is_classifier(getattr(qm, name)()), f"{name} is not seen as a classifier"


RESCALING_MODELS = [
    "IQPKernelClassifier",
    "SeparableKernelClassifier",
    "ProjectedQuantumKernel",
    "AnsatzEmbeddingKernel",
]


@pytest.mark.parametrize("name", RESCALING_MODELS)
def test_rescale_false_gives_the_kernel_the_data_unchanged(name):
    rng = np.random.default_rng(0)
    X, y = rng.uniform(0, 2 * np.pi, size=(12, 3)), np.tile([-1, 1], 6)
    raw = getattr(M, name)(rescale=False, scaling=0.5).fit(X, y)
    np.testing.assert_array_equal(raw.transform(X), 0.5 * X)
    np.testing.assert_array_equal(raw.transform(X[:3] + 9), 0.5 * (X[:3] + 9))

    default = getattr(M, name)().fit(X, y).transform(X)
    np.testing.assert_allclose(default.min(axis=0), -np.pi / 2)
    np.testing.assert_allclose(default.max(axis=0), np.pi / 2)


def test_without_rescaling_the_iqp_classifier_separates_the_ad_hoc_data():
    """The labels come from this feature map, so the kernel separates them exactly."""
    from sklearn.model_selection import train_test_split

    from qcml.data import generate_adhoc
    from qcml.kernels import iqp_embedding_kernel

    split = train_test_split(*generate_adhoc(200, random_state=0), random_state=0)
    X_train, X_test, y_train, y_test = split
    settings = {"repeats": 2, "feature_map": "havlicek"}
    model = M.IQPKernelClassifier(C=100, rescale=False, **settings)
    model.fit(X_train, y_train)
    assert model.score(X_test, y_test) > 0.95

    same = M.SVCCustom(kernel=iqp_embedding_kernel, C=100, kernel_params=settings)
    same.fit(X_train, y_train)
    np.testing.assert_array_equal(model.predict(X_test), same.predict(X_test))


@pytest.mark.parametrize("n_features", [1, 2, 3])
def test_ansatz_embedding_kernel_uses_one_circuit(n_features):
    """The random angles are drawn once in fit, not for every kernel or chunk."""
    rng = np.random.default_rng(0)
    X, y = rng.uniform(-1, 1, size=(12, n_features)), np.tile([-1, 1], 6)
    model = M.AnsatzEmbeddingKernel(max_vmap=50).fit(X, y)
    points = model.transform(X)
    K = np.asarray(model.precompute_kernel(points, points))
    np.testing.assert_allclose(K, K.T, atol=1e-10)
    np.testing.assert_allclose(np.diag(K), 1, atol=1e-10)
    assert np.linalg.eigvalsh(K).min() > -1e-10

    # A new call, another chunk size and a new fit all give the same kernel.
    np.testing.assert_allclose(model.precompute_kernel(points, points), K, atol=1e-12)
    np.testing.assert_allclose(
        model.precompute_kernel(points[5:], points[:4]), K[5:, :4], atol=1e-12
    )
    again = M.AnsatzEmbeddingKernel(max_vmap=250).fit(X, y)
    np.testing.assert_allclose(again.precompute_kernel(points, points), K, atol=1e-12)
    other = M.AnsatzEmbeddingKernel(random_state=1).fit(X, y)
    assert np.abs(other.precompute_kernel(points, points) - K).max() > 1e-3


@pytest.mark.parametrize(
    "name",
    [n for n in M.__all__ if n != "KernelMLPClassifier" and n not in PRECOMPUTED],
)
def test_predicting_before_fitting_says_so(name):
    model = getattr(M, name)()
    X = np.zeros((2, 4))
    for method in ("predict", "predict_proba", "decision_function"):
        if not hasattr(model, method):
            continue
        with pytest.raises(NotFittedError):
            getattr(model, method)(X)


def test_svc_custom_checks_the_number_of_features():
    X = np.random.default_rng(0).normal(size=(12, 3))
    model = M.SVCCustom().fit(X, np.where(X[:, 0] > 0, 1, -1))
    with pytest.raises(ValueError, match="3 features"):
        model.predict(X[:, :2])


def test_kitchen_sinks_draws_a_number_for_every_measurement():
    X, y = dataset("QuantumKitchenSinks")
    model = M.QuantumKitchenSinks(n_episodes=50, random_state=0).fit(X, y)
    draws = model._draws(np.random.default_rng(0).uniform(size=(2000, 2)))
    assert len(np.unique(draws)) == 2000
    assert draws.min() > 0
    assert draws.max() <= 1
    assert abs(draws.mean() - 0.5) < 0.03
    # A point has the same features alone, in a batch and in another order.
    features = model.transform(X[:6])
    np.testing.assert_array_equal(model.transform(X[:6][::-1])[::-1], features)
    np.testing.assert_array_equal(model.transform(X[2:3]), features[2:3])


@pytest.mark.parametrize("name", ["PerceptronCustom", "KernelPerceptron"])
def test_the_old_n_iter_of_a_perceptron_still_works(name):
    X = np.random.default_rng(0).normal(size=(30, 2))
    y = np.where(X[:, 0] * X[:, 1] > 0, 1, -1)
    model = getattr(M, name)
    with pytest.warns(FutureWarning, match="max_iter"):
        old = model(n_iter=3).fit(X, y)
    new = model(max_iter=3).fit(X, y)
    np.testing.assert_array_equal(old.predict(X), new.predict(X))
    assert new.n_iter_ <= 3
