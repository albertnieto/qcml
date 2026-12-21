"""The realsv backend: thin wrappers around ``realsv.qml``."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("realsv.qml")

import qcml.models as qm
from qcml import kernels
from qcml.kernels.analysis import kernel_target_alignment
from qcml.models import SVCCustom
from qcml.utils.kernel import compute_gram_matrix

X = np.random.default_rng(0).uniform(0, 2 * np.pi, size=(8, 3))


@pytest.mark.parametrize(
    ("options", "pennylane_options"),
    [
        (
            {"feature_map": "iqp", "repeats": 2},
            {"feature_map": "pennylane", "repeats": 2},
        ),
        (
            {"feature_map": "havlicek", "repeats": 2},
            {"feature_map": "havlicek", "repeats": 2},
        ),
    ],
)
def test_fidelity_kernel_matches_the_pennylane_kernel(options, pennylane_options):
    ours = kernels.realsv_fidelity_kernel(**options).gram_matrix(X, X)
    theirs = kernels.iqp_embedding_kernel.gram_matrix(X, X, **pennylane_options)
    np.testing.assert_allclose(ours, np.asarray(theirs), atol=1e-10)


def test_projected_kernel_matches_the_pennylane_kernel():
    ours = kernels.realsv_projected_kernel("iqp", repeats=2).gram_matrix(X, X)
    theirs = kernels.projected_quantum_kernel.gram_matrix(X, X, embedding="IQP")
    np.testing.assert_allclose(ours, np.asarray(theirs), atol=1e-10)


def test_pairwise_matches_gram_matrix():
    k = kernels.realsv_fidelity_kernel("havlicek")
    assert float(k(X[0], X[1])) == pytest.approx(k.gram_matrix(X, X)[0, 1])
    p = kernels.realsv_projected_kernel("iqp", gamma=0.7)
    assert float(p(X[0], X[1])) == pytest.approx(p.gram_matrix(X, X)[0, 1])
    with pytest.raises(ValueError, match="gamma"):
        kernels.realsv_projected_kernel("iqp")(X[0], X[1])


def test_kernels_plug_into_existing_qcml_tools():
    k = kernels.realsv_fidelity_kernel("iqp")
    np.testing.assert_allclose(compute_gram_matrix(X, X, k), k.gram_matrix(X, X))
    y = np.where(X[:, 0] > np.pi, 1, -1)
    assert -1 <= kernel_target_alignment(k.gram_matrix(X, X), y) <= 1
    model = SVCCustom(kernel=k).fit(X, y)
    assert model.predict(X).shape == (8,)


@pytest.mark.parametrize(
    "name",
    [
        "RealSVFidelityKernelClassifier",
        "RealSVProjectedKernelClassifier",
        "RealSVVariationalClassifier",
        "RealSVAlignedKernelClassifier",
        "RealSVKernelPerceptron",
        "RealSVQuantumKitchenSinks",
        "RealSVReuploadingClassifier",
    ],
)
def test_models_are_available_by_name_and_benchmarkable(name, tmp_path):
    from sklearn.base import clone, is_classifier

    from qcml.bench import run_benchmark

    model = getattr(qm, name)()
    assert is_classifier(model)
    clone(model)
    grids = {
        "RealSVFidelityKernelClassifier": {"C": [1.0]},
        "RealSVProjectedKernelClassifier": {"C": [1.0]},
        "RealSVAlignedKernelClassifier": {"C": [1.0]},
        "RealSVKernelPerceptron": {"max_iter": [20]},
        "RealSVQuantumKitchenSinks": {"n_episodes": [10]},
    }
    grid = grids.get(name, {"n_layers": [2]})
    results = run_benchmark(
        {name: (name, grid)},
        ["linearly_separable"],
        seeds=[0],
        n_samples=40,
        cv=2,
        results_path=tmp_path / "r.csv",
    )
    assert (results["error"].fillna("") == "").all(), results["error"].tolist()
    assert results["test_score"].iloc[0] > 0.6
