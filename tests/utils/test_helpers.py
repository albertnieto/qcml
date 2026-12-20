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


"""Tests for the small helpers in ``qcml.utils`` and the benchmark scripts."""

from __future__ import annotations

import subprocess
import sys

import jax.numpy as jnp
import numpy as np
import pytest
from sklearn.preprocessing import MinMaxScaler

from qcml.utils import algebra, states
from qcml.utils.dimensional import pca_transform_to_bloch_sphere
from qcml.utils.hyperparam_search import csv_to_dict
from qcml.utils.jax import min_max_scale
from qcml.utils.storage import to_plain


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_product_states_work_for_any_number_of_qubits(n):
    zero = states.zero_state_array(n)
    assert zero.shape == (2**n,)
    assert zero[0] == 1
    assert states.one_state_array(n)[-1] == 1  # |11...1> is the last basis state
    for make in (
        states.plus_state_array,
        states.minus_state_array,
        states.i_plus_state_array,
        states.i_minus_state_array,
    ):
        assert np.isclose(np.linalg.norm(make(n)), 1.0)
    np.testing.assert_allclose(states.plus_state_array(n), 2 ** (-n / 2))


def test_product_states_need_at_least_one_qubit():
    with pytest.raises(ValueError, match="at least 1"):
        states.zero_state_array(0)


def test_matrix_checks():
    hadamard = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    assert algebra.is_matrix_unitary(hadamard)
    assert algebra.is_matrix_hermitian(hadamard)
    assert algebra.is_matrix_normal(hadamard)
    assert not algebra.is_matrix_hermitian(np.array([[0, 1], [0, 0]]))


def test_a_singular_matrix_is_not_unitary_and_does_not_raise():
    assert algebra.is_matrix_unitary(np.zeros((2, 2))) is False


def test_matrix_checks_reject_non_square_input():
    with pytest.raises(ValueError, match="square"):
        algebra.is_matrix_unitary(np.ones((2, 3)))


def test_bloch_sphere_transform_gives_valid_angles_and_no_nan_for_zero_rows():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(30, 4))
    angles = pca_transform_to_bloch_sphere(data)
    assert angles.shape == (30, 2)
    assert np.all((angles[:, 0] >= 0) & (angles[:, 0] <= np.pi))
    assert np.all((angles[:, 1] >= 0) & (angles[:, 1] <= 2 * np.pi))
    assert not np.isnan(pca_transform_to_bloch_sphere(np.zeros((5, 4)))).any()


def test_min_max_scale_matches_scikit_learn_and_handles_constant_columns():
    X = np.array([[0.0, 5.0, 1.0], [2.0, 5.0, 3.0], [4.0, 5.0, 2.0]])
    ours = np.asarray(min_max_scale(jnp.asarray(X), (-1.0, 1.0)))
    assert not np.isnan(ours).any()
    np.testing.assert_allclose(ours, MinMaxScaler((-1, 1)).fit_transform(X), atol=1e-6)


def test_csv_to_dict_reads_numbers_booleans_tuples_and_strings(tmp_path):
    path = tmp_path / "best.csv"
    path.write_text(
        "hyperparameter,best_value\n"
        'C,10.0\nrepeats,2\ngamma,1e-05\nshrinking,True\nkernel,rbf\nsizes,"(8, 8)"\n'
    )
    assert csv_to_dict(path) == {
        "C": 10.0,
        "repeats": 2,
        "gamma": 1e-05,
        "shrinking": True,
        "kernel": "rbf",
        "sizes": (8, 8),
    }


def test_to_plain_makes_results_printable_and_parseable():
    import ast

    from qcml.kernels import rbf_kernel

    value = {
        "kernel_func": rbf_kernel,
        "n_centers": np.int64(5),
        "gamma": np.float64(0.5),
        "grid": np.array([1, 2]),
    }
    plain = to_plain(value)
    assert plain == {
        "kernel_func": "rbf_kernel",
        "n_centers": 5,
        "gamma": 0.5,
        "grid": [1, 2],
    }
    assert ast.literal_eval(str(plain)) == plain


def test_grid_search_results_can_be_analysed(tmp_path):
    from sklearn.datasets import make_classification
    from sklearn.linear_model import RidgeClassifier

    from qcml.bench import GridSearch
    from qcml.kernels import linear_kernel, rbf_kernel
    from qcml.utils.analysis.grid_search import GridSearchAnalysis
    from qcml.utils.kernel import kernel_transform

    X, y = make_classification(60, 4, random_state=0)
    search = GridSearch(
        [RidgeClassifier],
        {"alpha": [1.0]},
        transformations=[kernel_transform],
        transformation_params=[
            {"kernel_func": [rbf_kernel, linear_kernel], "n_centers": [5]}
        ],
        results_path=str(tmp_path),
        experiment_name="exp",
    )
    search.run(X=X, y=y)
    analysis = GridSearchAnalysis(tmp_path / "RidgeClassifier-exp_best-hypa.csv")
    assert set(analysis.df["kernel_func"]) == {"rbf_kernel", "linear_kernel"}
    assert analysis.df["params"].iloc[0] == {"alpha": 1.0}


@pytest.mark.parametrize(
    "module",
    [
        "qcml.scripts.qml_benchmarking.model_scoring",
        "qcml.scripts.qml_benchmarking.run_hyperparameter_search",
        "qcml.scripts.qml_benchmarking.score_with_best_hyperparameters",
    ],
)
def test_benchmark_scripts_have_no_side_effects_when_imported(module):
    code = (
        "import logging\n"
        "import numpy as np\n"
        "import jax, pennylane, sklearn.model_selection\n"  # these touch NumPy state
        "level = logging.getLogger().level\n"
        "state = np.random.get_state()[1].copy()\n"
        f"import {module}\n"
        "assert logging.getLogger().level == level, 'changed the root logger'\n"
        "assert (np.random.get_state()[1] == state).all(), 'seeded numpy'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr[-1500:]


def test_model_scoring_finds_and_scores_the_best_hyperparameters(tmp_path):
    from sklearn.datasets import make_classification

    from qcml.scripts.qml_benchmarking.model_scoring import ModelScoring

    X, y = make_classification(60, 4, random_state=0)
    y = 2 * y - 1
    scoring = ModelScoring(
        "SVC",
        results_path=str(tmp_path),
        hyperparameter_scoring=["accuracy"],
        plot_loss=False,
        n_jobs=1,
    )
    scoring.find_optimal_hyperparameters(X[:45], y[:45], experiment_name="exp")
    scoring.score(X[:45], X[45:], y[:45], y[45:])  # reuses the experiment name
    written = sorted(p.name for p in (tmp_path / "results").glob("*.csv"))
    assert written == [
        "SVC_exp_GridSearchCV-best-hyperparameters.csv",
        "SVC_exp_GridSearchCV-best-hyperparams-results.csv",
        "SVC_exp_GridSearchCV.csv",
    ]
    with pytest.raises(FileNotFoundError, match="find_optimal_hyperparameters"):
        scoring.score(X[:45], X[45:], y[:45], y[45:], experiment_name="other")


def test_bloch_vector_has_the_right_signs():
    from qcml.utils.visualization.bloch import (
        angle_embedding_vectors,
        compute_bloch_vector,
    )

    s = 1 / np.sqrt(2)
    np.testing.assert_allclose(compute_bloch_vector([s, s]), [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(compute_bloch_vector([s, 1j * s]), [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(compute_bloch_vector([1, 0]), [0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(compute_bloch_vector([0, 1]), [0, 0, -1], atol=1e-12)
    # Ry(pi/2)|0> = |+>
    np.testing.assert_allclose(
        angle_embedding_vectors([np.pi / 2]), [[1, 0, 0]], atol=1e-9
    )


def test_importing_the_bloch_module_draws_nothing():
    plt = pytest.importorskip("matplotlib.pyplot")

    import qcml.utils.visualization.bloch  # noqa: F401

    assert plt.get_fignums() == []


def test_plot_2d_dataset_uses_both_csv_files(tmp_path, monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")
    pytest.importorskip("seaborn")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from qcml.utils.visualization.dataset import plot_2d_dataset

    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    np.savetxt(train, [[0.0, 0.0, 0], [1.0, 1.0, 1]], delimiter=",")
    np.savetxt(test, [[5.0, 5.0, 0], [6.0, 6.0, 1]], delimiter=",")
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    plot_2d_dataset(train, test)
    offsets = plt.gcf().axes[0].collections[0].get_offsets()
    assert len(offsets) == 4
    assert offsets[:, 0].max() == 6.0
    plt.close("all")


def test_circle_notation_default_omit_line_works(monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from qcml.visualization.circle_notation import CircleNotation

    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    CircleNotation(
        label=["0", "1"],
        inner_color=["b", "b"],
        outer_color=["k", "k"],
        angle=[0.0, 1.0],
        x_offset=[0, 3],
        y_offset=[0, 0],
        len_outer_circle=[1, 1],
        len_inner_circle=[0.5, 0.3],
    ).draw_all()
    plt.close("all")


def test_hyperparameter_settings_only_name_real_models_and_parameters():
    import qcml.models as qm
    from qcml.bench.qml_benchmarking.hyperparameter_settings import (
        hyper_parameter_settings,
    )

    for name, grid in hyper_parameter_settings.items():
        assert hasattr(qm, name), f"{name} is not in qcml.models"
        params = set(getattr(qm, name)().get_params())
        unknown = set(grid) - params
        assert not unknown, f"{name} has no parameters {sorted(unknown)}"


def test_analysis_and_bloch_helpers_work_without_matplotlib():
    code = (
        "import sys\n"
        "for m in ('matplotlib', 'matplotlib.pyplot', 'seaborn', 'qutip'):\n"
        "    sys.modules[m] = None\n"
        "import qcml.utils.analysis.grid_search\n"
        "from qcml.utils.visualization.bloch import compute_bloch_vector\n"
        "assert compute_bloch_vector([1, 0]) == [0.0, 0.0, 1.0]\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr[-1500:]
