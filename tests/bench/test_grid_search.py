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

# test_grid_search.py

import logging
from functools import partial

import numpy as np
import pytest
from sklearn.datasets import make_circles, make_classification
from sklearn.svm import SVC

from qcml.bench.grid_search import GridSearch


def dummy_transformation(X_train, X_val, y_train, y_val, factor=1):
    X_train_transformed = X_train * factor
    X_val_transformed = X_val * factor
    return X_train_transformed, X_val_transformed, y_train, y_val


@pytest.fixture
def data():
    X, y = make_classification(n_samples=150, n_features=20, random_state=42)
    X_train, X_val = X[:100], X[100:]
    y_train, y_val = y[:100], y[100:]
    return X_train, y_train, X_val, y_val


def test_run_without_datasets(data, tmp_path):
    X_train, y_train, X_val, y_val = data
    classifiers = [SVC]
    param_grid = {"C": [1.0], "kernel": ["linear"]}
    grid_search = GridSearch(
        classifiers=classifiers,
        param_grid=param_grid,
        experiment_name="test_experiment",
        results_path=str(tmp_path),
    )
    results = grid_search.run(
        X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val
    )
    assert isinstance(results, list)
    assert len(results) == 1  # One classifier
    assert len(grid_search.results) == 1  # One combination
    assert "accuracy" in grid_search.results[0]


def test_run_with_transformations(data, tmp_path):
    X_train, y_train, X_val, y_val = data
    classifiers = [SVC]
    param_grid = {"C": [1.0], "kernel": ["linear"]}
    transformations = [dummy_transformation]
    transformation_params = [{"factor": [0.8, 1.0]}]
    grid_search = GridSearch(
        classifiers=classifiers,
        param_grid=param_grid,
        transformations=transformations,
        transformation_params=transformation_params,
        experiment_name="test_experiment",
        results_path=str(tmp_path),
    )
    results = grid_search.run(
        X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val
    )
    assert isinstance(results, list)
    assert len(results) == 1  # One classifier
    expected_combinations = 2  # 1 param combination * 2 transformations
    assert len(grid_search.results) == expected_combinations


def test_run_with_return_best(data, tmp_path):
    X_train, y_train, X_val, y_val = data
    classifiers = [SVC]
    param_grid = {"C": [0.1, 1.0], "kernel": ["linear", "rbf"]}
    grid_search = GridSearch(
        classifiers=classifiers,
        param_grid=param_grid,
        experiment_name="test_experiment",
        results_path=str(tmp_path),
    )
    best_model, best_params, best_score = grid_search.run(
        X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val, return_best=True
    )
    assert best_model is not None
    assert best_params is not None
    assert isinstance(best_score, float)


def test_run_invalid_classifier(data, caplog, tmp_path):
    X_train, y_train, X_val, y_val = data
    classifiers = [None]  # Invalid classifier
    param_grid = {"C": [1.0]}
    grid_search = GridSearch(
        classifiers=classifiers,
        param_grid=param_grid,
        experiment_name="test_experiment",
        results_path=str(tmp_path),
        error_stop=False,  # To prevent the test from stopping
    )
    with caplog.at_level(logging.ERROR):
        grid_search.run(X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val)
    # Assert that an error was logged
    assert any("Error with parameters" in message for message in caplog.messages)
    # Assert that results are empty
    assert len(grid_search.results) == 0


def test_run_with_datasets(monkeypatch, tmp_path):
    classifiers = [SVC]
    param_grid = {"C": [1.0], "kernel": ["linear"]}
    datasets = [{"name": "synthetic_dataset", "parameters": {}}]

    # Mock the get_dataset function
    def mock_get_dataset(dataset_name, parameters):
        X, y = make_classification(n_samples=150, n_features=20, random_state=42)
        return X, y

    # Replace get_dataset with the mock function in qcml.bench.grid_search
    monkeypatch.setattr("qcml.bench.grid_search.get_dataset", mock_get_dataset)

    grid_search_instance = GridSearch(
        classifiers=classifiers,
        param_grid=param_grid,
        experiment_name="test_experiment",
        results_path=str(tmp_path),
        split_ratio="80/20",  # Provide split_ratio to avoid ValueError
    )
    results = grid_search_instance.run(datasets=datasets)
    assert isinstance(results, list)
    assert len(results) == 1  # One classifier


def test_return_best_considers_every_classifier(data, tmp_path):
    """The best model must be chosen across all classifiers, not just the last."""
    from sklearn.dummy import DummyClassifier

    X_train, y_train, X_val, y_val = data
    grid_search = GridSearch(
        classifiers=[SVC, DummyClassifier],
        combinations=[({},)],
        results_path=str(tmp_path),
        experiment_name="best_of_two",
    )
    name, _, score = grid_search.run(
        X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val, return_best=True
    )
    assert name == "SVC"
    assert score > 0.8


def test_each_dataset_gets_its_own_result_file(tmp_path, monkeypatch):
    from sklearn.datasets import make_classification

    import qcml.bench.grid_search as gs_module

    def fake_get_dataset(dataset_name, parameters=None):
        X, y = make_classification(n_samples=60, n_features=4, random_state=0)
        return X, y

    monkeypatch.setattr(gs_module, "get_dataset", fake_get_dataset)
    grid_search = GridSearch(
        classifiers=[SVC],
        param_grid={"C": [1.0]},
        results_path=str(tmp_path),
    )
    grid_search.run(datasets=[{"name": "first"}, {"name": "second"}])
    written = sorted(p.name for p in tmp_path.glob("*.csv"))
    assert written == ["SVC-first_best-hypa.csv", "SVC-second_best-hypa.csv"]


def test_whole_dataset_is_split_by_default(tmp_path):
    from sklearn.datasets import make_classification

    X, y = make_classification(n_samples=50, n_features=4, random_state=0)
    grid_search = GridSearch(
        classifiers=[SVC], param_grid={"C": [1.0]}, results_path=str(tmp_path)
    )
    results = grid_search.run(X=X, y=y)
    assert len(results[0]) == 1


# --- cross-validation, per-classifier grids, in-memory datasets, resuming -------


class _SpyClassifier:
    """Majority-class classifier that records the size of every predict call."""

    predict_sizes: list[int] = []

    def __init__(self, C=1.0):
        self.C = C

    def fit(self, X, y):
        values, counts = np.unique(y, return_counts=True)
        self.label_ = values[np.argmax(counts)]
        return self

    def predict(self, X):
        _SpyClassifier.predict_sizes.append(len(X))
        return np.full(len(X), self.label_)


def test_cv_never_uses_the_held_out_data_for_selection(tmp_path):
    X, y = make_classification(n_samples=97, n_features=4, random_state=0)
    X_train, y_train, X_val, y_val = X[:90], y[:90], X[90:], y[90:]
    _SpyClassifier.predict_sizes = []
    search = GridSearch(
        [_SpyClassifier], {"C": [1.0, 2.0]}, cv=3, results_path=str(tmp_path)
    )
    search.run(X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val)
    # 2 combinations x 3 folds of 30 points, then one final score on the 7 held out
    assert sorted(_SpyClassifier.predict_sizes) == [7] + [30] * 6
    assert "test_accuracy" in search.summary_[0]


def test_cv_results_have_fold_statistics_and_a_refit_best_model(tmp_path):
    X, y = make_classification(n_samples=100, n_features=4, random_state=0)
    search = GridSearch(
        [SVC], {"C": [0.1, 1.0]}, cv=4, results_path=str(tmp_path), random_state=0
    )
    best_model, best_params, best_score = search._process_dataset(
        SVC, None, None, None, None, None, True, X, y
    )
    row = search.results[0]
    assert {"accuracy", "accuracy_std", "f1_score_std", "fold_accuracies"} <= set(row)
    assert len(row["fold_accuracies"]) == 4
    assert best_model.shape_fit_[0] == 80  # refit on the whole training split
    assert 0 <= search.summary_[-1]["test_accuracy"] <= 1
    assert best_params in ({"C": 0.1}, {"C": 1.0})


def test_one_grid_per_classifier(tmp_path):
    from sklearn.dummy import DummyClassifier

    X, y = make_classification(n_samples=60, n_features=4, random_state=0)
    search = GridSearch(
        [SVC, DummyClassifier],
        {SVC: {"C": [0.1, 1.0, 10.0]}, "DummyClassifier": {"strategy": ["prior"]}},
        results_path=str(tmp_path),
    )
    results = search.run(X=X, y=y)
    assert [len(r) for r in results] == [3, 1]


def test_per_classifier_grid_may_name_more_classifiers_than_used(tmp_path):
    from sklearn.dummy import DummyClassifier

    X, y = make_classification(n_samples=60, n_features=4, random_state=0)
    search = GridSearch(
        [SVC],
        {SVC: {"C": [0.1, 1.0]}, DummyClassifier: {"strategy": ["prior"]}},
        results_path=str(tmp_path),
    )
    assert [len(r) for r in search.run(X=X, y=y)] == [2]


def test_datasets_can_be_given_in_memory(tmp_path):
    X, y = make_classification(n_samples=60, n_features=4, random_state=0)
    search = GridSearch([SVC], {"C": [1.0]}, results_path=str(tmp_path))
    search.run(datasets=[{"name": "toy", "X": X, "y": y}])
    assert (tmp_path / "SVC-toy_best-hypa.csv").exists()


def test_existing_results_are_skipped_with_an_explicit_experiment_name(
    tmp_path, monkeypatch
):
    import qcml.bench.grid_search as gs_module

    monkeypatch.setattr(
        gs_module,
        "get_dataset",
        lambda dataset_name, parameters=None: make_classification(
            n_samples=60, n_features=4, random_state=0
        ),
    )
    datasets = [{"name": "toy"}]
    search = GridSearch(
        [SVC], {"C": [1.0]}, results_path=str(tmp_path), experiment_name="exp"
    )
    assert len(search.run(datasets=datasets)[0]) == 1
    assert search.run(datasets=datasets) == [[]]  # resumed: nothing to do


def test_dataset_parameters_are_passed_to_get_dataset_as_values(tmp_path, monkeypatch):
    import qcml.bench.grid_search as gs_module

    seen = {}

    def fake_get_dataset(dataset_name, parameters=None):
        seen["parameters"] = parameters
        return make_classification(n_samples=40, n_features=4, random_state=0)

    monkeypatch.setattr(gs_module, "get_dataset", fake_get_dataset)
    search = GridSearch([SVC], {"C": [1.0]}, results_path=str(tmp_path))
    search.run(datasets=[{"name": "curves", "parameters": {"d": 2, "offset": 0.1}}])
    assert seen["parameters"] == ["2", "0.1"]
    assert (tmp_path / "SVC-curves_2_0.1_best-hypa.csv").exists()


def test_parallel_and_sequential_runs_agree(tmp_path):
    X, y = make_classification(n_samples=60, n_features=4, random_state=0)
    grid = {"C": [0.1, 1.0, 10.0]}
    seq = GridSearch([SVC], grid, cv=3, results_path=str(tmp_path / "a")).run(X=X, y=y)
    par = GridSearch([SVC], grid, cv=3, n_jobs=2, results_path=str(tmp_path / "b")).run(
        X=X, y=y
    )
    assert [r["accuracy"] for r in seq[0]] == [r["accuracy"] for r in par[0]]


def test_invalid_cv_is_rejected():
    with pytest.raises(ValueError, match="cv must be"):
        GridSearch([SVC], {"C": [1.0]}, cv=1)


def test_summary_has_columns_for_extra_metrics(tmp_path):
    X, y = make_classification(n_samples=100, n_features=4, random_state=0)
    search = GridSearch(
        [SVC],
        {"C": [0.1, 1.0]},
        results_path=str(tmp_path),
        cv=2,
        metrics=("balanced_accuracy", "roc_auc"),
        experiment_name="metrics",
    )
    search.run(X=X, y=y)
    row = search.summary_[0]
    assert 0 <= row["test_balanced_accuracy"] <= 1
    assert "test_roc_auc" in row
    assert "test_accuracy" in row


def test_two_classifiers_with_the_same_name_both_run(tmp_path):
    X, y = make_circles(n_samples=100, noise=0.05, factor=0.4, random_state=0)
    data = [{"name": "circles", "X": X, "y": y}]
    linear, rbf = partial(SVC, kernel="linear"), partial(SVC, kernel="rbf")
    search = GridSearch([linear, rbf], {"C": [1.0]}, results_path=str(tmp_path))
    assert [len(r) for r in search.run(datasets=data)] == [1, 1]
    assert len(list(tmp_path.glob("*.csv"))) == 2
    # a later search into the same folder does not take over the other's result
    again = GridSearch([rbf], {"C": [1.0]}, results_path=str(tmp_path))
    assert [len(r) for r in again.run(datasets=data)] == [1]
