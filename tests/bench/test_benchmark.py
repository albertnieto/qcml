"""Tests for the end-to-end benchmark runner."""

import time
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import friedmanchisquare
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from qcml.bench.benchmark import (
    compare,
    learning_curve,
    main,
    run_benchmark,
    summarize,
    to_markdown,
)
from qcml.bench.statistics import holm, rank_models


def test_run_benchmark_gives_one_row_per_model_dataset_seed():
    results = run_benchmark(
        {"SVC": ("SVC", {"C": [1, 10]}), "Ridge": (RidgeClassifier(), {})},
        {"lin": ("linearly_separable", {"n_features": 2, "margin": 0.2})},
        seeds=[0, 1, 2],
        n_samples=60,
        cv=2,
    )
    assert len(results) == 6
    assert (results["error"] == "").all()
    assert results["test_score"].between(0, 1).all()
    table = summarize(results)
    assert set(table["model"]) == {"SVC", "Ridge"}
    assert (table["n_runs"] == 3).all()
    assert table["mean"].gt(0.8).all()


def test_run_benchmark_is_reproducible():
    kwargs = {
        "models": {"SVC": ("SVC", {"C": [1, 10]})},
        "datasets": ["linearly_separable"],
        "seeds": [3, 4],
        "n_samples": 50,
        "cv": 2,
    }
    first = run_benchmark(**kwargs)
    second = run_benchmark(**kwargs)
    np.testing.assert_array_equal(first["test_score"], second["test_score"])
    assert first["best_params"].tolist() == second["best_params"].tolist()


def test_a_failing_model_is_reported_not_raised():
    results = run_benchmark(
        {"bad": (RidgeClassifier(), {"alpha": [-1.0]})},
        ["linearly_separable"],
        seeds=[0],
        n_samples=40,
        cv=2,
    )
    assert results["error"].iloc[0] != ""
    table = summarize(results)
    assert table["n_runs"].iloc[0] == 0
    assert table["n_failed"].iloc[0] == 1


def test_unknown_names_raise_value_error():
    with pytest.raises(ValueError, match="Unknown model"):
        run_benchmark(["NoSuchModel"], ["linearly_separable"], seeds=[0])
    with pytest.raises(ValueError, match="Unknown dataset"):
        run_benchmark(["SVC"], ["nope"], seeds=[0])


def test_command_line_writes_the_table(tmp_path, capsys):
    out = tmp_path / "runs.csv"
    code = main(
        [
            "--models", "SVC",
            "--datasets", "linearly_separable",
            "--seeds", "2",
            "--n-samples", "50",
            "--cv", "2",
            "--output", str(out),
        ]
    )  # fmt: skip
    assert code == 0
    assert out.exists()
    assert "±" in capsys.readouterr().out


def _small(**extra):
    kwargs = {
        "models": {"SVC": ("SVC", {"C": [1, 10]}), "Ridge": (RidgeClassifier(), {})},
        "datasets": ["linearly_separable"],
        "seeds": [0, 1, 2, 3],
        "n_samples": 50,
        "cv": 2,
    }
    kwargs.update(extra)
    return run_benchmark(**kwargs)


def test_resume_skips_finished_runs_and_gives_the_same_table(tmp_path):
    path = tmp_path / "runs.csv"
    partial = _small(seeds=[0, 1], results_path=path)
    assert len(partial) == 4
    full = _small(results_path=path)
    assert len(full) == 8
    fresh = _small()
    key = ["model", "dataset", "seed"]
    a = full.sort_values(key).reset_index(drop=True)
    b = fresh.sort_values(key).reset_index(drop=True)
    np.testing.assert_allclose(a["test_score"], b["test_score"])


def test_resume_does_not_rerun(tmp_path, monkeypatch):
    path = tmp_path / "runs.csv"
    _small(results_path=path)

    def boom(*args, **kwargs):
        raise AssertionError("a finished run was repeated")

    monkeypatch.setattr("qcml.bench.benchmark.GridSearchCV", boom)
    assert len(_small(results_path=path)) == 8


def test_own_arrays_and_own_generator_work():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    y = (X[:, 0] > 0).astype(int)  # labels 0/1 are converted to -1/1

    def make(n_samples, random_state):
        r = np.random.default_rng(random_state)
        Z = r.normal(size=(n_samples, 2))
        return Z, (Z[:, 1] > 0).astype(int)

    results = run_benchmark(
        ["SVC"], {"arrays": (X, y), "func": make}, seeds=[0, 1], n_samples=50, cv=2
    )
    assert len(results) == 4
    assert (results["error"] == "").all()
    assert results["test_score"].min() > 0.7


def test_compare_pairs_runs_and_counts_wins():
    from qcml.bench.benchmark import compare

    results = _small(seeds=range(8))
    table = compare(results, "SVC", "Ridge")
    row = table.iloc[0]
    assert row["n_pairs"] == 8
    assert row["wins_a"] + row["wins_b"] + row["ties"] == 8
    wide = results.pivot(index="seed", columns="model", values="test_score")
    assert row["mean_diff"] == pytest.approx((wide["SVC"] - wide["Ridge"]).mean())
    with pytest.raises(ValueError, match="not in the results"):
        compare(results, "SVC", "nope")


def test_compare_p_value_for_a_clear_difference():
    import pandas as pd

    from qcml.bench.benchmark import compare

    rows = []
    for seed in range(8):
        rows.append(("A", "d", seed, 0.9 + 0.001 * seed, ""))
        rows.append(("B", "d", seed, 0.5, ""))
    frame = pd.DataFrame(
        rows, columns=["model", "dataset", "seed", "test_score", "error"]
    )
    out = compare(frame, "A", "B").iloc[0]
    assert out["wins_a"] == 8
    assert out["p_value"] == pytest.approx(2 / 2**8)  # exact smallest p for n = 8


def test_markdown_table_marks_the_best_model():
    from qcml.bench.benchmark import to_markdown

    text = to_markdown(summarize(_small()))
    lines = text.splitlines()
    assert lines[0].startswith("| dataset | SVC | Ridge |")
    assert "**" in lines[2]
    assert "±" in lines[2]


def test_a_seed_whose_data_cannot_be_generated_is_reported_not_raised():
    def sometimes_fails(n_samples, random_state):
        if random_state == 1:
            raise ValueError("cannot make this seed")
        rng = np.random.default_rng(random_state)
        X = rng.normal(size=(n_samples, 2))
        return X, (X[:, 0] > 0).astype(int)

    results = run_benchmark(
        ["SVC"], {"flaky": sometimes_fails}, seeds=[0, 1, 2], n_samples=40, cv=2
    )
    assert len(results) == 3
    failed = results[results["seed"] == 1].iloc[0]
    assert "data generation failed" in failed["error"]
    table = summarize(results)
    assert table["n_runs"].iloc[0] == 2
    assert table["n_failed"].iloc[0] == 1


def test_extra_metrics_are_reported_and_summarised():
    results = _small(metrics=("balanced_accuracy", "f1", "roc_auc"), seeds=[0, 1])
    for name in ("balanced_accuracy", "f1", "roc_auc"):
        column = f"test_{name}"
        assert column in results.columns
        assert results[column].between(0, 1).all()
    table = summarize(results, metric="test_roc_auc")
    assert (table["n_runs"] == 2).all()
    assert table["mean"].gt(0.8).all()


def test_a_metric_the_model_cannot_give_is_nan_not_an_error():
    from sklearn.base import BaseEstimator, ClassifierMixin

    class SignOfFirstFeature(ClassifierMixin, BaseEstimator):
        """Has ``predict`` only: no scores or probabilities for roc_auc."""

        def fit(self, X, y):
            self.classes_ = np.unique(y)
            return self

        def predict(self, X):
            return np.where(np.asarray(X)[:, 0] > 0, 1, -1)

    results = run_benchmark(
        {"sign": (SignOfFirstFeature(), {})},
        ["linearly_separable"],
        seeds=[0],
        n_samples=40,
        cv=2,
        metrics=("roc_auc",),
    )
    assert results["error"].iloc[0] == ""
    assert np.isnan(results["test_roc_auc"].iloc[0])


def test_command_line_prints_extra_metrics(capsys):
    code = main(
        [
            "--models", "SVC",
            "--datasets", "linearly_separable",
            "--seeds", "2",
            "--n-samples", "50",
            "--cv", "2",
            "--metrics", "f1",
        ]
    )  # fmt: skip
    assert code == 0
    assert "f1" in capsys.readouterr().out


def _three_blobs(n_samples, random_state):
    rng = np.random.default_rng(random_state)
    y = np.arange(n_samples) % 3
    centres = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
    return centres[y] + rng.normal(scale=0.2, size=(n_samples, 2)), y


def test_three_classes():
    results = run_benchmark(
        {"SVC": ("SVC", {"C": [1, 10]})},
        {"blobs": _three_blobs},
        seeds=[0],
        n_samples=60,
        cv=2,
        metrics=["f1", "roc_auc"],
    )
    assert results["error"].iloc[0] == ""
    assert results["test_score"].iloc[0] > 0.9
    assert results["test_f1"].iloc[0] > 0.9


def test_one_vs_rest_trains_with_labels_minus_one_and_one():
    from qcml.bench.multiclass import OneVsRest

    seen = []

    class Spy(RidgeClassifier):
        def fit(self, X, y):
            seen.append(sorted(np.unique(y)))
            return super().fit(X, y)

    X, y = _three_blobs(60, 0)
    model = OneVsRest(Spy()).fit(X, y)
    assert seen == [[-1, 1]] * 3
    assert model.score(X, y) > 0.9
    assert model.decision_function(X).shape == (60, 3)


@pytest.mark.slow
def test_a_quantum_kernel_model_with_three_classes():
    results = run_benchmark(
        {"IQP": ("IQPKernelClassifier", {"C": [1, 10]})},
        {"blobs": _three_blobs},
        seeds=[0],
        n_samples=45,
        cv=2,
    )
    assert results["error"].iloc[0] == ""
    assert results["test_score"].iloc[0] > 0.6
    assert set(results["best_params"].iloc[0]) == {"C"}


def test_resume_refuses_changed_settings(tmp_path):
    out = tmp_path / "runs.csv"
    _small(results_path=out, seeds=[0])
    assert (tmp_path / "runs.meta.json").exists()
    _small(results_path=out, seeds=[0, 1])  # more seeds is fine
    with pytest.raises(ValueError, match="n_samples"):
        _small(results_path=out, seeds=[0], n_samples=80)
    with pytest.raises(ValueError, match="Model 'SVC' changed"):
        _small(results_path=out, models={"SVC": ("SVC", {"C": [100]})})


def test_changed_data_arrays_are_refused(tmp_path):
    out = tmp_path / "runs.csv"
    X, y = _three_blobs(30, 0)
    kwargs = {"models": ["SVC"], "seeds": [0], "cv": 2, "results_path": out}
    run_benchmark(datasets={"mine": (X, y)}, **kwargs)
    with pytest.raises(ValueError, match="Dataset 'mine' changed"):
        run_benchmark(datasets={"mine": (X + 1, y)}, **kwargs)


def _waves(n_samples, random_state):
    rng = np.random.default_rng(random_state)
    X = rng.uniform(-2, 2, size=(n_samples, 1))
    return X, np.sin(2 * X[:, 0]) + rng.normal(scale=0.05, size=n_samples)


def test_regression():
    results = run_benchmark(
        ["SVR", "KernelRidge", "DummyRegressor"],
        {"waves": _waves},
        seeds=[0],
        n_samples=80,
        task="regression",
        metrics=["neg_mean_absolute_error"],
    )
    assert (results["error"] == "").all()
    score = results.set_index("model")["test_score"]
    assert score["SVR"] > 0.9
    assert score["KernelRidge"] > 0.9
    assert score["DummyRegressor"] < 0.1
    assert (results["test_neg_mean_absolute_error"] <= 0).all()


def test_regression_refuses_classifiers_and_class_datasets():
    with pytest.raises(ValueError, match="Unknown model"):
        run_benchmark(["SVC"], {"w": _waves}, task="regression")
    with pytest.raises(ValueError, match="not a regressor"):
        run_benchmark({"m": RidgeClassifier()}, {"w": _waves}, task="regression")
    with pytest.raises(ValueError, match="has classes"):
        run_benchmark(["SVR"], ["two_curves"], task="regression")
    with pytest.raises(ValueError, match="is a regressor"):
        run_benchmark({"m": Ridge()}, ["two_curves"])
    with pytest.raises(ValueError, match="task must be"):
        run_benchmark(["SVC"], ["two_curves"], task="ranking")


def test_nested_cross_validation_matches_scikit_learn():
    X, y = _three_blobs(60, 0)
    y = np.where(y == 0, -1, 1)
    grid = {"C": [0.01, 1.0]}
    results = run_benchmark(
        {"SVC": ("SVC", grid)},
        {"mine": (X, y)},
        seeds=[5],
        cv=3,
        outer_cv=4,
        metrics=["f1"],
    )
    expected = cross_val_score(
        GridSearchCV(SVC(random_state=5), grid, cv=3, scoring="accuracy"),
        X,
        y,
        cv=StratifiedKFold(4, shuffle=True, random_state=5),
    )
    assert results["test_score"].iloc[0] == pytest.approx(expected.mean())
    assert len(results["best_params"].iloc[0]) == 4
    assert 0 <= results["test_f1"].iloc[0] <= 1


def test_markdown_marks_the_smallest_value_for_loss_metrics():
    results = run_benchmark(
        {
            "good": (GaussianNB(), {"var_smoothing": [1e-9]}),
            "bad": (GaussianNB(), {"var_smoothing": [100.0]}),
        },
        ["linearly_separable"],
        seeds=[0],
        n_samples=60,
        cv=2,
        metrics=["log_loss"],
    )
    table = summarize(results, metric="test_log_loss")
    best = table.loc[table["mean"].idxmin(), "mean"]
    assert f"**{best:.3f}" in to_markdown(table)


def _fake_results(scores):
    """``scores[model]`` is one score per dataset."""
    rows = [
        {"model": m, "dataset": f"d{i}", "seed": 0, "test_score": s, "error": ""}
        for m, values in scores.items()
        for i, s in enumerate(values)
    ]
    return pd.DataFrame(rows)


@pytest.mark.parametrize(("k", "q"), [(3, 2.343), (5, 2.728), (10, 3.164)])
def test_critical_difference_matches_demsar_table(k, q):
    rng = np.random.default_rng(0)
    results = _fake_results({f"m{i}": rng.random(12) for i in range(k)})
    ranking = rank_models(results)
    expected = q * np.sqrt(k * (k + 1) / (6 * 12))
    assert ranking.critical_difference == pytest.approx(expected, abs=2e-3)


def test_rank_models():
    base = np.linspace(0.5, 0.7, 12)
    results = _fake_results({"low": base, "high": base + 0.2, "mid": base + 0.1})
    ranking = rank_models(results)
    assert ranking.ranks.to_dict() == {"high": 1.0, "mid": 2.0, "low": 3.0}
    assert list(ranking.ranks.index) == ["high", "mid", "low"]
    assert ranking.friedman_p == pytest.approx(
        friedmanchisquare(base, base + 1, base + 2).pvalue
    )
    assert ranking.nemenyi_p.loc["high", "low"] < 0.001
    assert ranking.nemenyi_p.loc["high", "high"] == pytest.approx(1.0)
    # a metric where lower is better turns the order around
    loss = results.rename(columns={"test_score": "test_log_loss"})
    assert list(rank_models(loss, metric="test_log_loss").ranks.index)[0] == "low"
    assert rank_models(_fake_results(dict.fromkeys("abc", base))).friedman_p == 1.0
    with pytest.raises(ValueError, match="at least 3 models"):
        rank_models(_fake_results({"a": base, "b": base}))


def test_rank_models_leaves_out_unfinished_datasets():
    base = np.linspace(0.5, 0.7, 4)
    results = _fake_results({"a": base, "b": base + 0.1, "c": base + 0.2})
    results.loc[0, ["test_score", "error"]] = [np.nan, "boom"]
    assert rank_models(results).n_datasets == 3


def test_holm():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    np.testing.assert_allclose(holm([0.6, np.nan, 0.7]), [1.0, np.nan, 1.0])


def test_budget_limits_the_settings_tried():
    kwargs = {
        "models": {
            "many": ("SVC", {"C": [0.1, 1, 10], "gamma": [0.1, 1]}),
            "one": ("SVC", {"C": [1]}),
        },
        "datasets": ["two_curves"],
        "seeds": [0, 1],
        "n_samples": 60,
        "cv": 2,
    }
    full = run_benchmark(**kwargs)
    limited = run_benchmark(**kwargs, budget=2)
    again = run_benchmark(**kwargs, budget=2)
    assert full.groupby("model")["n_settings"].max().to_dict() == {"many": 6, "one": 1}
    assert limited.groupby("model")["n_settings"].max().to_dict() == {
        "many": 2,
        "one": 1,
    }
    assert limited["best_params"].tolist() == again["best_params"].tolist()
    assert set(summarize(limited)["n_settings"]) == {1, 2}
    with pytest.raises(ValueError, match="budget"):
        run_benchmark(**kwargs, budget=0)


def _stretched(n_samples, random_state):
    """Two features with very different sizes; only the small one matters."""
    rng = np.random.default_rng(random_state)
    X = rng.normal(size=(n_samples, 2)) * [1.0, 1000.0]
    return X, (X[:, 0] > 0).astype(int)


def test_feature_scaling_is_chosen_like_a_setting():
    kwargs = {
        "models": {"SVC": ("SVC", {"C": [10], "gamma": [0.5]})},
        "datasets": {"stretched": _stretched},
        "seeds": [0],
        "n_samples": 120,
        "cv": 3,
    }
    plain = run_benchmark(**kwargs)
    scaled = run_benchmark(**kwargs, feature_scaling=["none", "standard"])
    assert scaled["n_settings"].iloc[0] == 2
    assert scaled["best_params"].iloc[0] == {
        "C": 10,
        "feature_scaling": "standard",
        "gamma": 0.5,
    }
    assert scaled["test_score"].iloc[0] > plain["test_score"].iloc[0] + 0.2
    with pytest.raises(ValueError, match="Unknown feature_scaling"):
        run_benchmark(**kwargs, feature_scaling="nope")


def test_scaler_sees_training_data_only():
    seen = []

    class Spy(StandardScaler):
        def fit(self, X, y=None):
            seen.append(len(X))
            return super().fit(X, y)

    run_benchmark(
        {"SVC": ("SVC", {"C": [1]})},
        ["linearly_separable"],
        seeds=[0],
        n_samples=80,
        cv=3,
        feature_scaling=[Spy()],
    )
    assert max(seen) == 60  # the training part, never all 80


def test_parallel_runs_give_the_same_table(tmp_path):
    serial = _small()
    parallel = _small(n_workers=2, results_path=tmp_path / "runs.csv")
    columns = ["model", "dataset", "seed", "test_score", "cv_score"]
    pd.testing.assert_frame_equal(serial[columns], parallel[columns])
    assert not list(tmp_path.glob("*.tmp"))


class _Sleeps(RidgeClassifier):
    def fit(self, X, y, sample_weight=None):
        time.sleep(60)
        return super().fit(X, y)


def test_a_slow_run_is_stopped_and_tried_again(tmp_path):
    out = tmp_path / "runs.csv"
    models = {"slow": (_Sleeps(), {}), "SVC": ("SVC", {"C": [1]})}
    kwargs = {"datasets": ["linearly_separable"], "seeds": [0], "cv": 2}
    started = time.monotonic()
    results = run_benchmark(models, results_path=out, time_limit=3, **kwargs)
    assert time.monotonic() - started < 50
    errors = results.set_index("model")["error"]
    assert "time limit" in errors["slow"]
    assert errors["SVC"] == ""
    again = run_benchmark(models, results_path=out, time_limit=3, **kwargs)
    assert len(again) == 2  # the failed run was repeated, not added twice


def test_learning_curve(tmp_path):
    results = learning_curve(
        {"SVC": ("SVC", {"C": [10]}), "Ridge": (RidgeClassifier(), {})},
        ["two_curves"],
        [10, 40],
        seeds=[0, 1],
        n_samples=80,
        cv=2,
        results_path=tmp_path / "runs.csv",
    )
    assert results.groupby("n_train").size().to_dict() == {10: 4, 40: 4}
    assert (tmp_path / "runs.n10.csv").exists()
    assert (tmp_path / "runs.n40.meta.json").exists()
    table = summarize(results)
    assert len(table) == 4
    text = to_markdown(table)
    assert text.splitlines()[0] == "| dataset | n_train | SVC | Ridge |"
    assert len(text.splitlines()) == 4
    with pytest.raises(ValueError, match="several training sizes"):
        compare(results, "SVC", "Ridge")
    compare(results[results["n_train"] == 40], "SVC", "Ridge")


def test_training_sets_are_nested_and_keep_both_classes():
    from qcml.bench.benchmark import _splits

    y = np.repeat([-1, 1], [30, 70])
    X = np.zeros((100, 1))
    small, large, full = (
        _splits(X, y, "classification", 3, 0.25, None, n)[0] for n in (10, 40, None)
    )
    assert set(small[0]) <= set(large[0]) <= set(full[0])
    np.testing.assert_array_equal(small[1], full[1])  # same test part
    assert np.sum(y[small[0]] == -1) == 3
    with pytest.raises(ValueError, match="only 75"):
        _splits(X, y, "classification", 3, 0.25, None, 76)


def test_classical_baselines_can_be_named():
    """Strong classical opponents run by name, without warnings from old options."""
    from qcml.bench.benchmark import CLASSICAL_BASELINES

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        results = run_benchmark(
            list(CLASSICAL_BASELINES), ["two_curves"], seeds=[0], n_samples=60
        )
    assert list(results["model"]) == list(CLASSICAL_BASELINES)
    assert results["error"].isna().all() or (results["error"] == "").all()
    # two_curves is not linear, so logistic regression stays low
    assert results["test_score"].max() > 0.7


def _paired_scores(differences):
    """Results where model A scores 0.8 plus the difference and B scores 0.8."""
    import pandas as pd

    rows = []
    for seed, d in enumerate(differences):
        rows += [("A", "d", seed, 0.8 + d, ""), ("B", "d", seed, 0.8, "")]
    return pd.DataFrame(
        rows, columns=["model", "dataset", "seed", "test_score", "error"]
    )


def test_compare_shows_that_two_models_are_equal_within_a_margin():
    from scipy import stats

    from qcml.bench.benchmark import compare

    d = np.array([0.01, -0.01, 0.0, 0.02, -0.01, 0.0, 0.01, -0.02])
    frame = _paired_scores(d)
    assert "p_equivalent" not in compare(frame, "A", "B")
    out = compare(frame, "A", "B", margin=0.03).iloc[0]
    # two one-sided t-tests, from SciPy
    above = stats.ttest_1samp(d, -0.03, alternative="greater").pvalue
    below = stats.ttest_1samp(d, 0.03, alternative="less").pvalue
    assert out["p_equivalent"] == pytest.approx(max(above, below))
    assert out["p_equivalent"] < 0.05
    assert compare(frame, "A", "B", margin=0.005).iloc[0]["p_equivalent"] > 0.05
    # no spread at all: the answer is certain
    same = _paired_scores([0.0] * 5)
    assert compare(same, "A", "B", margin=0.01).iloc[0]["p_equivalent"] == 0.0
    far = _paired_scores([0.5] * 5)
    assert compare(far, "A", "B", margin=0.01).iloc[0]["p_equivalent"] == 1.0
    with pytest.raises(ValueError, match="margin"):
        compare(frame, "A", "B", margin=0.0)


def test_compare_corrects_for_splits_of_the_same_samples():
    from scipy import stats

    from qcml.bench.benchmark import compare

    d = np.array([0.03, 0.01, 0.02, 0.04, 0.0, 0.02, 0.03, 0.01])
    frame = _paired_scores(d)
    out = compare(frame, "A", "B", resampled=0.25).iloc[0]
    # Nadeau and Bengio (2003): variance times 1/n + n_test/n_train
    t = d.mean() / np.sqrt((1 / 8 + 1 / 3) * d.var(ddof=1))
    assert out["p_value"] == pytest.approx(2 * stats.t.sf(t, 7))
    assert out["p_value"] > stats.ttest_1samp(d, 0).pvalue
    with pytest.raises(ValueError, match="resampled"):
        compare(frame, "A", "B", resampled=1.0)


def test_the_resampled_test_keeps_its_error_rate():
    """Two equally good models on splits of one small sample: few false alarms."""
    from qcml.bench.benchmark import compare

    rng = np.random.default_rng(0)
    alarms = {None: 0, 0.25: 0}
    for _ in range(200):
        # which samples each model gets right, fixed for the whole data set
        right = rng.random((2, 150)) < 0.8
        parts = [rng.permutation(150)[:38] for _ in range(20)]
        frame = _paired_scores([right[0, p].mean() - right[1, p].mean() for p in parts])
        for resampled in alarms:
            p = compare(frame, "A", "B", resampled=resampled).iloc[0]["p_value"]
            alarms[resampled] += p < 0.05
    assert alarms[None] > 60  # the ordinary test is wrong far too often
    assert alarms[0.25] < 30
