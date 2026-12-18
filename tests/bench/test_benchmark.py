"""Tests for the end-to-end benchmark runner."""

import numpy as np
import pytest
from sklearn.linear_model import RidgeClassifier

from qcml.bench.benchmark import main, run_benchmark, summarize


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
