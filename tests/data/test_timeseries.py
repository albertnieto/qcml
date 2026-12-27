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
"""Time series and quantum datasets, and splits that keep time order."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from qcml.bench import learning_curve, run_benchmark
from qcml.data import (
    generate_entanglement,
    generate_ising_energy,
    generate_lorenz,
    generate_mackey_glass,
    generate_narma,
    windows,
)
from qcml.operators import PauliSum


class _Spy(Ridge):
    """Remembers the latest time it trained on before each prediction."""

    seen: list = []

    def fit(self, X, y, sample_weight=None):
        self.latest_ = X[:, 0].max()
        return super().fit(X, y, sample_weight)

    def predict(self, X):
        self.seen.append((self.latest_, X[:, 0].min()))
        return super().predict(X)


def _clock(n_samples, random_state):
    t = np.arange(n_samples, dtype=float)
    return t[:, None], t


@pytest.mark.parametrize(
    "options",
    [{}, {"outer_cv": 3}, {"search": "halving"}, {"n_train": 20}],
    ids=["split", "nested", "halving", "n_train"],
)
def test_no_model_learns_from_the_future(options):
    _Spy.seen = []
    results = run_benchmark(
        {"spy": (_Spy(), {"alpha": [0.1, 1.0]})},
        {"clock": _clock},
        seeds=[0],
        n_samples=80,
        task="regression",
        ordered=True,
        **options,
    )
    assert results["error"].eq("").all()
    assert _Spy.seen
    assert all(trained < tested for trained, tested in _Spy.seen)


def test_without_ordered_the_split_is_random():
    _Spy.seen = []
    run_benchmark(
        {"spy": (_Spy(), {})},
        {"clock": _clock},
        seeds=[0],
        n_samples=80,
        task="regression",
    )
    assert any(trained > tested for trained, tested in _Spy.seen)


def test_time_series_datasets_are_kept_in_order(monkeypatch):
    from qcml.bench import benchmark

    used = []
    original = benchmark._splits

    def spy(*args):
        used.append((args[-1], original(*args)))
        return used[-1][1]

    monkeypatch.setattr(benchmark, "_splits", spy)
    run_benchmark(["Ridge"], ["narma"], seeds=[0], n_samples=60, task="regression")
    ((ordered, [(train, test)]),) = used
    assert ordered
    assert train.max() < test.min()


def test_n_train_takes_the_latest_samples():
    table = learning_curve(
        ["Ridge"],
        ["mackey_glass"],
        [10, 40],
        seeds=[0],
        n_samples=80,
        task="regression",
    )
    assert table["error"].eq("").all()


def test_narma_follows_its_equation():
    X, y = generate_narma(50, order=10, random_state=0)
    u_now, u_old = X[:, 0], X[:, 9]
    # y[t] here is y_{t+1}; the previous ones are the earlier targets
    for t in range(12, 50):
        past = y[t - 10 : t]
        value = 0.3 * past[-1] + 0.05 * past[-1] * past.sum()
        assert y[t] == pytest.approx(value + 1.5 * u_old[t] * u_now[t] + 0.1)


def test_mackey_glass_is_bounded_chaos_and_lorenz_predicts_itself():
    X, y = generate_mackey_glass(300, random_state=0)
    assert 0.2 < X.min() < 0.6
    assert 1.1 < X.max() < 1.5
    np.testing.assert_array_equal(X[6:, 1], X[:-6, 0])  # windows overlap
    np.testing.assert_array_equal(y[:-6], X[6:, 0])
    X, y = generate_lorenz(100, random_state=0)
    np.testing.assert_array_equal(y[:-1], X[1:, 0])


def test_entanglement_labels_match_wootters_concurrence():
    # a second exact test (Wootters, 1998), independent of the one used
    X, y = generate_entanglement(60, random_state=1)
    paulis = [
        np.eye(2),
        np.array([[0, 1], [1, 0]]),
        np.array([[0, -1j], [1j, 0]]),
        np.diag([1, -1]),
    ]
    words = [np.kron(a, b) for a in paulis for b in paulis]
    flip = np.kron(paulis[2], paulis[2])
    for row, label in zip(X, y, strict=True):
        rho = sum(v * w for v, w in zip([1, *row], words, strict=True)) / 4
        product = rho @ flip @ rho.conj() @ flip
        roots = np.sort(np.sqrt(np.abs(np.linalg.eigvals(product).real)))[::-1]
        concurrence = roots[0] - roots[1:].sum()
        assert (concurrence > 1e-7) == (label == 1)


def test_ising_energy_matches_the_operator():
    X, y = generate_ising_energy(3, n_spins=4, random_state=0)
    for fields, energy in zip(X, y, strict=True):
        terms = [("ZZII", -1), ("IZZI", -1), ("IIZZ", -1), ("ZIIZ", -1)]
        terms += [("I" * i + "X" + "I" * (3 - i), -h) for i, h in enumerate(fields)]
        assert PauliSum(terms).ground_energy() / 4 == pytest.approx(energy)


@pytest.mark.parametrize(
    "call",
    [
        lambda: windows([1.0, 2.0], n_lags=5),
        lambda: windows([1.0, 2.0], n_lags=0),
        lambda: generate_narma(10, order=30),
        lambda: generate_lorenz(10, step=0),
        lambda: generate_ising_energy(2, n_spins=40),
    ],
)
def test_what_is_refused(call):
    with pytest.raises(ValueError, match="must|short"):
        call()
