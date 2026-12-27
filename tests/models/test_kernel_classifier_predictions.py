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
"""Quantum kernel classifiers predict what their SVC decides (issue #24)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.svm import SVC

import qcml.models as M
from qcml.utils.model import make_kernel_classifier


def _data(seed, three=False):
    X = np.random.default_rng(seed).uniform(-1, 1, (20, 3))
    if three:
        return X, np.digitize(X[:, 0], [-0.3, 0.3])
    return X, np.where(X[:, 0] > 0, 1, -1)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("n_classes", [2, 3])
def test_the_default_classifier_predicts_like_a_plain_svc(seed, n_classes):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(20, 3))
    K = np.exp(-((A[:, None] - A[None]) ** 2).sum(-1))
    y = rng.integers(0, n_classes, 20)
    clf = make_kernel_classifier(None, random_state=0).fit(K, y)
    plain = SVC(kernel="precomputed", break_ties=True).fit(K, y)
    np.testing.assert_array_equal(clf.predict(K), plain.predict(K))
    proba = clf.predict_proba(K)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    np.testing.assert_array_equal(clf.classes_[proba.argmax(1)], clf.predict(K))


# the seeds of the issue where scikit-learn's calibration turned the labels round
@pytest.mark.parametrize(
    ("name", "seed"),
    [("IQPKernelClassifier", 1), ("ProjectedQuantumKernel", 2)],
)
@pytest.mark.parametrize("three", [False, True])
def test_quantum_kernel_models_learn_their_training_data(name, seed, three):
    X, y = _data(seed, three)
    model = getattr(M, name)().fit(X, y)
    assert model.score(X, y) >= 0.7
    proba = model.predict_proba(X)
    np.testing.assert_array_equal(model.classes_[proba.argmax(1)], model.predict(X))
