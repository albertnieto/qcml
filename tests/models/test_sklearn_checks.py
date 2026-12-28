# Copyright 2026 Albert Nieto

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""scikit-learn's own estimator checks on qcml's models (issue #36).

The classical models run every check. A quantum model takes minutes to pass them
all, so in the tests each one only runs the checks that do not train it.

All checks were run once on the quantum models, with ``max_steps=15``. Expected
there: the image models need square numbers of features; some models do not
reach the accuracy ``check_classifiers_train`` asks for; and
``QuantumBoltzmannMachine`` runs out of memory on 10 features (10 qubits).
``IQPVariationalClassifier`` and ``QuantumMetricLearner`` did not finish.
"""

from __future__ import annotations

import pytest
from sklearn.utils import estimator_checks as sk

import qcml.models as M

# Checks that are expected to fail, with the reason.
_SAMPLE_WEIGHT = "the same failure as scikit-learn's own class with these settings"
EXPECTED = {
    "SVC": {
        "check_sample_weight_equivalence_on_dense_data": _SAMPLE_WEIGHT,
        "check_sample_weight_equivalence_on_sparse_data": _SAMPLE_WEIGHT,
    },
    "LinearSVC": {
        "check_sample_weight_equivalence_on_dense_data": _SAMPLE_WEIGHT,
        "check_sample_weight_equivalence_on_sparse_data": _SAMPLE_WEIGHT,
    },
    "Perceptron": {
        "check_sample_weight_equivalence_on_dense_data": _SAMPLE_WEIGHT,
        "check_sample_weight_equivalence_on_sparse_data": _SAMPLE_WEIGHT,
    },
    "MLPClassifier": {
        "check_classifiers_multilabel_output_format_predict_proba": (
            "scikit-learn's MLPClassifier behaviour"
        ),
    },
    "SVCCustom": {
        "check_do_not_raise_errors_in_init_or_set_params": (
            "unknown keywords raise at once, with a hint about kernel_params"
        ),
    },
    "KernelPerceptron": {
        "check_fit2d_predict1d": "predict accepts one sample as a 1-D array",
    },
}
CLASSICAL = [*EXPECTED, "KernelMLPClassifier"]
QUANTUM = [name for name in M.__all__ if name not in CLASSICAL]

# None of these trains a model.
QUICK_CHECKS = [
    sk.check_estimator_cloneable,
    sk.check_estimator_tags_renamed,
    sk.check_valid_tag_types,
    sk.check_estimator_repr,
    sk.check_no_attributes_set_in_init,
    sk.check_parameters_default_constructible,
    sk.check_get_params_invariance,
    sk.check_set_params,
    sk.check_do_not_raise_errors_in_init_or_set_params,
    sk.check_estimators_unfitted,
]


@pytest.mark.slow
@pytest.mark.parametrize("name", CLASSICAL)
def test_classical_models_pass_scikit_learns_checks(name):
    sk.check_estimator(getattr(M, name)(), expected_failed_checks=EXPECTED.get(name))


@pytest.mark.parametrize("name", QUANTUM)
@pytest.mark.parametrize("check", QUICK_CHECKS, ids=lambda check: check.__name__)
def test_quantum_models_follow_the_estimator_rules(name, check):
    check(name, getattr(M, name)())


@pytest.mark.slow
def test_transform_is_checked_like_predict():
    import numpy as np

    X = np.random.default_rng(0).uniform(-1, 1, (12, 3))
    y = np.tile([-1, 1], 6)
    with pytest.raises(Exception, match="not fitted"):
        M.VanillaQNN().transform(X)
    for labels in (y, np.tile([0, 1, 2], 4)):
        model = M.VanillaQNN(max_steps=3, convergence_threshold=1.0).fit(X, labels)
        assert model.transform(X).shape == X.shape
        with pytest.raises(ValueError, match="NaN"):
            model.transform(X * np.nan)
        with pytest.raises(ValueError, match="features"):
            model.transform(X[:, :2])
