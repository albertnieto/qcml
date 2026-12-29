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
"""Every built-in quantum kernel gives the same numbers on every backend."""

from __future__ import annotations

import numpy as np
import pytest

from qcml.backends.pennylane import PennyLaneBackend
from qcml.kernels import quantum_kernels as qk

CASES = [
    ("separable_kernel", 3, {"encoding_layers": 2, "scale": 0.7}),
    ("angle_embedding_kernel", 3, {"rotation": "X", "scale": 1.3}),
    ("amplitude_embedding_kernel", 3, {"pad_with": 0.2}),
    ("iqp_embedding_kernel", 3, {"repeats": 2}),
    ("iqp_embedding_kernel", 3, {"feature_map": "havlicek", "repeats": 2}),
    ("z_feature_map_kernel", 3, {"scale": 0.5}),
    ("zz_feature_map_kernel", 3, {"entanglement": "circular"}),
    ("pauli_feature_map_kernel", 3, {"paulis": ("Y", "XZ"), "repeats": 1}),
    ("pauli_feature_map_kernel", 4, {"paulis": ("XYZ",), "entanglement": "linear"}),
    ("hardware_efficient_kernel", 3, {"entanglement": "full"}),
    ("hardware_efficient_kernel", 3, {"entangler": "CZ", "rotations": ("X", "Z")}),
    ("covariant_kernel", 6, {"fiducial_angle": 0.4}),
    ("projected_quantum_kernel", 3, {"embedding": "IQP", "subsystem": 2}),
    ("projected_quantum_kernel", 3, {"seed": 7, "trotter_steps": 2, "scale": 0.8}),
]


@pytest.fixture(
    scope="module", params=["pennylane", "qiskit", "cirq", "qutip", "qulacs"]
)
def backend(request):
    if request.param == "pennylane":
        # the name alone takes the built-in path; this runs the circuits
        return Counting()
    pytest.importorskip(request.param)
    return request.param


@pytest.mark.parametrize(("name", "n_features", "settings"), CASES)
def test_same_matrix_as_the_built_in_simulation(backend, name, n_features, settings):
    rng = np.random.default_rng(3)
    X1, X2 = rng.uniform(-2, 2, (3, n_features)), rng.uniform(-2, 2, (2, n_features))
    kernel = getattr(qk, name)
    want = np.asarray(kernel.gram_matrix(X1, X2, **settings))
    got = np.asarray(kernel.gram_matrix(X1, X2, backend=backend, **settings))
    np.testing.assert_allclose(got, want, atol=1e-10)


class Counting(PennyLaneBackend):
    calls = 0

    def state(self, circuit, params=None):
        self.calls += 1
        return super().state(circuit, params)


def test_the_pennylane_name_takes_the_built_in_path(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("circuits were run one by one")

    monkeypatch.setattr(PennyLaneBackend, "state", fail)
    X = np.ones((2, 3))
    for name, n_features, settings in CASES:
        if n_features == 3:
            getattr(qk, name).gram_matrix(X, X, backend="pennylane", **settings)


def test_all_points_are_one_call():
    mine = Counting()
    X = np.random.default_rng(0).uniform(-1, 1, (9, 4))
    for name, n_features, settings in CASES:
        if n_features == 4 or name == "zz_feature_map_kernel":
            mine.calls = 0
            getattr(qk, name).gram_matrix(X, X, backend=mine, **settings)
            assert mine.calls == 1, name


def test_a_circuit_without_data():
    X = np.ones((3, 2))
    K = qk.separable_kernel.gram_matrix(X, X, encoding_layers=0, backend=Counting())
    np.testing.assert_allclose(K, np.ones((3, 3)))


def test_your_own_backend_runs_the_circuits():
    mine = Counting()
    x, y = np.array([0.1, 0.2]), np.array([0.5, -0.3])
    value = qk.zz_feature_map_kernel(x, y, backend=mine)
    assert mine.calls == 2
    assert value == pytest.approx(float(qk.zz_feature_map_kernel(x, y)))
    qk.projected_quantum_kernel(x, y, gamma=1.0, backend=mine)
    assert mine.calls == 4


@pytest.mark.parametrize(
    ("name", "settings", "message"),
    [
        ("iqp_embedding_kernel", {"feature_map": "no"}, "feature_map"),
        ("pauli_feature_map_kernel", {"paulis": ("Q",)}, "Pauli"),
        ("angle_embedding_kernel", {"rotation": "Q"}, "rotation"),
        ("hardware_efficient_kernel", {"entangler": "no"}, "entangler"),
        ("projected_quantum_kernel", {"subsystem": 9}, "subsystem"),
    ],
)
def test_bad_settings_are_refused_on_a_backend_too(name, settings, message):
    X = np.ones((2, 2))
    with pytest.raises(ValueError, match=message):
        getattr(qk, name).gram_matrix(X, X, backend=Counting(), **settings)
