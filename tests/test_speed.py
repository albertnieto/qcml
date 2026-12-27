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
"""Catch slowdowns (issue #28). The limits are wide, so slow machines pass."""

from __future__ import annotations

import time

import numpy as np

from qcml.circuits.matrices import _pauli_and_identity, gate_matrix
from qcml.kernels import iqp_embedding_kernel


def _best(action) -> float:
    times = []
    for _ in range(5):
        start = time.perf_counter()
        action()
        times.append(time.perf_counter() - start)
    return min(times)


def test_the_pennylane_name_is_as_fast_as_no_backend():
    X = np.random.default_rng(0).uniform(-1, 1, (20, 4))
    iqp_embedding_kernel(X, X)  # compile once
    plain = _best(lambda: iqp_embedding_kernel(X, X))
    named = _best(lambda: iqp_embedding_kernel(X, X, backend="pennylane"))
    assert named < 10 * plain + 0.01  # it was 30 times slower


def test_gate_matrices_are_not_rebuilt_from_scratch():
    _pauli_and_identity.cache_clear()
    for angle in np.linspace(0, 1, 50):
        gate_matrix("ry", 1, [angle])
    assert _pauli_and_identity.cache_info().misses == 1
