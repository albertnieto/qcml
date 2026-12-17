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

"""Quantum kernels must be valid kernels: symmetric, PSD, K(x, x) = 1."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from qcml.kernels import quantum_kernels as qk
from qcml.utils.kernel import compute_gram_matrix

CASES = [
    (qk.separable_kernel, {}),
    (qk.projected_quantum_kernel, {}),
    (qk.projected_quantum_kernel, {"embedding": "IQP"}),
    (qk.iqp_embedding_kernel, {}),
    (qk.angle_embedding_kernel, {}),
    (qk.amplitude_embedding_kernel, {}),
]
IDS = [
    f.__name__ + ("-" + "-".join(map(str, k.values())) if k else "") for f, k in CASES
]


@pytest.fixture(scope="module")
def gram_matrices():
    rng = np.random.default_rng(7)
    X = jnp.asarray(rng.uniform(-1, 1, size=(4, 3)))
    return {
        name: np.asarray(compute_gram_matrix(X, X, fn, **kw))
        for name, (fn, kw) in zip(IDS, CASES)
    }


@pytest.mark.parametrize("name", IDS)
def test_gram_matrix_is_a_valid_kernel(gram_matrices, name):
    K = gram_matrices[name]
    np.testing.assert_allclose(K, K.T, atol=1e-6, err_msg="not symmetric")
    np.testing.assert_allclose(np.diag(K), 1.0, atol=1e-6, err_msg="K(x, x) != 1")
    assert K.min() >= -1e-9
    assert K.max() <= 1 + 1e-9
    assert np.linalg.eigvalsh(K).min() > -1e-6, "not positive semi-definite"


def test_fidelity_kernel_matches_analytic_overlap():
    """For RY angle encoding, |<phi(y)|phi(x)>|^2 = prod_i cos^2((x_i - y_i) / 2)."""
    x = jnp.array([0.3, -1.2])
    y = jnp.array([1.0, 0.4])
    expected = float(np.prod(np.cos((np.asarray(x) - np.asarray(y)) / 2) ** 2))
    assert float(qk.angle_embedding_kernel(x, y, rotation="Y")) == pytest.approx(
        expected
    )


def test_projected_kernel_is_deterministic_for_a_seed():
    x, y = jnp.array([0.1, 0.5]), jnp.array([-0.3, 0.8])
    first = float(qk.projected_quantum_kernel(x, y, seed=3))
    assert float(qk.projected_quantum_kernel(x, y, seed=3)) == pytest.approx(first)
    assert float(qk.projected_quantum_kernel(y, x, seed=3)) == pytest.approx(first)


def test_projected_kernel_rejects_unknown_embedding():
    with pytest.raises(ValueError, match="Unknown embedding"):
        qk.projected_quantum_kernel(jnp.zeros(2), jnp.zeros(2), embedding="QAOA")
