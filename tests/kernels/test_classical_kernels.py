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

"""Classical kernels: values against scikit-learn, backend agreement, API."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from sklearn.gaussian_process import kernels as gp
from sklearn.metrics import pairwise

from qcml import kernels
from tests.conftest import array_backends

X = np.array([0.2, 1.5, -0.7, 3.0])
Y = np.array([1.1, -0.4, 0.9, 2.2])
POS_X = np.abs(X)  # chi-squared / histogram kernels need non-negative input
POS_Y = np.abs(Y)


def to_backend(a, backend):
    if backend == "jax":
        import jax.numpy as jnp

        return jnp.asarray(a, dtype=jnp.float32)
    if backend == "torch":
        import torch

        return torch.tensor(a, dtype=torch.float64)
    return a


def as_float(value) -> float:
    return float(np.asarray(value.detach() if hasattr(value, "detach") else value))


# name, kwargs, inputs, reference value
_SCALES = np.linspace(0.6, 1.9, len(X))
_LAG = np.asarray(X) - np.asarray(Y)
_MIX = {
    "weights": [0.3, 1.2],
    "means": np.linspace(0.1, 0.6, 2 * len(X)).reshape(2, len(X)),
    "variances": np.linspace(0.02, 0.2, 2 * len(X)).reshape(2, len(X)),
}
REFERENCE_CASES = [
    (
        "inverse_multiquadric_kernel",
        {"c": 1.5, "beta": 0.8},
        (X, Y),
        float((np.linalg.norm(_LAG) ** 2 + 2.25) ** -0.8),
    ),
    (
        "cauchy_kernel",
        {"length_scale": 1.3},
        (X, Y),
        float(
            gp.RationalQuadratic(length_scale=1.3 / np.sqrt(2), alpha=1.0)([X], [Y])[
                0, 0
            ]
        ),
    ),
    (
        "cauchy_kernel",
        {"length_scale": _SCALES},
        (X, Y),
        float(1.0 / (1.0 + np.sum((_LAG / _SCALES) ** 2))),
    ),
    (
        "exponential_chi2_kernel",
        {"gamma": 0.7},
        (POS_X, POS_Y),
        float(pairwise.chi2_kernel([POS_X], [POS_Y], gamma=0.7)[0, 0]),
    ),
    (
        "spectral_mixture_kernel",
        _MIX,
        (X, Y),
        float(
            sum(
                w
                * np.prod(
                    np.exp(-2 * np.pi**2 * _LAG**2 * v) * np.cos(2 * np.pi * _LAG * m)
                )
                for w, m, v in zip(*_MIX.values(), strict=True)
            )
        ),
    ),
    (
        "spectral_mixture_kernel",
        {},
        (X, Y),
        float(pairwise.rbf_kernel([X], [Y], gamma=0.5)[0, 0]),
    ),
    *[
        (
            "matern_kernel",
            {"length_scale": _SCALES, "nu": nu},
            (X, Y),
            float(gp.Matern(length_scale=_SCALES, nu=nu)([X], [Y])[0, 0]),
        )
        for nu in (0.5, 1.5, 2.5)
    ],
    *[
        (
            name,
            {"gamma": 0.5 / _SCALES**2},
            (X, Y),
            float(gp.RBF(length_scale=_SCALES)([X], [Y])[0, 0]),
        )
        for name in ("rbf_kernel", "gaussian_kernel")
    ],
    (
        "laplacian_kernel",
        {"gamma": _SCALES},
        (X, Y),
        float(np.exp(-np.sum(_SCALES * np.abs(np.asarray(X) - np.asarray(Y))))),
    ),
    (
        "rational_quadratic_kernel",
        {"length_scale": _SCALES, "alpha": 0.7},
        (X, Y),
        float(
            gp.RationalQuadratic(length_scale=1.0, alpha=0.7)(
                [np.asarray(X) / _SCALES], [np.asarray(Y) / _SCALES]
            )[0, 0]
        ),
    ),
    *[
        (
            "matern_kernel",
            {"length_scale": 1.3, "nu": nu},
            (X, Y),
            float(gp.Matern(length_scale=1.3, nu=nu)([X], [Y])[0, 0]),
        )
        for nu in (0.5, 1.5, 2.5)
    ],
    (
        "rational_quadratic_kernel",
        {"length_scale": 1.3, "alpha": 0.7},
        (X, Y),
        float(gp.RationalQuadratic(length_scale=1.3, alpha=0.7)([X], [Y])[0, 0]),
    ),
    (
        "periodic_kernel",
        {"length_scale": 1.3, "periodicity": 2.1},
        (X, Y),
        float(gp.ExpSineSquared(length_scale=1.3, periodicity=2.1)([X], [Y])[0, 0]),
    ),
    ("linear_kernel", {}, (X, Y), float(pairwise.linear_kernel([X], [Y])[0, 0])),
    (
        "polynomial_kernel",
        {"degree": 3, "coef0": 1},
        (X, Y),
        float(pairwise.polynomial_kernel([X], [Y], degree=3, gamma=1, coef0=1)[0, 0]),
    ),
    (
        "sigmoid_kernel",
        {"alpha": 0.1, "c": 0.5},
        (X, Y),
        float(pairwise.sigmoid_kernel([X], [Y], gamma=0.1, coef0=0.5)[0, 0]),
    ),
    (
        "rbf_kernel",
        {"gamma": 0.3},
        (X, Y),
        float(pairwise.rbf_kernel([X], [Y], gamma=0.3)[0, 0]),
    ),
    (
        "rbf_kernel",
        {},
        (X, Y),
        float(pairwise.rbf_kernel([X], [Y])[0, 0]),  # default gamma = 1/n_features
    ),
    (
        "gaussian_kernel",
        {"gamma": 0.3},
        (X, Y),
        float(pairwise.rbf_kernel([X], [Y], gamma=0.3)[0, 0]),
    ),
    (
        "laplacian_kernel",
        {"gamma": 0.3},
        (X, Y),
        float(pairwise.laplacian_kernel([X], [Y], gamma=0.3)[0, 0]),
    ),
    (
        "cosine_kernel",
        {},
        (X, Y),
        float(pairwise.cosine_similarity([X], [Y])[0, 0]),
    ),
    (
        "chi_squared_kernel",
        {"eps": 0.0},
        (POS_X, POS_Y),
        # sklearn's additive_chi2 is -sum((x-y)^2/(x+y)); ours is sum(2xy/(x+y)).
        # They are related by: sum(2xy/(x+y)) = (sum(x) + sum(y) + additive_chi2) / 2
        float(
            (
                POS_X.sum()
                + POS_Y.sum()
                + pairwise.additive_chi2_kernel([POS_X], [POS_Y])[0, 0]
            )
            / 2
        ),
    ),
    (
        "histogram_intersection_kernel",
        {},
        (POS_X, POS_Y),
        float(np.minimum(POS_X, POS_Y).sum()),
    ),
    (
        "anova_kernel",
        {"d": 2, "sigma": 0.5},
        (X, Y),
        float(np.sum(np.exp(-0.5 * (X - Y) ** 2)) ** 2),
    ),
]


@pytest.mark.parametrize("backend", array_backends())
@pytest.mark.parametrize(
    ("name", "kwargs", "inputs", "expected"),
    REFERENCE_CASES,
    ids=[f"{c[0]}{'-' + '-'.join(c[1]) if c[1] else ''}" for c in REFERENCE_CASES],
)
def test_kernel_matches_reference(backend, name, kwargs, inputs, expected):
    fn = getattr(kernels, name)
    a, b = (to_backend(v, backend) for v in inputs)
    result = fn(a, b, backend=backend, **kwargs)
    assert np.ndim(np.asarray(as_float(result))) == 0, "kernel must return a scalar"
    rtol = 1e-4 if backend == "jax" else 1e-10  # JAX defaults to float32
    assert as_float(result) == pytest.approx(expected, rel=rtol)


@pytest.mark.parametrize("name", kernels.classical.__all__)
def test_kernels_broadcast_over_batches(name, rng):
    """A (n, d) batch against a (d,) vector gives the n pairwise values."""
    fn = getattr(kernels, name)
    batch = np.abs(rng.normal(size=(5, 3)))
    point = np.abs(rng.normal(size=3))
    batched = np.asarray(fn(batch, point))
    looped = np.array([fn(row, point) for row in batch])
    assert batched.shape == (5,)
    np.testing.assert_allclose(batched, looped)


@pytest.mark.parametrize("name", ["rbf_kernel", "gaussian_kernel", "laplacian_kernel"])
def test_distance_kernels_equal_one_on_identical_inputs(name):
    assert as_float(getattr(kernels, name)(X, X)) == pytest.approx(1.0)


def test_chi_squared_kernel_handles_zero_features():
    zeros = np.zeros(3)
    assert as_float(kernels.chi_squared_kernel(zeros, zeros)) == 0.0


def test_unknown_backend_raises_value_error():
    with pytest.raises(ValueError, match="Unknown backend 'tensorflow'"):
        kernels.linear_kernel(X, Y, backend="tensorflow")


def test_importing_kernels_does_not_load_optional_libraries():
    """``import qcml.kernels`` must stay light: no torch, jax or PennyLane."""
    code = (
        "import sys, qcml.kernels\n"
        "heavy = [m for m in ('torch', 'jax', 'pennylane') if m in sys.modules]\n"
        "print(','.join(heavy))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == ""


def test_quantum_kernels_are_exposed_lazily():
    assert "iqp_embedding_kernel" in dir(kernels)
    assert callable(kernels.iqp_embedding_kernel)
    with pytest.raises(AttributeError):
        _ = kernels.not_a_kernel


def test_cosine_kernel_zero_vector_and_matrices_match_scikit_learn():
    from qcml.kernels import cosine_kernel

    A = np.array([[1.0, 2.0], [0.0, 0.0], [-3.0, 1.0]])
    B = np.array([[2.0, 0.5], [0.0, 0.0]])
    expected = pairwise.cosine_similarity(A, B)
    got = np.asarray(cosine_kernel(A, B))
    np.testing.assert_allclose(got, expected, atol=1e-12)
    assert not np.isnan(got).any()


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("matern_kernel", {"nu": 2.0}),
        ("matern_kernel", {"length_scale": 0.0}),
        ("rational_quadratic_kernel", {"alpha": -1.0}),
        ("periodic_kernel", {"periodicity": 0.0}),
    ],
)
def test_new_kernels_reject_invalid_settings(name, kwargs):
    with pytest.raises(ValueError, match="must be"):
        getattr(kernels, name)(np.ones(3), np.zeros(3), **kwargs)


@pytest.mark.parametrize("name", ["matern_kernel", "periodic_kernel"])
def test_distance_kernels_have_finite_gradient_at_zero_distance(name):
    """The derivative of sqrt is infinite at 0; the kernels must not return NaN."""
    jax = pytest.importorskip("jax")
    fn = getattr(kernels, name)
    x = np.array([0.3, -0.2, 0.5])
    grad = jax.grad(lambda a: fn(a, x, backend="jax"))(x)
    assert np.all(np.isfinite(np.asarray(grad)))
    torch = pytest.importorskip("torch")
    a = torch.tensor(x, requires_grad=True)
    fn(a, torch.tensor(x), backend="torch").backward()
    assert torch.all(torch.isfinite(a.grad))


@pytest.mark.parametrize("kernel", ["matern", "rational_quadratic", "periodic"])
def test_svc_custom_accepts_new_kernel_names(kernel):
    from qcml.models.classical.svc import SVCCustom

    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 2))
    y = (X[:, 0] > 0).astype(int)
    params = {"periodicity": 10.0} if kernel == "periodic" else {}
    model = SVCCustom(kernel=kernel, kernel_params=params).fit(X, y)
    assert model.score(X, y) > 0.8


@pytest.mark.parametrize("backend", array_backends())
@pytest.mark.parametrize(
    ("name", "parameter"),
    [
        ("rbf_kernel", "gamma"),
        ("laplacian_kernel", "gamma"),
        ("matern_kernel", "length_scale"),
        ("rational_quadratic_kernel", "length_scale"),
    ],
)
def test_one_value_per_feature_is_checked(backend, name, parameter):
    a, b = (to_backend(v, backend) for v in (X, Y))
    fn = getattr(kernels, name)
    with pytest.raises(ValueError, match="shape"):
        fn(a, b, backend=backend, **{parameter: [1.0, 2.0]})
    with pytest.raises(ValueError, match="must be"):
        fn(a, b, backend=backend, **{parameter: [-1.0] * len(X)})


def test_one_gamma_per_feature_can_be_differentiated():
    import jax

    x, y = np.array([0.1, 0.4]), np.array([0.5, -0.2])

    def kernel(gamma):
        return kernels.rbf_kernel(x, y, backend="jax", gamma=gamma)

    gradient = jax.grad(kernel)(jax.numpy.array([0.3, 0.8]))
    expected = -((x - y) ** 2) * np.exp(-np.sum([0.3, 0.8] * (x - y) ** 2))
    np.testing.assert_allclose(np.asarray(gradient), expected, rtol=1e-5)


@pytest.mark.parametrize("backend", array_backends())
@pytest.mark.parametrize("degree", [0, 1, 2])
def test_arc_cosine_matches_its_defining_integral(backend, degree):
    """k(x, y) = 2 E[step(w.x) step(w.y) (w.x)^n (w.y)^n] with w ~ N(0, I)."""
    x, y = np.array([0.8, -0.3, 0.5]), np.array([0.2, 0.9, 0.4])
    w = np.random.default_rng(0).normal(size=(2_000_000, 3))
    a, b = w @ x, w @ y
    expected = 2 * np.mean((a > 0) * (b > 0) * a**degree * b**degree)
    value = kernels.arc_cosine_kernel(
        to_backend(x, backend), to_backend(y, backend), backend=backend, degree=degree
    )
    assert as_float(value) == pytest.approx(expected, rel=0.01)


@pytest.mark.parametrize("backend", array_backends())
def test_arc_cosine_special_cases(backend):
    x, zero = (to_backend(v, backend) for v in (np.array([3.0, 4.0]), np.zeros(2)))
    for degree, expected in [(0, 1.0), (1, 25.0), (2, 3 * 625.0)]:
        value = kernels.arc_cosine_kernel(x, x, backend=backend, degree=degree)
        assert as_float(value) == pytest.approx(expected, rel=1e-6)
        value = kernels.arc_cosine_kernel(x, zero, backend=backend, degree=degree)
        assert as_float(value) == 0.0


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("inverse_multiquadric_kernel", {"c": 0.0}),
        ("cauchy_kernel", {"length_scale": -1.0}),
        ("exponential_chi2_kernel", {"gamma": -1.0}),
        ("arc_cosine_kernel", {"degree": 3}),
        ("spectral_mixture_kernel", {"weights": [-1.0]}),
        ("spectral_mixture_kernel", {"means": np.zeros((2, 3))}),
    ],
)
def test_more_kernels_reject_invalid_settings(name, kwargs):
    with pytest.raises(ValueError, match="must"):
        getattr(kernels, name)(np.ones(3), np.zeros(3), **kwargs)


def test_exponential_chi2_refuses_negative_features():
    with pytest.raises(ValueError, match="non-negative"):
        kernels.exponential_chi2_kernel(-np.ones(2), np.ones(2))


@pytest.mark.parametrize(
    "name",
    [
        "inverse_multiquadric_kernel",
        "cauchy_kernel",
        "exponential_chi2_kernel",
        "arc_cosine_kernel",
        "spectral_mixture_kernel",
    ],
)
def test_more_kernels_give_positive_semidefinite_matrices(name, rng):
    A = np.abs(rng.normal(size=(30, 3)))
    params = {}
    if name == "spectral_mixture_kernel":
        params = {
            "weights": [0.5, 0.5],
            "means": rng.uniform(size=(2, 3)),
            "variances": rng.uniform(size=(2, 3)),
        }
    K = getattr(kernels, name)(A, A, **params)
    np.testing.assert_allclose(K, K.T, atol=1e-12)
    assert np.linalg.eigvalsh(K).min() > -1e-8 * np.abs(K).max()


@pytest.mark.parametrize("name", ["arc_cosine_kernel", "cauchy_kernel"])
def test_more_kernels_have_finite_gradient_at_identical_inputs(name):
    import jax

    x = jax.numpy.array([0.4, 1.1])
    grad = jax.grad(lambda a: getattr(kernels, name)(a, x, backend="jax"))(x)
    assert np.isfinite(np.asarray(grad)).all()


_INT_X = np.array([0, 200, 3], dtype=np.uint8)
_INT_Y = np.array([255, 100, 3], dtype=np.uint8)


@pytest.mark.parametrize("backend", array_backends())
@pytest.mark.parametrize(
    "name",
    sorted({case[0] for case in REFERENCE_CASES} | {"arc_cosine_kernel"}),
)
@pytest.mark.parametrize("dtype", [np.uint8, np.int32, bool])
def test_integer_inputs_give_the_same_values_as_floats(backend, name, dtype):
    kernel = getattr(kernels, name)
    if backend == "torch":
        import torch

        convert = torch.from_numpy
    elif backend == "jax":
        import jax.numpy as convert_module

        convert = convert_module.asarray
    else:

        def convert(a):
            return a

    x, y = _INT_X.astype(dtype), _INT_Y.astype(dtype)
    # Both as the same float type, so that only the input type differs. For JAX it
    # is float32 or float64, as JAX is set up (quantum kernels switch to float64).
    precision = np.float64
    if backend == "jax":
        precision = convert_module.result_type(float)
    floats = [a.astype(precision) for a in (x, y)]
    for pair in ((0, 1), (0, 0)):
        given = [(x, y)[i] for i in pair]
        expected = [floats[i] for i in pair]
        np.testing.assert_allclose(
            as_float(kernel(*map(convert, given), backend=backend)),
            as_float(kernel(*map(convert, expected), backend=backend)),
            rtol=1e-5,
        )
    np.testing.assert_allclose(
        np.asarray(
            kernel(
                convert(np.stack([x, y])), convert(np.stack([x, y])), backend=backend
            )
        ),
        np.asarray(
            kernel(
                convert(np.stack(floats)), convert(np.stack(floats)), backend=backend
            )
        ),
        rtol=1e-5,
    )
