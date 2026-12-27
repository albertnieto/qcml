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
"""Bad input is refused everywhere (issues #31 to #34)."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from qcml import data, kernels, models
from qcml.circuits import Circuit
from qcml.noise import Channel, GateError, NoiseModel
from qcml.operators import PauliSum

RNG = np.random.default_rng(0)
X = RNG.uniform(-1, 1, (6, 4))
Y = np.where(X[:, 0] > 0, 1, -1)


def _is_kernel(name):
    value = getattr(kernels, name, None) if not name.startswith("realsv") else None
    if not inspect.isfunction(value):
        return False
    names = list(inspect.signature(value).parameters)
    return names[:2] == ["x1", "x2"]


KERNELS = sorted(n for n in kernels.__all__ if _is_kernel(n))


def test_the_list_of_kernels_is_not_empty():
    assert len(KERNELS) > 20


@pytest.mark.parametrize("name", KERNELS)
@pytest.mark.parametrize(
    ("x1", "x2", "message"),
    [
        (X * np.nan, X, "finite"),
        (X, X * np.inf, "finite"),
        (X[:0], X, "empty"),
        (X, X[:, :3], "features"),
    ],
    ids=["nan", "inf", "empty", "features"],
)
def test_kernels_reject_bad_input(name, x1, x2, message):
    with pytest.raises(ValueError, match=message):
        getattr(kernels, name)(x1, x2)


def test_a_kernel_that_overflows_is_an_error():
    with np.errstate(all="ignore"), pytest.raises(ValueError, match="finite"):
        kernels.linear_kernel(X * 1e200, X * 1e200)


@pytest.mark.parametrize(
    "make",
    [
        lambda: NoiseModel(two_qubit_zz=np.nan),
        lambda: NoiseModel(detuning=np.inf),
        lambda: NoiseModel(t1=np.nan, t2=1.0),
        lambda: NoiseModel(depolarizing=np.nan),
        lambda: NoiseModel(readout=np.nan),
        lambda: NoiseModel(durations={("h", (0,)): np.nan}),
        lambda: GateError(Channel([np.eye(2) * np.nan])),
        lambda: PauliSum([("Z", np.nan)]),
        lambda: PauliSum([("Z", np.inf)]),
        lambda: Circuit(2.5, []),
        lambda: Circuit(np.nan, []),
    ],
)
def test_noise_operators_and_circuits_reject_non_finite_values(make):
    message = "finite|negative|positive|between|whole number|identity|probability"
    with pytest.raises(ValueError, match=message):
        make()


@pytest.mark.parametrize(
    ("generator", "arguments", "name"),
    [
        ("generate_entanglement", {"n_samples": 2.5}, "n_samples"),
        ("generate_labeling_cosets", {"n_samples": 2.5}, "n_samples"),
        ("generate_engineered", {"n_samples": 10, "n_features": 0}, "n_features"),
        ("generate_ising_phases", {"n_samples": 10, "margin": -1}, "margin"),
        ("generate_spirals", {"n_samples": 10, "noise": -1}, "noise"),
        ("generate_xor", {"n_samples": 10, "noise": -1}, "noise"),
        ("generate_xor", {"n_samples": 10, "n_features": 0}, "n_features"),
        ("generate_sine", {"n_samples": 10, "noise": np.nan}, "noise"),
        ("generate_labeling_cosets", {"n_samples": 10, "noise": -1}, "noise"),
    ],
)
def test_generators_reject_bad_values(generator, arguments, name):
    with pytest.raises(ValueError, match=name):
        getattr(data, generator)(**arguments)


BAD_SETTINGS = {
    "C": [0, -1],
    "batch_size": [0, -1],
    "convergence_interval": [0],
    "embedding_layers": [0, -1],
    "encoding_layers": [0],
    "gamma_factor": [-1],
    "kernel_shape": [0],
    "learning_rate": [0, -1, np.nan],
    "max_iter": [0],
    "max_steps": [2.5],
    "max_vmap": [0, -1],
    "n_input_copies": [-1],
    "n_layers": [0, -1],
    "n_qfeatures": [-1],
    "observable_type": ["bad"],
    "repeats": [0, -1],
    "scaling": [0, -1, np.nan],
    "t": [-1],
    "temperature": [0, -1],
    "trotter_steps": [0],
    "visible_qubits": [0, "bad"],
}
MODELS = sorted(n for n in models.__all__ if inspect.isclass(getattr(models, n)))


@pytest.mark.parametrize("model", MODELS)
def test_models_reject_bad_settings(model):
    kind = getattr(models, model)
    features = 16 if model in ("ConvolutionalNeuralNetwork", "WeiNet") else 4
    features = 16 if model == "QuanvolutionalNeuralNetwork" else features
    data_ = RNG.uniform(-1, 1, (6, features))
    for name, values in BAD_SETTINGS.items():
        if name not in kind().get_params(deep=False):
            continue
        for value in values:
            estimator = kind(**{name: value})
            with pytest.raises(ValueError, match=name):
                estimator.fit(data_, Y)


@pytest.mark.parametrize("name", KERNELS)
def test_kernels_never_return_non_finite_values(name):
    kernel = getattr(kernels, name)
    calls = [kernel, getattr(kernel, "gram_matrix", kernel)]
    for call in calls:
        try:
            with np.errstate(all="ignore"):
                value = np.asarray(call(X * 1e200, X * 1e200))
        except ValueError:
            continue  # refusing is fine
        assert np.isfinite(value).all()


@pytest.mark.parametrize("name", KERNELS)
@pytest.mark.parametrize(("x1", "x2"), [(X[None], X), (X, X[None])])
def test_kernels_refuse_stacks_of_matrices(name, x1, x2):
    with pytest.raises(ValueError, match="dimensions|2D array"):
        getattr(kernels, name)(x1, x2)
