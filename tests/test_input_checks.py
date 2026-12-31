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
"""Wrong input gives a clear error (issue #26)."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from qcml import data
from qcml.algorithms.integrals import molecule_integrals
from qcml.calibration import noise_model_from_properties
from qcml.pulse import constant, drag, gaussian, gaussian_square

H2 = [("H", (0, 0, 0)), ("H", (0, 0, 1.4))]
GENERATORS = sorted(
    name
    for name in dir(data)
    if name.startswith("generate_")
    and "n_samples" in inspect.signature(getattr(data, name)).parameters
)


@pytest.mark.parametrize("name", GENERATORS)
def test_generators_reject_negative_n_samples(name):
    generate = getattr(data, name)
    required = [
        p.name
        for p in inspect.signature(generate).parameters.values()
        if p.default is p.empty and p.name != "n_samples"
    ]
    with pytest.raises(
        ValueError, match="n_samples must be a whole number of at least 1"
    ):
        generate(n_samples=-1, **dict.fromkeys(required, 4))


def test_get_dataset_says_what_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="only reads CSV files"):
        data.get_dataset("moons", root_path=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="nope"):
        data.get_dataset("nope", root_path=str(tmp_path), file_type="split")
    with pytest.raises(FileNotFoundError, match="nope_train.csv"):
        data.get_dataset("nope", root_path=str(tmp_path), file_type="train")


def test_get_dataset_reports_a_file_it_cannot_read(tmp_path):
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "bad.csv").write_text("")
    with pytest.raises(ValueError, match="bad.csv"):
        data.get_dataset("bad", root_path=str(tmp_path))


@pytest.mark.parametrize(
    "properties",
    [
        {},
        {"qubits": "x", "gates": []},
        {"qubits": [[1]], "gates": []},
        {"qubits": [], "gates": [1]},
    ],
)
def test_calibration_rejects_other_dictionaries(properties):
    with pytest.raises(ValueError, match="backend properties|qubit"):
        noise_model_from_properties(properties)


@pytest.mark.parametrize(
    "make",
    [
        lambda: constant(np.nan, 1e-8),
        lambda: constant(1.0, np.inf),
        lambda: gaussian(np.inf, 1e-8, 1e-9),
        lambda: gaussian(1.0, 1e-8, np.inf),
        lambda: gaussian_square(complex(0, np.nan), 1e-8, 5e-9, 1e-9),
        lambda: drag(1.0, 1e-8, 1e-9, np.nan),
    ],
)
def test_pulses_reject_values_that_are_not_finite(make):
    with pytest.raises(ValueError, match="finite"):
        make()


def test_molecules_reject_an_unknown_basis():
    pytest.importorskip("basis_set_exchange")
    with pytest.raises(ValueError, match="nonsense"):
        molecule_integrals(H2, basis="nonsense")


def test_molecules_reject_a_position_that_is_not_a_number():
    with pytest.raises(ValueError, match="finite"):
        molecule_integrals([("H", (0, 0, np.nan)), ("H", (0, 0, 1))])


def test_integrals_say_that_their_d_functions_are_cartesian():
    from qcml.algorithms.integrals import molecule_integrals

    assert "Cartesian" in molecule_integrals.__doc__
    assert "cart=True" in molecule_integrals.__doc__


def test_get_dataset_refuses_a_header_row(tmp_path):
    from qcml.data import get_dataset

    (tmp_path / "h").mkdir()
    (tmp_path / "h" / "h.csv").write_text("x1,x2,label\n0.1,0.2,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        get_dataset("h", root_path=str(tmp_path))


def test_generate_mnist_refuses_an_unknown_preprocessing():
    pytest.importorskip("torchvision")
    from qcml.data.mnist import generate_mnist

    with pytest.raises(ValueError, match="pca-"):
        generate_mnist(3, 5, "PCA", n_features=4)
