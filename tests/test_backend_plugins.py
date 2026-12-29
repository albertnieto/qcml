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
"""Adding backends from outside qcml, and checking them."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import qcml.backends
from qcml.backends import (
    Backend,
    available_backends,
    check_backend,
    get_backend,
    register_backend,
)
from qcml.circuits import Circuit


class Wrapper(Backend):
    """A correct outside backend: it asks PennyLane for the state."""

    name = "wrapper"

    def state(self, circuit, params=None):
        return np.asarray(get_backend("pennylane").state(circuit, params))


class WrongOrder(Wrapper):
    """Puts qubit 0 at the wrong end, a typical mistake."""

    def state(self, circuit, params=None):
        state = super().state(circuit, params)
        n = circuit.n_qubits
        lead = state.shape[:-1]
        table = state.reshape(lead + (2,) * n)
        axes = list(range(len(lead))) + [len(lead) + q for q in reversed(range(n))]
        return table.transpose(axes).reshape(state.shape)


class NoGlobalPhase(Wrapper):
    def state(self, circuit, params=None):
        gates = [g for g in circuit.gates if g[0] != "gphase"]
        return super().state(Circuit(circuit.n_qubits, gates), params)


@pytest.fixture(autouse=True)
def clean_registry(monkeypatch):
    monkeypatch.setattr(qcml.backends, "_REGISTERED", {})
    monkeypatch.setattr(qcml.backends, "_FOUND", {})


def test_register_backend():
    register_backend("mine", Wrapper)
    assert isinstance(get_backend("mine"), Wrapper)
    assert "mine" in available_backends()
    assert available_backends()[:2] == ("pennylane", "qiskit")


@pytest.mark.parametrize(
    ("name", "factory", "message"),
    [
        ("pennylane", Wrapper, "built in"),
        ("", Wrapper, "name"),
        ("mine", "not callable", "callable"),
    ],
)
def test_refused_registrations(name, factory, message):
    with pytest.raises(ValueError, match=message):
        register_backend(name, factory)


def test_a_name_is_registered_once():
    register_backend("mine", Wrapper)
    with pytest.raises(ValueError, match="already"):
        register_backend("mine", WrongOrder)


def test_a_factory_must_return_a_backend():
    register_backend("mine", dict)
    with pytest.raises(ImportError, match="not a Backend"):
        get_backend("mine")


@pytest.fixture
def installed_package(tmp_path, monkeypatch):
    """A package on the path that announces backends, as pip would install it."""
    (tmp_path / "other_simulator.py").write_text(
        "from qcml.backends import Backend, get_backend\n"
        "class OtherBackend(Backend):\n"
        "    name = 'other'\n"
        "    def state(self, circuit, params=None):\n"
        "        return get_backend('pennylane').state(circuit, params)\n"
    )
    (tmp_path / "broken_simulator.py").write_text("raise RuntimeError('no GPU')\n")
    info = tmp_path / "other_simulator-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: other-simulator\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text(
        "[qcml.backends]\n"
        "other = other_simulator:OtherBackend\n"
        "broken = broken_simulator:Backend\n"
        "pennylane = other_simulator:OtherBackend\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    yield
    sys.modules.pop("other_simulator", None)


def test_installed_backends_are_found(installed_package):
    with pytest.warns(UserWarning, match="built-in"):
        names = available_backends()
    assert {"other", "broken"} <= set(names)
    assert "other_simulator" not in sys.modules  # listing loads nothing
    assert get_backend("other").name == "other"
    # a built-in cannot be replaced
    assert get_backend("pennylane").__class__.__name__ == "PennyLaneBackend"


def test_installed_packages_are_searched_once_per_backend(
    installed_package, monkeypatch
):
    first = get_backend("other")

    def fail(**kwargs):
        raise AssertionError("searched again")

    monkeypatch.setattr(qcml.backends, "entry_points", fail)
    assert type(get_backend("other")) is type(first)
    assert get_backend("other") is not first  # a new object, as before


def test_a_broken_installed_backend_says_why(installed_package):
    with pytest.raises(ImportError, match="broken.*no GPU"):
        get_backend("broken")
    assert get_backend("pennylane")


def test_unknown_name_lists_what_there_is():
    register_backend("mine", Wrapper)
    with pytest.raises(ValueError, match="mine"):
        get_backend("nothing")


@pytest.mark.parametrize("backend", ["pennylane", Wrapper()])
def test_good_backends_pass_the_check(backend):
    check_backend(backend)


def test_qiskit_passes_the_check():
    pytest.importorskip("qiskit")
    check_backend("qiskit")


@pytest.mark.parametrize("backend", [WrongOrder(), NoGlobalPhase()])
def test_wrong_backends_fail_the_check(backend):
    with pytest.raises(ValueError, match="differs from PennyLane"):
        check_backend(backend)


def test_a_crashing_backend_fails_the_check():
    class Crashes(Wrapper):
        def state(self, circuit, params=None):
            raise RuntimeError("boom")

    with pytest.raises(ValueError, match="boom"):
        check_backend(Crashes())
