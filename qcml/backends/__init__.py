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

"""Backends: the libraries that run a :class:`~qcml.circuits.Circuit`.

A backend only computes states. The default one, ``"qcml"``, needs no other library.
The others import theirs when they are first asked for.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from importlib import import_module
from importlib.metadata import entry_points

from qcml.backends.base import Backend
from qcml.backends.conformance import check_backend

__all__ = [
    "BACKENDS",
    "Backend",
    "available_backends",
    "check_backend",
    "get_backend",
    "register_backend",
]

BACKENDS = ("qcml", "pennylane", "qiskit", "cirq", "qutip", "qulacs")
"""The backends that come with qcml."""

ENTRY_POINT_GROUP = "qcml.backends"
_FILES = {"qcml": "builtin"}  # the others are called like their file
_CLASSES = {
    "qcml": "QcmlBackend",
    "pennylane": "PennyLaneBackend",
    "qiskit": "QiskitBackend",
    "cirq": "CirqBackend",
    "qutip": "QutipBackend",
    "qulacs": "QulacsBackend",
}
_REGISTERED: dict[str, Callable[[], Backend]] = {}
_FOUND: dict[str, Callable[[], Backend]] = {}  # from installed packages, once used


def register_backend(name: str, factory: Callable[[], Backend]) -> None:
    """Add a backend of your own, so that ``get_backend(name)`` returns it.

    A package can also announce its backends when it is installed, without
    being imported first: an entry point in the group ``"qcml.backends"``::

        [project.entry-points."qcml.backends"]
        mysim = "mypackage.backend:MyBackend"

    Args:
        name: A new name.
        factory: Called without arguments, returns a :class:`Backend`; usually
            the class itself.

    Raises:
        ValueError: If the name is empty, built in or already registered, or
            ``factory`` cannot be called.
    """
    if not isinstance(name, str) or not name:
        raise ValueError(f"a backend's name is a non-empty text, got {name!r}")
    if name in BACKENDS:
        raise ValueError(f"{name!r} is built in and cannot be replaced")
    if name in _REGISTERED:
        raise ValueError(f"{name!r} is already registered")
    if not callable(factory):
        raise ValueError(f"the factory must be callable, got {factory!r}")
    _REGISTERED[name] = factory


def _installed() -> dict:
    """Entry points of installed packages by name; nothing is imported."""
    found = {}
    for point in entry_points(group=ENTRY_POINT_GROUP):
        if point.name in BACKENDS:
            warnings.warn(
                f"ignoring the backend {point.value!r}: {point.name!r} is built-in",
                stacklevel=3,
            )
        else:
            found.setdefault(point.name, point)
    return found


def available_backends() -> tuple[str, ...]:
    """Every name that :func:`get_backend` knows: built in, then added ones.

    A name in the list may still fail to load, for example when its library is
    not installed.
    """
    added = sorted(set(_REGISTERED) | set(_installed()))
    return BACKENDS + tuple(added)


def _added_backend(name: str) -> Backend:
    """A backend from :func:`register_backend` or from an installed package."""
    factory = _REGISTERED.get(name) or _FOUND.get(name)
    point = None
    if factory is None:  # reads the files of every package, so do it only once
        point = _installed().get(name)
        if point is None:
            raise ValueError(
                f"unknown backend {name!r}; choose one of {available_backends()}"
            )
    try:
        backend = (factory or point.load())()
    except Exception as error:
        raise ImportError(f"the backend {name!r} could not load: {error}") from error
    if not isinstance(backend, Backend):
        raise ImportError(f"the backend {name!r} is not a Backend: {backend!r}")
    if point is not None:
        _FOUND[name] = point.load()
    return backend


def get_backend(name: str = "qcml") -> Backend:
    """The backend called ``name``.

    Args:
        name: ``"qcml"`` (default), the simulator that comes with qcml;
            ``"pennylane"``, which also works inside ``jax.jit`` and ``jax.grad``;
            ``"qiskit"``, ``"cirq"``, ``"qutip"`` or ``"qulacs"`` (each, also
            ``"pennylane"``, needs ``qcml[<name>]``); or one added with :func:`register_backend` or by an
            installed package.

    Raises:
        ValueError: For an unknown name.
        ImportError: If the backend or its library cannot be loaded.

    Example:
        >>> from qcml.backends import get_backend
        >>> from qcml.circuits import Circuit
        >>> bell = Circuit(2, [("h", (0,)), ("cx", (0, 1))])
        >>> get_backend().probabilities(bell).round(2).tolist()
        [0.5, 0.0, 0.0, 0.5]
    """
    if name not in _CLASSES:
        return _added_backend(name)
    try:
        module = import_module(f"{__name__}.{_FILES.get(name, name)}")
    except ImportError as error:
        if name == "qcml":
            raise
        raise ImportError(
            f"the {name} backend needs its library: "
            f"pip install 'qcml[{name}]' ({error})"
        ) from error
    return getattr(module, _CLASSES[name])()
