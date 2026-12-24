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

A backend only computes states. A third-party library is imported when its
backend is first asked for.
"""

from __future__ import annotations

from importlib import import_module

from qcml.backends.base import Backend

__all__ = ["BACKENDS", "Backend", "get_backend"]

BACKENDS = ("pennylane", "qiskit")
_CLASSES = {"pennylane": "PennyLaneBackend", "qiskit": "QiskitBackend"}


def get_backend(name: str = "pennylane") -> Backend:
    """The backend called ``name``.

    Args:
        name: ``"pennylane"`` (default) or ``"qiskit"`` (needs ``qcml[qiskit]``).

    Raises:
        ValueError: For an unknown name.
        ImportError: If the library of that backend is not installed.

    Example:
        >>> from qcml.backends import get_backend
        >>> from qcml.circuits import Circuit
        >>> bell = Circuit(2, [("h", (0,)), ("cx", (0, 1))])
        >>> get_backend("pennylane").probabilities(bell).round(2).tolist()
        [0.5, 0.0, 0.0, 0.5]
    """
    if name not in _CLASSES:
        raise ValueError(f"unknown backend {name!r}; choose one of {BACKENDS}")
    try:
        module = import_module(f"{__name__}.{name}")
    except ImportError as error:
        if name != "qiskit":
            raise
        raise ImportError(
            f"the Qiskit backend needs Qiskit: pip install 'qcml[qiskit]' ({error})"
        ) from error
    return getattr(module, _CLASSES[name])()
