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

"""Quantum machine learning: the kernels and models of qcml.

``from qcml.qml import kernels, models`` gives the same modules as
``qcml.kernels`` and ``qcml.models``; old imports keep working.
"""

from importlib import import_module

__all__ = ["kernels", "models"]


def __getattr__(name: str):
    if name in __all__:
        return import_module(f"qcml.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
