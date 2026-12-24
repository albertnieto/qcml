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

"""A small state-vector simulator with NumPy, JAX and PyTorch backends.

.. deprecated:: 0.2.1
    This module will be removed in qcml 1.0. Use PennyLane instead.
"""

import warnings

from .backend import SUPPORTED_BACKENDS, current_backend, get_backend, set_backend
from .circuit import QuantumCircuit
from .gates import GATES
from .simulator import QuantumSimulator

# FutureWarning, not DeprecationWarning: users see it by default.
warnings.warn(
    "qcml.simulator is deprecated and will be removed in qcml 1.0. "
    "Use PennyLane (https://pennylane.ai) instead.",
    FutureWarning,
    stacklevel=2,
)

__all__ = [
    "GATES",
    "SUPPORTED_BACKENDS",
    "QuantumCircuit",
    "QuantumSimulator",
    "current_backend",
    "get_backend",
    "set_backend",
]
