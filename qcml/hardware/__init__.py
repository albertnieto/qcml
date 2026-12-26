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
"""Run circuits on real quantum computers.

A real computer never gives the state: you send a circuit as a *job*, wait, and
get back *counts*, how often each result was measured in a number of *shots*
(repetitions). :class:`HardwareBackend` turns that into a qcml backend, so
kernels, models and benchmarks can use it.

The devices are :class:`SimulatedDevice` (no account needed),
:class:`~qcml.hardware.ibm.IBMDevice` and
:class:`~qcml.hardware.braket.BraketDevice`.
"""

from qcml.hardware.backend import BudgetError, HardwareBackend, JobPlan
from qcml.hardware.device import Device, SimulatedDevice

__all__ = [
    "BudgetError",
    "Device",
    "HardwareBackend",
    "JobPlan",
    "SimulatedDevice",
]
