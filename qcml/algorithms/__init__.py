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

"""Quantum algorithms, written against the backend interface of qcml."""

from qcml.algorithms.amplitude import (
    AmplificationResult,
    AmplitudeEstimationResult,
    amplitude_amplification,
    amplitude_amplification_circuit,
    amplitude_estimation,
    grover,
    phase_oracle,
)
from qcml.algorithms.ansatz import hardware_efficient
from qcml.algorithms.phase_estimation import (
    PhaseEstimationResult,
    iterative_phase_estimation_circuit,
    phase_estimation,
    phase_estimation_circuit,
    qft,
)
from qcml.algorithms.qaoa import QAOAResult, qaoa, qaoa_circuit
from qcml.algorithms.time_evolution import qdrift_circuit, trotter_circuit
from qcml.algorithms.vqd import VQDResult, vqd
from qcml.algorithms.vqe import VQEResult, vqe

__all__ = [
    "AmplificationResult",
    "AmplitudeEstimationResult",
    "PhaseEstimationResult",
    "QAOAResult",
    "VQDResult",
    "VQEResult",
    "amplitude_amplification",
    "amplitude_amplification_circuit",
    "amplitude_estimation",
    "grover",
    "hardware_efficient",
    "iterative_phase_estimation_circuit",
    "phase_estimation",
    "phase_estimation_circuit",
    "phase_oracle",
    "qdrift_circuit",
    "qft",
    "trotter_circuit",
    "qaoa",
    "qaoa_circuit",
    "vqd",
    "vqe",
]
