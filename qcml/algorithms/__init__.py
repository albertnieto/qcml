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

from qcml.algorithms.adapt import AdaptVQEResult, adapt_vqe, qubit_pool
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
from qcml.algorithms.ssvqe import SSVQEResult, ssvqe
from qcml.algorithms.time_evolution import qdrift_circuit, trotter_circuit
from qcml.algorithms.variational_time import (
    EvolutionResult,
    variational_imaginary_time,
    variational_real_time,
)
from qcml.algorithms.vqd import VQDResult, vqd
from qcml.algorithms.vqe import VQEResult, vqe

__all__ = [
    "AdaptVQEResult",
    "AmplificationResult",
    "AmplitudeEstimationResult",
    "EvolutionResult",
    "PhaseEstimationResult",
    "QAOAResult",
    "SSVQEResult",
    "VQDResult",
    "VQEResult",
    "adapt_vqe",
    "amplitude_amplification",
    "amplitude_amplification_circuit",
    "amplitude_estimation",
    "grover",
    "hardware_efficient",
    "iterative_phase_estimation_circuit",
    "phase_estimation",
    "phase_estimation_circuit",
    "phase_oracle",
    "qaoa",
    "qaoa_circuit",
    "qdrift_circuit",
    "qft",
    "qubit_pool",
    "ssvqe",
    "trotter_circuit",
    "variational_imaginary_time",
    "variational_real_time",
    "vqd",
    "vqe",
]
