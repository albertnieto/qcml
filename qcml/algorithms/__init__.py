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
from qcml.algorithms.arithmetic import (
    cuccaro_adder_circuit,
    draper_adder_circuit,
    modular_adder_circuit,
    modular_multiplication_circuit,
)
from qcml.algorithms.autoencoder import QuantumAutoencoder, autoencoder_circuit
from qcml.algorithms.block_encoding import BlockEncoding, block_encode
from qcml.algorithms.born_machine import (
    QuantumCircuitBornMachine,
    born_circuit,
    chow_liu_tree,
)
from qcml.algorithms.chemistry import (
    MolecularIntegrals,
    excitations,
    hartree_fock_circuit,
    hydrogen_integrals,
    molecular_hamiltonian,
    qubit_operator,
    uccsd_circuit,
)
from qcml.algorithms.diagnostics import (
    entangling_capability,
    expressibility,
    gradient_variance,
    meyer_wallach,
    random_layered_circuit,
)
from qcml.algorithms.linear_systems import (
    HHLResult,
    VQLSResult,
    hhl,
    hhl_circuit,
    ising_linear_system,
    layered_ansatz,
    vqls,
    vqls_hadamard_cost,
)
from qcml.algorithms.natural_gradient import metric_tensor
from qcml.algorithms.phase_estimation import (
    PhaseEstimationResult,
    iterative_phase_estimation_circuit,
    phase_estimation,
    phase_estimation_circuit,
    qft,
)
from qcml.algorithms.qaoa import QAOAResult, qaoa, qaoa_circuit
from qcml.algorithms.qsvt import qsp_phases, qsvt_circuit
from qcml.algorithms.qubitization import qubitization_walk
from qcml.algorithms.reservoir import QuantumReservoir
from qcml.algorithms.shor import (
    OrderResult,
    factor,
    order_finding,
    order_finding_circuit,
    order_from_measurement,
)
from qcml.algorithms.sqd import SQDResult, recover_configurations, sqd
from qcml.algorithms.ssvqe import SSVQEResult, ssvqe
from qcml.algorithms.state_preparation import (
    dicke_circuit,
    ghz_circuit,
    state_preparation_circuit,
    uniform_circuit,
    w_circuit,
)
from qcml.algorithms.subspace import (
    QSCIResult,
    SubspaceResult,
    excitation_operators,
    krylov_overlap_circuit,
    qsci,
    quantum_krylov,
    solve_subspace,
    subspace_expansion,
)
from qcml.algorithms.surrogate import (
    FourierSurrogate,
    RandomFourierSurrogate,
    circuit_frequencies,
    fourier_surrogate,
)
from qcml.algorithms.time_evolution import qdrift_circuit, trotter_circuit
from qcml.algorithms.variational_time import (
    EvolutionResult,
    variational_imaginary_time,
    variational_real_time,
)
from qcml.algorithms.vqd import VQDResult, vqd
from qcml.algorithms.vqe import VQEResult, vqe
from qcml.algorithms.walks import (
    WalkResult,
    coined_walk,
    coined_walk_circuit,
    continuous_walk,
    szegedy_walk_circuit,
)

__all__ = [
    "SQDResult",
    "recover_configurations",
    "sqd",
    "AdaptVQEResult",
    "AmplificationResult",
    "AmplitudeEstimationResult",
    "BlockEncoding",
    "EvolutionResult",
    "FourierSurrogate",
    "HHLResult",
    "MolecularIntegrals",
    "OrderResult",
    "PhaseEstimationResult",
    "QAOAResult",
    "QSCIResult",
    "QuantumAutoencoder",
    "QuantumCircuitBornMachine",
    "QuantumReservoir",
    "RandomFourierSurrogate",
    "SSVQEResult",
    "SubspaceResult",
    "VQDResult",
    "VQEResult",
    "VQLSResult",
    "WalkResult",
    "adapt_vqe",
    "amplitude_amplification",
    "amplitude_amplification_circuit",
    "amplitude_estimation",
    "autoencoder_circuit",
    "block_encode",
    "born_circuit",
    "chow_liu_tree",
    "circuit_frequencies",
    "coined_walk",
    "coined_walk_circuit",
    "continuous_walk",
    "cuccaro_adder_circuit",
    "dicke_circuit",
    "draper_adder_circuit",
    "entangling_capability",
    "excitation_operators",
    "excitations",
    "expressibility",
    "factor",
    "fourier_surrogate",
    "ghz_circuit",
    "gradient_variance",
    "grover",
    "hardware_efficient",
    "hartree_fock_circuit",
    "hhl",
    "hhl_circuit",
    "hydrogen_integrals",
    "ising_linear_system",
    "iterative_phase_estimation_circuit",
    "krylov_overlap_circuit",
    "layered_ansatz",
    "metric_tensor",
    "meyer_wallach",
    "modular_adder_circuit",
    "modular_multiplication_circuit",
    "molecular_hamiltonian",
    "order_finding",
    "order_finding_circuit",
    "order_from_measurement",
    "phase_estimation",
    "phase_estimation_circuit",
    "phase_oracle",
    "qaoa",
    "qaoa_circuit",
    "qdrift_circuit",
    "qft",
    "qsci",
    "qsp_phases",
    "qsvt_circuit",
    "quantum_krylov",
    "qubit_operator",
    "qubit_pool",
    "qubitization_walk",
    "random_layered_circuit",
    "solve_subspace",
    "ssvqe",
    "state_preparation_circuit",
    "subspace_expansion",
    "szegedy_walk_circuit",
    "trotter_circuit",
    "uccsd_circuit",
    "uniform_circuit",
    "variational_imaginary_time",
    "variational_real_time",
    "vqd",
    "vqe",
    "vqls",
    "vqls_hadamard_cost",
    "w_circuit",
]
