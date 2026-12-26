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
"""IBM quantum computers (optional: ``pip install "qcml[ibm]"``).

The circuit is rewritten with Qiskit's compiler to the chip's gates and qubit
connections, and sent through ``qiskit-ibm-runtime``. An IBM Quantum account is
needed for a real chip; Qiskit's *fake* chips work without one (they need
``qiskit-aer``).
"""

from __future__ import annotations

from qiskit import QuantumCircuit
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

from qcml.calibration import noise_model_from_properties
from qcml.circuits import Circuit
from qcml.circuits.decompose import decompose
from qcml.hardware.device import Device
from qcml.noise import NoiseModel

__all__ = ["IBMDevice"]


def _to_qiskit(circuit: Circuit) -> QuantumCircuit:
    """``circuit`` with every qubit measured.

    Qiskit's qubit 0 is the rightmost bit of a result, so qcml's qubit ``q``
    becomes Qiskit's ``n - 1 - q``; result strings then read as in qcml.
    """
    n = circuit.n_qubits
    out = QuantumCircuit(n, n)
    for name, qubits, *values in decompose(circuit).gates:
        wires = [n - 1 - q for q in qubits]
        if name in ("rz", "ry"):
            getattr(out, name)(float(values[0]), *wires)
        elif name == "cx":
            out.cx(*wires)
        elif name == "barrier":
            out.barrier(*wires)
        elif name == "gphase":
            out.global_phase += float(values[0])
        elif name != "delay":
            raise ValueError(f"cannot send {name!r} to an IBM device yet")
    out.barrier()
    out.measure(range(n), range(n))
    return out


class IBMDevice(Device):
    """An IBM chip.

    Args:
        backend: The chip's name, such as ``"ibm_brisbane"``, or a Qiskit
            backend object (for example a fake chip).
        service: A ``QiskitRuntimeService`` with your account, used when
            ``backend`` is a name. Default: the account saved on this computer.
        optimization_level: How hard Qiskit's compiler works, 0 to 3.
        seed_transpiler: Seed of the compiler's choices.
    """

    max_circuits = 300
    seconds_per_shot = 3e-4

    def __init__(
        self,
        backend,
        service=None,
        optimization_level: int = 1,
        seed_transpiler: int = 0,
    ):
        if isinstance(backend, str):
            service = service or QiskitRuntimeService()
            backend = service.backend(backend)
        self.backend = backend
        self.service = service
        self.name = backend.name
        self._compiler = generate_preset_pass_manager(
            backend=backend,
            optimization_level=optimization_level,
            seed_transpiler=seed_transpiler,
        )
        self._jobs: dict = {}

    def compile(self, circuit: Circuit):
        return self._compiler.run(_to_qiskit(circuit))

    def submit(self, compiled: list, shots: int) -> str:
        job = SamplerV2(mode=self.backend).run(compiled, shots=shots)
        self._jobs[job.job_id()] = job
        return job.job_id()

    def _job(self, job_id: str):
        if job_id not in self._jobs and self.service is not None:
            self._jobs[job_id] = self.service.job(job_id)
        return self._jobs.get(job_id)

    def status(self, job_id: str) -> str:
        job = self._job(job_id)
        if job is None:
            return "unknown"
        status = job.status()
        status = str(getattr(status, "name", status)).upper()
        if status == "DONE":
            return "done"
        return "failed" if status in ("ERROR", "CANCELLED") else "waiting"

    def counts(self, job_id: str) -> list[dict[str, int]]:
        return [result.data.c.get_counts() for result in self._job(job_id).result()]

    def noise_model(self, qubits=None) -> NoiseModel:
        """The chip's measured errors, for simulating it with qcml.

        See :func:`qcml.calibration.noise_model_from_properties`.

        Raises:
            ValueError: If the chip reports no properties (fake chips may not).
        """
        properties = getattr(self.backend, "properties", lambda: None)()
        if properties is None:
            raise ValueError(f"{self.name} reports no properties")
        return noise_model_from_properties(properties.to_dict(), qubits)
