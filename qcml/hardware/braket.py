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
"""Amazon Braket (optional: ``pip install "qcml[braket]"``).

Braket reaches quantum computers of several makers. Without an AWS account,
its local simulator runs on your own computer. Braket's service rewrites the
circuit to the chosen machine's gates and connections.
"""

from __future__ import annotations

from braket.circuits import Circuit as BraketCircuit
from braket.devices import LocalSimulator

from qcml.circuits import Circuit
from qcml.circuits.decompose import decompose
from qcml.hardware.device import Device

__all__ = ["BraketDevice"]


def _to_braket(circuit: Circuit) -> BraketCircuit:
    """``circuit`` in Braket's form; qubit 0 is leftmost in both."""
    out = BraketCircuit()
    for q in range(circuit.n_qubits):
        out.i(q)  # Braket only measures qubits that have a gate
    for name, qubits, *values in decompose(circuit).gates:
        if name in ("rz", "ry"):
            getattr(out, name)(qubits[0], float(values[0]))
        elif name == "cx":
            out.cnot(*qubits)
        elif name not in ("gphase", "barrier", "delay"):  # these cannot be seen
            raise ValueError(f"cannot send {name!r} to Braket yet")
    return out


class BraketDevice(Device):
    """A Braket machine or simulator.

    Args:
        device: For a real machine, ``braket.aws.AwsDevice(arn)``. Default: the
            local simulator.
    """

    def __init__(self, device=None):
        self.device = device or LocalSimulator()
        self.name = f"braket:{self.device.name}"
        self._tasks: dict = {}

    def compile(self, circuit: Circuit):
        return _to_braket(circuit)

    def submit(self, compiled: list, shots: int) -> str:
        ids = []
        for circuit in compiled:
            task = self.device.run(circuit, shots=shots)
            self._tasks[task.id] = task
            ids.append(task.id)
        return ",".join(ids)

    def _task(self, task_id: str):
        if task_id not in self._tasks and task_id.startswith("arn:"):
            from braket.aws import AwsQuantumTask

            self._tasks[task_id] = AwsQuantumTask(arn=task_id)
        return self._tasks.get(task_id)

    def status(self, job_id: str) -> str:
        tasks = [self._task(i) for i in job_id.split(",")]
        if any(task is None for task in tasks):
            return "unknown"
        states = {task.state() for task in tasks}
        if states & {"FAILED", "CANCELLED"}:
            return "failed"
        return "done" if states == {"COMPLETED"} else "waiting"

    def counts(self, job_id: str) -> list[dict[str, int]]:
        return [
            dict(self._task(i).result().measurement_counts) for i in job_id.split(",")
        ]
