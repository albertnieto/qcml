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
"""A qcml backend that sends circuits to a :class:`~qcml.hardware.Device`."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from qcml.backends.base import Backend, Objective, _check_words, shift_gradient
from qcml.circuits import Circuit
from qcml.circuits.decompose import decompose
from qcml.hardware.device import Device
from qcml.measurement import basis_change, group_qubit_wise, signs

__all__ = ["BudgetError", "HardwareBackend", "JobPlan"]

logger = logging.getLogger(__name__)


class BudgetError(RuntimeError):
    """A job would pass the limit set by the user; nothing was sent."""


@dataclass(frozen=True)
class JobPlan:
    """What is about to be sent.

    Attributes:
        device: Name of the device.
        circuits: Number of circuits.
        shots: Shots per circuit.
        seconds: Rough time on the device, or ``None`` if unknown. It leaves out
            the time waiting in the queue.
        shots_used: Shots this backend has already sent.
        max_total_shots: The limit.
    """

    device: str
    circuits: int
    shots: int
    seconds: float | None
    shots_used: int
    max_total_shots: int

    @property
    def total_shots(self) -> int:
        """Shots of this job over all circuits."""
        return self.circuits * self.shots


def _key(device: str, shots: int, circuits: list) -> str:
    """The same text for the same job, so that it is not paid for twice."""
    parts = [device, str(shots)]
    for circuit in circuits:
        parts.append(str(circuit.n_qubits))
        for name, qubits, *values in circuit.gates:
            parts.append(f"{name}{qubits}")
            parts += [
                np.asarray(v).tobytes().hex() if not isinstance(v, str) else v
                for v in values
            ]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


class HardwareBackend(Backend):
    """Run circuits on a device that only returns counts.

    Copies of a model share this object, so the limit on shots holds for all of
    them together. It holds inside one Python process only.

    Probabilities, expectation values and samples are estimated from shots.
    There is no state vector. Gradients use the parameter-shift rule.

    Args:
        device: The computer.
        shots: Shots per circuit.
        max_total_shots: Stop, with :class:`BudgetError`, before this backend
            sends more shots than this in total. Device time costs money.
        confirm: Called with the :class:`JobPlan` before each job; return
            ``False`` to stop. The plan is also logged.
        job_file: A JSON file that remembers sent jobs. If the program stops
            while waiting, running it again collects the same job and does not
            send it twice. A circuit found in the file is **not run again**:
            delete the file for new measurements.
        poll_seconds: How often to ask whether a job is done.
        timeout: Seconds to wait for a job (``None``: no limit). The job stays
            on the device; with ``job_file`` it can be collected later.

    Raises:
        ValueError: For settings that do not fit.
    """

    counts_only = True

    def __init__(
        self,
        device: Device,
        shots: int = 1024,
        max_total_shots: int = 100_000,
        confirm: Callable[[JobPlan], bool] | None = None,
        job_file: str | os.PathLike | None = None,
        poll_seconds: float = 5.0,
        timeout: float | None = None,
    ):
        if int(shots) != shots or shots < 1:
            raise ValueError(f"shots must be a positive integer, got {shots!r}")
        if max_total_shots < 0 or poll_seconds < 0:
            raise ValueError("max_total_shots and poll_seconds cannot be negative")
        self.device = device
        self.name = device.name
        self.shots = int(shots)
        self.max_total_shots = max_total_shots
        self.confirm = confirm
        self.job_file = None if job_file is None else Path(job_file)
        self.poll_seconds = poll_seconds
        self.timeout = timeout
        self.shots_used = 0
        self._ready: dict[str, list[dict[str, int]]] = {}

    # A copy would start its own count of shots and could pass the limit, so
    # scikit-learn's clone() and copy get this same object.
    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    # ------------------------------------------------------------------ jobs

    def plan(self, n_circuits: int, shots: int | None = None) -> JobPlan:
        """What running ``n_circuits`` circuits would cost, without sending."""
        shots = self.shots if shots is None else shots
        per_shot = self.device.seconds_per_shot
        return JobPlan(
            self.name,
            n_circuits,
            shots,
            None if per_shot is None else n_circuits * shots * per_shot,
            self.shots_used,
            self.max_total_shots,
        )

    def run_counts(
        self, circuits: Sequence[Circuit], shots: int | None = None
    ) -> list[dict[str, int]]:
        """Measure every qubit of each circuit.

        Returns:
            One ``{bits: times}`` per circuit, qubit 0 leftmost.

        Raises:
            BudgetError: If the limit would be passed or ``confirm`` says no.
            RuntimeError: If a job fails.
            TimeoutError: If a job takes longer than ``timeout``.
        """
        circuits = list(circuits)
        shots = self.shots if shots is None else int(shots)
        for circuit in circuits:
            self._require_static(circuit)
            if circuit.n_params:
                raise ValueError("give the parameters of the circuit a value first")
        size = max(1, self.device.max_circuits)
        results: list = []
        for start in range(0, len(circuits), size):
            results += self._run_job(circuits[start : start + size], shots)
        return results

    def _saved(self) -> dict:
        if self.job_file is None or not self.job_file.exists():
            return {}
        return json.loads(self.job_file.read_text(encoding="utf-8"))

    def _save(self, jobs: dict) -> None:
        if self.job_file is None:
            return
        temporary = self.job_file.with_name(self.job_file.name + ".tmp")
        temporary.write_text(json.dumps(jobs, indent=1) + "\n", encoding="utf-8")
        temporary.replace(self.job_file)

    def _run_job(self, circuits: list, shots: int) -> list:
        key = _key(self.name, shots, circuits)
        jobs = self._saved()
        entry = jobs.get(key, {})
        if "counts" in entry:
            return entry["counts"]
        job_id = entry.get("job_id")
        if job_id is None or self.device.status(job_id) == "unknown":
            job_id = self._send(circuits, shots)
            jobs = self._saved()
            jobs[key] = {"job_id": job_id, "device": self.name, "shots": shots}
            self._save(jobs)  # before waiting, so a crash does not lose the job
        start = time.monotonic()
        while (status := self.device.status(job_id)) != "done":
            if status != "waiting":
                jobs.pop(key, None)
                self._save(jobs)
                raise RuntimeError(f"job {job_id} on {self.name} {status}")
            if self.timeout is not None and time.monotonic() - start > self.timeout:
                raise TimeoutError(f"job {job_id} on {self.name} is still waiting")
            time.sleep(self.poll_seconds)
        counts = self.device.counts(job_id)
        if self.job_file is not None:
            jobs[key]["counts"] = counts
            self._save(jobs)
        return counts

    def _send(self, circuits: list, shots: int) -> str:
        plan = self.plan(len(circuits), shots)
        if self.shots_used + plan.total_shots > self.max_total_shots:
            raise BudgetError(
                f"{plan.circuits} circuits of {shots} shots would make "
                f"{self.shots_used + plan.total_shots} shots on {self.name}; the "
                f"limit max_total_shots is {self.max_total_shots}. Nothing was sent."
            )
        logger.info("sending %s", plan)
        if self.confirm is not None and not self.confirm(plan):
            raise BudgetError("confirm() refused the job; nothing was sent")
        job_id = self.device.submit([self.device.compile(c) for c in circuits], shots)
        self.shots_used += plan.total_shots
        return job_id

    # ------------------------------------------------------------ prefetching

    def prefetch(self, circuits: Sequence[Circuit], shots: int | None = None) -> None:
        """Run many circuits in one job now; later requests use these counts.

        Waiting in a queue once is much faster than once per circuit. Each
        result is used one time.
        """
        circuits = list(circuits)
        shots = self.shots if shots is None else int(shots)
        counts = self.run_counts(circuits, shots)
        for circuit, result in zip(circuits, counts, strict=True):
            self._ready.setdefault(_key("", shots, [circuit]), []).append(result)

    def _counts_of(self, circuits: list, shots: int) -> list:
        results: list = [None] * len(circuits)
        missing = []
        for i, circuit in enumerate(circuits):
            waiting = self._ready.get(_key("", shots, [circuit]))
            if waiting:
                results[i] = waiting.pop(0)
            else:
                missing.append(i)
        if missing:
            fresh = self.run_counts([circuits[i] for i in missing], shots)
            for i, counts in zip(missing, fresh, strict=True):
                results[i] = counts
        return results

    # -------------------------------------------------------------- results

    @staticmethod
    def _require_static(circuit: Circuit) -> None:
        if circuit.is_dynamic:
            raise ValueError(
                "a HardwareBackend does not run circuits with measure, reset, set, "
                "if or while"
            )

    @staticmethod
    def _bound(circuit: Circuit, params) -> tuple[list, bool]:
        """One circuit without parameters per batch row."""
        HardwareBackend._require_static(circuit)
        params = np.asarray(circuit.check_params(params), dtype=float)
        if params.ndim == 1:
            return [circuit.bind(params) if circuit.n_params else circuit], False
        return [circuit.bind(row) for row in params], True

    @staticmethod
    def _frequencies(counts: dict, n: int) -> np.ndarray:
        probs = np.zeros(2**n)
        for bits, times in counts.items():
            probs[int(bits, 2)] += times
        return probs / probs.sum()

    @staticmethod
    def _refuse_noise(noise) -> None:
        if noise is not None:
            raise ValueError("a device has its own noise; noise= must be None")

    def state(self, circuit: Circuit, params=None):
        """A device gives no state vector.

        Raises:
            ValueError: Always.
        """
        raise ValueError(
            f"{self.name} returns only counts, not the state; use probabilities, "
            "expectation or sample"
        )

    def _branches(self, circuit, params, noise):
        # density_matrix and bit_probabilities would otherwise be simulated here,
        # on your computer, and look like results of the device.
        raise ValueError(
            f"{self.name} returns only counts; it cannot give a density matrix "
            "or the values of classical bits"
        )

    def probabilities(self, circuit, params=None, qubits=None, noise=None):
        """See :meth:`Backend.probabilities`; estimated from shots."""
        self._refuse_noise(noise)
        n = circuit.n_qubits
        qubits = list(range(n)) if qubits is None else list(qubits)
        if len(set(qubits)) != len(qubits) or any(not 0 <= q < n for q in qubits):
            raise ValueError(f"qubits {qubits} must be distinct and below {n}")
        bound, batched = self._bound(circuit, params)
        rows = []
        for counts in self._counts_of(bound, self.shots):
            probs = self._frequencies(counts, n).reshape((2,) * n)
            rest = tuple(q for q in range(n) if q not in qubits)
            probs = probs.sum(axis=rest) if rest else probs
            kept = sorted(qubits)
            rows.append(probs.transpose([kept.index(q) for q in qubits]).reshape(-1))
        return np.stack(rows) if batched else rows[0]

    def measurement_circuits(self, circuit: Circuit, words: Sequence[str]) -> list:
        """The circuits that are run to measure these Pauli words."""
        terms = [(word, 1.0) for word in words]
        return [
            Circuit(circuit.n_qubits, [*circuit.gates, *basis_change(basis)])
            for basis, _ in group_qubit_wise(terms)
        ]

    def expectations(
        self,
        circuits: Sequence[Circuit],
        words: Sequence[str],
        shots: int | None = None,
    ) -> np.ndarray:
        """Each Pauli word on each circuit, all in one job.

        Words that can be measured together share their shots.

        Returns:
            Shape ``(len(circuits), len(words))``.
        """
        circuits, words = list(circuits), list(words)
        shots = self.shots if shots is None else int(shots)
        values = np.ones((len(circuits), len(words)))  # the identity is always 1
        if not circuits:
            return values
        groups = group_qubit_wise([(word, 1.0) for word in words])
        runs = [m for c in circuits for m in self.measurement_circuits(c, words)]
        counts = iter(self._counts_of(runs, shots)) if runs else iter(())
        for row, circuit in enumerate(circuits):
            for _, terms in groups:
                probs = self._frequencies(next(counts), circuit.n_qubits)
                for word, _ in terms:
                    for column, other in enumerate(words):
                        if other == word:
                            values[row, column] = probs @ signs(word)
        return values

    def expectation(
        self,
        circuit,
        observable,
        params=None,
        noise=None,
        shots=None,
        seed=0,
    ):
        """See :meth:`Backend.expectation`; estimated from shots.

        ``seed`` is not used: a device's results are random.
        """
        self._refuse_noise(noise)
        observable = list(observable)
        _check_words(observable, circuit.n_qubits)
        bound, batched = self._bound(circuit, params)
        values = self.expectations(bound, [w for w, _ in observable], shots)
        total = values @ np.array([c for _, c in observable], dtype=float)
        return total if batched else total[0]

    def overlaps(
        self, circuits1: Sequence[Circuit], circuits2: Sequence[Circuit]
    ) -> np.ndarray:
        r""":math:`|\langle\psi_{2j}|\psi_{1i}\rangle|^2`, for fidelity kernels.

        Each value is the chance of measuring all zeros after circuit ``i`` and
        then circuit ``j`` backwards. If both lists are the same, each pair is
        run once and the diagonal is set to 1.
        """
        circuits1 = [decompose(c) for c in circuits1]
        circuits2 = [decompose(c) for c in circuits2]
        same = len(circuits1) == len(circuits2) and all(
            _key("", 0, [a]) == _key("", 0, [b])
            for a, b in zip(circuits1, circuits2, strict=True)
        )
        pairs = [
            (i, j)
            for i in range(len(circuits1))
            for j in range(len(circuits2))
            if not same or i < j
        ]
        runs = [
            Circuit(
                circuits1[i].n_qubits,
                [*circuits1[i].gates, *circuits2[j].inverse().gates],
            )
            for i, j in pairs
        ]
        matrix = (
            np.eye(len(circuits1))
            if same
            else np.zeros((len(circuits1), len(circuits2)))
        )
        for (i, j), counts in zip(
            pairs, self._counts_of(runs, self.shots), strict=True
        ):
            zeros = "0" * circuits1[i].n_qubits
            matrix[i, j] = counts.get(zeros, 0) / sum(counts.values())
            if same:
                matrix[j, i] = matrix[i, j]
        return matrix

    def sample(self, circuit, params=None, shots=1024, seed=0, noise=None):
        """See :meth:`Backend.sample`.

        The device returns counts only, so the order of the rows is shuffled
        with ``seed``.
        """
        self._refuse_noise(noise)
        if int(shots) != shots or shots < 1:
            raise ValueError(f"shots must be a positive integer, got {shots!r}")
        bound, batched = self._bound(circuit, params)
        rng = np.random.default_rng(seed)
        rows = []
        for counts in self._counts_of(bound, int(shots)):
            bits = np.array(
                [[int(b) for b in key] for key, n in counts.items() for _ in range(n)]
            )
            rows.append(rng.permutation(bits))
        return np.stack(rows) if batched else rows[0]

    # ------------------------------------------------------------- gradients

    def objective(self, circuit, of_state):
        """Needs the state, which a device does not give.

        Raises:
            ValueError: Always.
        """
        raise ValueError(f"{self.name} gives no state; use expectation_objective")

    def expectation_objective(
        self, circuit, observable, noise=None, shots=None, seed=0
    ) -> Objective:
        """See :meth:`Backend.expectation_objective`; noisy, from shots."""
        self._refuse_noise(noise)
        observable = list(observable)

        def measure(bound: Circuit) -> float:
            return float(self.expectation(bound, observable, shots=shots))

        def value(params) -> float:
            return measure(circuit.bind(params))

        def value_and_grad(params) -> tuple[float, np.ndarray]:
            return value(params), shift_gradient(measure, circuit, params)

        return Objective(value, value_and_grad)
