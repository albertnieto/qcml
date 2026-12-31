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

"""M3: time and agreement of quantum kernels across libraries.

Two feature maps (the ZZ map and the IQP map, both with two repeats), one core and all
cores. Every library has to return qcml's values, to 1e-9. Each number of cores is
measured in a new process that is pinned before any library is imported, so that the
threads of every library are pinned too (Linux).

    python paper/experiments/timing.py OUTPUT_DIR [--cores 1 4]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import common
import numpy as np

TOLERANCE = 1e-9


def gates(feature_map, n):
    """One repeat as (gate, qubits, angle); the angle is a function of one column set."""
    out = []
    for q in range(n):
        out.append(("h", (q,), None))
        factor = 2 if feature_map == "zz" else 1
        out.append(("rz", (q,), lambda x, q=q, factor=factor: factor * x[q]))
    for i, j in common.pairs(n):
        if feature_map == "zz":
            angle = lambda x, i=i, j=j: 2 * (np.pi - x[i]) * (np.pi - x[j])  # noqa: E731
        else:
            angle = lambda x, i=i, j=j: x[i] * x[j]  # noqa: E731
        out.append(("rzz", (i, j), angle))
    return out


def qiskit_circuit(feature_map, n):
    from qiskit.circuit.library import zz_feature_map

    if feature_map == "zz":
        return zz_feature_map(n, reps=2)
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector

    x = ParameterVector("x", n)
    circuit = QuantumCircuit(n)
    for _ in range(2):
        for gate, qubits, angle in gates(feature_map, n):
            if gate == "h":
                circuit.h(*qubits)
            else:
                getattr(circuit, gate)(angle(x), *qubits)
    return circuit


def qcml_kernel(feature_map, n):
    from qcml.kernels import iqp_embedding_kernel, zz_feature_map_kernel

    if feature_map == "zz":
        return lambda X: zz_feature_map_kernel.gram_matrix(X, X)
    return lambda X: iqp_embedding_kernel.gram_matrix(X, X, repeats=2)


def pennylane(device):
    """What a careful user would write: one batch of states, then the overlaps."""

    def make(feature_map, n):
        import pennylane as qml

        steps = gates(feature_map, n)

        @qml.qnode(qml.device(device, wires=n))
        def states(X):
            for _ in range(2):
                for gate, qubits, angle in steps:
                    if gate == "h":
                        qml.Hadamard(qubits[0])
                    elif gate == "rz":
                        qml.RZ(angle(X.T), wires=qubits[0])
                    else:
                        qml.IsingZZ(angle(X.T), wires=qubits)
            return qml.state()

        def kernel(X):
            S = np.asarray(states(X))
            return common.overlaps(S, S)

        return kernel

    return make


def qulacs_direct(feature_map, n):
    """One circuit per point with Qulacs itself; its RZ has the opposite sign."""
    import qulacs

    steps = gates(feature_map, n)

    def state(x):
        circuit = qulacs.QuantumCircuit(n)
        for _ in range(2):
            for gate, qubits, angle in steps:
                if gate == "h":
                    circuit.add_H_gate(qubits[0])
                elif gate == "rz":
                    circuit.add_RZ_gate(qubits[0], -angle(x))
                else:
                    circuit.add_CNOT_gate(*qubits)
                    circuit.add_RZ_gate(qubits[1], -angle(x))
                    circuit.add_CNOT_gate(*qubits)
        out = qulacs.QuantumState(n)
        circuit.update_quantum_state(out)
        return out.get_vector()

    def kernel(X):
        S = np.asarray([state(x) for x in X])
        return common.overlaps(S, S)

    return kernel


def qiskit_ml(feature_map, n):
    from qiskit_machine_learning.kernels import FidelityStatevectorKernel

    circuit = qiskit_circuit(feature_map, n)
    return lambda X: FidelityStatevectorKernel(feature_map=circuit).evaluate(X)


def squlearn(executor):
    def make(feature_map, n):
        from squlearn import Executor
        from squlearn.encoding_circuit import QiskitEncodingCircuit
        from squlearn.kernel import FidelityKernel

        circuit = QiskitEncodingCircuit(qiskit_circuit(feature_map, n))
        return lambda X: FidelityKernel(circuit, Executor(executor)).evaluate(X)

    return make


LIBRARIES = {
    "qcml": qcml_kernel,
    "PennyLane (by hand)": pennylane("default.qubit"),
    "PennyLane Lightning (by hand)": pennylane("lightning.qubit"),
    "Qulacs (by hand)": qulacs_direct,
    "Qiskit ML": qiskit_ml,
    "sQUlearn (Qiskit)": squlearn("qiskit"),
    "sQUlearn (PennyLane)": squlearn("pennylane"),
    "sQUlearn (Qulacs)": squlearn("qulacs"),
}


def measure(args, cores: int) -> list[dict]:
    """All libraries, maps and sizes, in a process already pinned to ``cores``."""
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    rows = []
    for feature_map in args.maps:
        reference = {n: qcml_kernel(feature_map, n) for n in args.qubits}
        for name, make in LIBRARIES.items():
            for n in args.qubits:
                kernel, slow = make(feature_map, n), False
                for size in sorted(args.points):
                    row = {
                        "library": name,
                        "map": feature_map,
                        "cores": cores,
                        "qubits": n,
                        "points": size,
                    }
                    if slow:  # a smaller case was already above the limit
                        rows.append(row)
                        continue
                    times, gap = [], 0.0
                    for _ in range(args.repeats + 1):
                        X = rng.uniform(0, np.pi, (size, n))
                        start = time.perf_counter()
                        K = np.asarray(kernel(X))
                        times.append(time.perf_counter() - start)
                        gap = max(gap, float(np.max(np.abs(K - reference[n](X)))))
                        if times[-1] > args.limit:
                            slow = True
                            break
                    if gap > TOLERANCE:
                        raise RuntimeError(f"{name} computes another kernel: {gap:.1e}")
                    later = times[1:] or times
                    row |= {
                        "first_seconds": times[0],
                        "median_seconds": float(np.median(later)),
                        "min_seconds": min(later),
                        "max_seconds": max(later),
                        "repeats": len(later),
                        "max_abs_diff": gap,
                    }
                    rows.append(row)
                    print(
                        f"{row['median_seconds']:9.4f} s  {name}, {feature_map}, "
                        f"{cores} cores, {n} qubits, {size} points",
                        flush=True,
                    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--qubits", type=int, nargs="+", default=[4, 8, 12, 14, 16])
    parser.add_argument("--points", type=int, nargs="+", default=[50])
    parser.add_argument("--maps", nargs="+", default=["zz", "iqp"])
    everything = len(os.sched_getaffinity(0))
    parser.add_argument("--cores", type=int, nargs="+", default=sorted({1, everything}))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--limit", type=float, default=60.0, help="seconds; larger cases are not run"
    )
    parser.add_argument("--part", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.part:  # the child: pinned and limited by its parent
        args.part.write_text(json.dumps(measure(args, args.cores[0])))
        return

    available = sorted(os.sched_getaffinity(0))
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        for cores in args.cores:
            part = Path(folder) / f"{cores}.json"
            limits = {
                name: str(cores)
                for name in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "QULACS_NUM_THREADS",
                    "RAYON_NUM_THREADS",
                )
            }
            os.sched_setaffinity(0, set(available[:cores]))  # the child inherits it
            command = [sys.executable, "-W", "ignore", __file__, str(args.output)]
            command += ["--part", str(part), "--cores", str(cores)]
            command += ["--qubits", *map(str, args.qubits)]
            command += ["--points", *map(str, args.points), "--maps", *args.maps]
            command += ["--repeats", str(args.repeats), "--limit", str(args.limit)]
            subprocess.run(command, check=True, env=os.environ | limits)
            os.sched_setaffinity(0, set(available))
            rows += json.loads(part.read_text())
    common.save(rows, args.output, "timing", limit=args.limit)


if __name__ == "__main__":
    main()
