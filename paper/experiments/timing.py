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

"""M3: time to compute one kernel matrix, for the same feature map in several libraries.

Every library computes exact state vectors of the ZZ feature map (two layers, all pairs)
and the matrix of all overlaps. The time of a library counts only if its matrix equals
the one of qcml. Data are new in every repeat, so no cache can help. The first call is
reported apart, because it includes compiling. Everything runs on one CPU core.

    python paper/experiments/timing.py OUTPUT_DIR     # needs paper/requirements.txt
"""

from __future__ import annotations

import argparse
import os
import time
import warnings
from pathlib import Path

import common
import numpy as np

TOLERANCE = 1e-9


def qcml_kernel(n):
    from qcml.kernels import zz_feature_map_kernel

    return lambda X: zz_feature_map_kernel.gram_matrix(X, X)


def plain_pennylane(n):
    """What a careful user would write: one batch of states, then the overlaps."""
    import pennylane as qml

    pairs = common.pairs(n)

    @qml.qnode(qml.device("default.qubit", wires=n))
    def states(X):
        for _ in range(2):
            for q in range(n):
                qml.Hadamard(q)
                qml.RZ(2 * X[:, q], wires=q)
            for i, j in pairs:
                angle = 2 * (np.pi - X[:, i]) * (np.pi - X[:, j])
                qml.IsingZZ(angle, wires=(i, j))
        return qml.state()

    def kernel(X):
        S = np.asarray(states(X))
        return common.overlaps(S, S)

    return kernel


def qiskit_ml(n):
    from qiskit.circuit.library import zz_feature_map
    from qiskit_machine_learning.kernels import FidelityStatevectorKernel

    circuit = zz_feature_map(n, reps=2)
    return lambda X: FidelityStatevectorKernel(feature_map=circuit).evaluate(X)


def squlearn(executor):
    def make(n):
        from qiskit.circuit.library import zz_feature_map
        from squlearn import Executor
        from squlearn.encoding_circuit import QiskitEncodingCircuit
        from squlearn.kernel import FidelityKernel

        circuit = QiskitEncodingCircuit(zz_feature_map(n, reps=2))
        return lambda X: FidelityKernel(circuit, Executor(executor)).evaluate(X)

    return make


LIBRARIES = {
    "qcml": qcml_kernel,
    "PennyLane (by hand)": plain_pennylane,
    "Qiskit ML": qiskit_ml,
    "sQUlearn (Qiskit)": squlearn("qiskit"),
    "sQUlearn (PennyLane)": squlearn("pennylane"),
    "sQUlearn (Qulacs)": squlearn("qulacs"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--qubits", type=int, nargs="+", default=[4, 8, 12, 14, 16])
    parser.add_argument("--points", type=int, nargs="+", default=[50])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--limit", type=float, default=60.0, help="seconds; larger cases are not run"
    )
    args = parser.parse_args()
    os.sched_setaffinity(0, {0})  # Linux; before any library starts its threads
    warnings.filterwarnings("ignore")

    rng = np.random.default_rng(0)
    rows = []
    reference = {n: qcml_kernel(n) for n in args.qubits}
    for name, make in LIBRARIES.items():
        for n in args.qubits:
            kernel, slow = make(n), False
            for size in sorted(args.points):
                row = {"library": name, "qubits": n, "points": size}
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
                    f"{row['median_seconds']:9.4f} s  {name}, {n} qubits, {size} points",
                    flush=True,
                )
    common.save(rows, args.output, "timing", cores=1, limit=args.limit)


if __name__ == "__main__":
    main()
