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

"""M2: does the same circuit give the same numbers on all six backends?

python paper/experiments/backends.py OUTPUT_DIR
"""

from __future__ import annotations

import argparse
from pathlib import Path

import common
import numpy as np

OTHERS = ("qcml", "qiskit", "cirq", "qutip", "qulacs")


def difference(circuit, other=None, backend="qiskit") -> tuple[float, int]:
    """Largest difference to PennyLane, and how many numbers were compared."""
    from qcml.backends import get_backend

    a = np.asarray(get_backend("pennylane").state(circuit))
    b = np.asarray(get_backend(backend).state(other or circuit))
    if other is not None:  # OpenQASM text may change the global phase
        b = b * np.exp(1j * np.angle(np.vdot(b, a)))
    return float(np.max(np.abs(a - b))), a.size


def main() -> int:
    from qcml import algorithms as alg
    from qcml.circuits import Circuit, from_openqasm3, to_openqasm3
    from qcml.problems import maxcut, transverse_field_ising

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--circuits", type=int, default=100)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    random = [common.random_circuit(rng, 5, 40) for _ in range(args.circuits)]
    ansatz = alg.hardware_efficient(4, layers=3)
    cost = maxcut([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])

    def scrambled(circuit):
        """The circuit after a random one, so that every basis state matters."""
        n = circuit.n_qubits
        return Circuit(n, [*common.random_circuit(rng, n, 30).gates, *circuit.gates])

    # The comparison must notice an error: change one angle by a tiny amount.
    wrong = Circuit(5, [*random[0].gates, ("rx", (0,), 1e-6)])
    if difference(random[0], wrong)[0] < 1e-9:
        raise RuntimeError("the comparison does not see a changed circuit")

    groups = {
        f"random circuits ({args.circuits})": [(c, None) for c in random],
        "random circuits through OpenQASM 3": [
            (c, from_openqasm3(to_openqasm3(c))) for c in random
        ],
        "hardware-efficient ansatz": [
            (scrambled(ansatz.bind(rng.uniform(-3, 3, ansatz.n_params))), None)
        ],
        "QAOA, 3 layers": [
            (scrambled(alg.qaoa_circuit(cost, 3).bind(rng.uniform(-3, 3, 6))), None)
        ],
        "Trotter evolution": [
            (scrambled(alg.trotter_circuit(transverse_field_ising(4), 1.0, 5, 2)), None)
        ],
        "quantum Fourier transform": [(scrambled(alg.qft(5)), None)],
        "Dicke state": [(scrambled(alg.dicke_circuit(5, 2)), None)],
    }
    rows = []
    for name, cases in groups.items():
        for backend in OTHERS:
            results = [difference(*case, backend) for case in cases]
            rows.append(
                {
                    "name": name,
                    "backend": backend,
                    "n_values": sum(size for _, size in results),
                    "max_abs_diff": max(gap for gap, _ in results),
                }
            )
            print(f"{rows[-1]['max_abs_diff']:9.1e}  {name}, {backend}", flush=True)
    table = common.save(rows, args.output, "backends", seed=0)
    return bool((table["max_abs_diff"] > 1e-9).any())


if __name__ == "__main__":
    raise SystemExit(main())
