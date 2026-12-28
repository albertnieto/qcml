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

"""M7: quantum kernel matrices measured on a real quantum computer.

One job per kernel measures every pair of points. Rehearse first: without --chip the
script needs no account and uses a simulated device with made-up noise.

    python paper/experiments/hardware.py OUTPUT_DIR
    python paper/experiments/hardware.py OUTPUT_DIR --chip NAME --jobs jobs.json

The account must be saved on this computer (see docs/guides/real-hardware.md).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import common
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from qcml.data.registry import REGISTRY
from qcml.hardware import HardwareBackend, SimulatedDevice
from qcml.kernels.quantum_kernels import separable_kernel, zz_feature_map_kernel
from qcml.noise import NoiseModel

KERNELS = {"Separable kernel": separable_kernel, "ZZ kernel": zz_feature_map_kernel}
WIDTH = 0.3  # the features are standardised and multiplied by this


def device(chip: str | None):
    if chip is None:
        return SimulatedDevice(
            noise=NoiseModel(
                depolarizing=5e-4, two_qubit_depolarizing=5e-3, readout=0.01
            ),
            seed=0,
        )
    from qcml.hardware.ibm import IBMDevice

    if chip == "fake":
        from qiskit_ibm_runtime.fake_provider import FakeManilaV2

        return IBMDevice(FakeManilaV2())
    return IBMDevice(chip)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--chip", help='an IBM chip, or "fake" for an imitation')
    parser.add_argument("--jobs", help="file that remembers the jobs already paid for")
    parser.add_argument("--points", type=int, default=24)
    parser.add_argument("--train", type=int, default=16)
    parser.add_argument("--shots", type=int, default=1000)
    parser.add_argument("--max-seconds", type=float, default=240.0)
    args = parser.parse_args()

    info = REGISTRY["hyperplanes"]
    X, y = info.generator(n_samples=args.points, random_state=0, **info.defaults)
    order = np.random.default_rng(0).permutation(len(y))
    X, y = X[order], y[order]
    X = WIDTH * StandardScaler().fit(X[: args.train]).transform(X)
    pairs = args.points * (args.points - 1) // 2
    machine = device(args.chip)
    planned = [0.0]

    def affordable(plan) -> bool:
        planned[0] += plan.seconds or 0.0
        print(f"job: {plan}; planned in total: {planned[0]:.0f} s", flush=True)
        return planned[0] <= args.max_seconds

    backend = HardwareBackend(
        machine,
        shots=args.shots,
        max_total_shots=len(KERNELS) * pairs * args.shots,
        confirm=affordable,
        job_file=args.jobs,
    )
    rows, values = [], []
    train, test = slice(None, args.train), slice(args.train, None)
    upper = np.triu_indices(args.points, 1)
    for name, kernel in KERNELS.items():
        matrices = {
            "exact": np.asarray(kernel.gram_matrix(X, X)),
            "measured": np.asarray(kernel.gram_matrix(X, X, backend=backend)),
        }
        gap = np.abs(matrices["measured"] - matrices["exact"])[upper]
        scores = {
            f"accuracy_{key}": SVC(kernel="precomputed", C=10)
            .fit(K[train, train], y[train])
            .score(K[test, train], y[test])
            for key, K in matrices.items()
        }
        exact = matrices["exact"][upper]
        rows.append(
            {
                "kernel": name,
                "pairs": pairs,
                "mean_abs_error": gap.mean(),
                "max_abs_error": gap.max(),
                # the average error expected from the number of shots alone
                "shot_noise": np.sqrt(
                    2 / np.pi * exact * (1 - exact) / args.shots
                ).mean(),
                "correlation": np.corrcoef(exact, matrices["measured"][upper])[0, 1],
                **scores,
            }
        )
        print(rows[-1], flush=True)
        values += [
            {"kernel": name, "exact": a, "measured": b}
            for a, b in zip(exact, matrices["measured"][upper], strict=True)
        ]
    name = "hardware" if args.chip not in (None, "fake") else "hardware_rehearsal"
    common.save(values, args.output, f"{name}_values")
    common.save(
        rows,
        args.output,
        name,
        device=getattr(machine, "name", type(machine).__name__),
        shots=args.shots,
        points=args.points,
        train=args.train,
        width=WIDTH,
    )


if __name__ == "__main__":
    main()
