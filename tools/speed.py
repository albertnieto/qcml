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
"""Time every layer: circuit backends and math libraries.

    python tools/speed.py                      # everything, a few minutes
    python tools/speed.py --qubits 4 10        # more qubits
    python tools/speed.py --backends qulacs    # one backend

Each time is measured twice. "first" includes what happens once, such as
compiling or importing; "again" is the same call repeated.
"""

from __future__ import annotations

import argparse
import time
import warnings

import numpy as np

from qcml.backends import get_backend
from qcml.backends.base import Backend
from qcml.bench import run_benchmark
from qcml.circuits import Circuit, Parameter
from qcml.kernels import iqp_embedding_kernel, rbf_kernel
from qcml.models import IQPKernelClassifier, VanillaQNN

BACKENDS = ("none", "pennylane", "qiskit", "cirq", "qutip", "qulacs", "own")


class Own(Backend):
    """Stands for a user's backend: it can only give the state."""

    name = "own"
    simulator = get_backend("qulacs") if __name__ == "__main__" else None

    def state(self, circuit, params=None):
        return self.simulator.state(circuit, params)


def timed(action) -> str:
    """``first / again`` in seconds, or the error."""
    try:
        times = []
        for _ in range(2):
            start = time.perf_counter()
            action()
            times.append(time.perf_counter() - start)
    except Exception as error:  # the table shows what does not work
        return f"{type(error).__name__}: {error}"[:60]
    return f"{times[0]:8.3f} / {times[1]:8.3f}"


def circuit(n: int) -> Circuit:
    layer = [("ry", (q,), Parameter(q)) for q in range(n)]
    layer += [("cx", (q, q + 1)) for q in range(n - 1)]
    return Circuit(n, layer * 3)


def backend_rows(name: str, n: int, steps: int):
    rng = np.random.default_rng(0)
    backend = None if name == "none" else name
    if name == "own":
        backend = Own()
    X = rng.uniform(-1, 1, (20, n))
    y = np.where(X[:, 0] > 0, 1, -1)
    if backend is not None:
        simulator = get_backend(name) if isinstance(backend, str) else backend
        angles = rng.uniform(0, 1, (100, n))
        yield "100 states", timed(lambda: simulator.state(circuit(n), angles))
    yield "kernel matrix 20x20", timed(
        lambda: iqp_embedding_kernel(X, X, backend=backend)
    )
    fitted = IQPKernelClassifier(backend=backend)
    yield "fit kernel model", timed(lambda: fitted.fit(X, y))
    yield "predict kernel model", timed(lambda: fitted.predict(X))
    trained = VanillaQNN(max_steps=steps, batch_size=8, backend=backend)
    yield "fit trained model", timed(lambda: trained.fit(X, y))
    yield "predict trained model", timed(lambda: trained.predict(X))
    yield "benchmark", timed(
        lambda: run_benchmark(
            ["IQPKernelClassifier"],
            ["moons"],
            seeds=[0],
            n_samples=20,
            backend=backend,
        )
    )


def math_rows():
    X = np.random.default_rng(0).uniform(-1, 1, (2000, 20))
    for library in ("numpy", "jax", "torch"):
        yield (
            library,
            timed(lambda lib=library: np.asarray(rbf_kernel(X, X, backend=lib))),
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backends", nargs="+", default=BACKENDS, choices=BACKENDS)
    parser.add_argument("--qubits", type=int, nargs="+", default=[4])
    parser.add_argument("--steps", type=int, default=2, help="training steps")
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore")
    Own.simulator = get_backend("qulacs")

    print("Seconds, first call / again.\n")
    print("| qubits | backend | task | time |\n|---|---|---|---|")
    for n in args.qubits:
        for name in args.backends:
            for task, result in backend_rows(name, n, args.steps):
                print(f"| {n} | {name} | {task} | {result} |", flush=True)
    print("\n| math library | RBF kernel matrix, 2000x2000 |\n|---|---|")
    for library, result in math_rows():
        print(f"| {library} | {result} |")


if __name__ == "__main__":
    main()
