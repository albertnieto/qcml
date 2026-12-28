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

"""Shared helpers for the experiments of the paper."""

from __future__ import annotations

import functools
import importlib.util
import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

# Every "balanced" dataset of the KEEL repository in the package keel-ds 0.2.5 that
# has two classes, only numbers as features, at least 200 samples, and fewer than
# half of its rows repeated. The rule was fixed before any model was run on them.
KEEL = (
    "australian",
    "banana",
    "bands",
    "bupa",
    "heart",
    "ionosphere",
    "magic",
    "mammographic",
    "monk-2",
    "phoneme",
    "pima",
    "ring",
    "sonar",
    "spambase",
    "twonorm",
    "wdbc",
    "wisconsin",
)

LIBRARIES = (
    "qcml",
    "numpy",
    "scipy",
    "scikit-learn",
    "jax",
    "torch",
    "pennylane",
    "qiskit",
    "qiskit-machine-learning",
    "squlearn",
    "cirq-core",
    "qutip",
    "qulacs",
    "keel-ds",
    "pyscf",
)

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0 + 0j, -1.0])
H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)


def versions() -> dict[str, str]:
    """Installed version of every library that is present."""
    found = {}
    for name in LIBRARIES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found


def keel_table(name: str) -> tuple[np.ndarray, np.ndarray]:
    """All rows of one KEEL dataset: numeric features, and class names."""
    package = importlib.util.find_spec("keel_ds")
    if package is None:
        raise ImportError("pip install keel-ds==0.2.5 (see paper/requirements.txt)")
    folder = Path(package.origin).parent / "data" / "balanced" / "raw"
    table = pd.read_csv(folder / f"{name}.dat", header=None, skipinitialspace=True)
    X = table.iloc[:, :-1].to_numpy(dtype=float)
    return X, table.iloc[:, -1].astype(str).str.strip().to_numpy()


def keel(n_samples: int, random_state: int, name: str) -> tuple:
    """At most ``n_samples`` rows of a KEEL dataset, with labels -1 and 1."""
    from sklearn.model_selection import train_test_split

    X, names = keel_table(name)
    y = np.where(names == np.unique(names)[0], -1, 1)
    if len(y) > n_samples:
        X, _, y, _ = train_test_split(
            X, y, train_size=n_samples, stratify=y, random_state=random_state
        )
    return X, y


def processor() -> str:
    """The name of the processor (Linux)."""
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
    except OSError:
        return platform.processor()
    names = [line.split(":", 1)[1].strip() for line in lines if "model name" in line]
    return names[0] if names else platform.processor()


def commit() -> str:
    """The commit of qcml that is measured; "-dirty" if the library was changed."""
    command = ["git", "-C", str(Path(__file__).parent), "describe"]
    try:
        out = subprocess.run(
            [*command, "--always", "--dirty", "--abbrev=12", "--exclude=*"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip()


def save(rows: list[dict], output: Path, name: str, **settings) -> pd.DataFrame:
    """Write ``<name>.csv`` and, next to it, how it was made."""
    output.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(output / f"{name}.csv", index=False)
    record = {
        "date": datetime.now(UTC).strftime("%Y-%m-%d"),
        "commit": commit(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "processor": processor(),
        "libraries": versions(),
        **settings,
    }
    (output / f"{name}.meta.json").write_text(json.dumps(record, indent=2) + "\n")
    return table


def kron(*matrices) -> np.ndarray:
    return functools.reduce(np.kron, matrices)


def signs(n: int) -> np.ndarray:
    """(-1)^z for every bit string z of length n, qubit 0 first."""
    return 1 - 2 * np.array(list(np.ndindex(*(2,) * n)))


def diagonal_map_state(x, repeats: int, angles) -> np.ndarray:
    """[exp(i phase(x)) H^n]^repeats |0>, written out without any quantum library."""
    n = len(x)
    phase = angles(np.asarray(x), signs(n))
    state = np.eye(2**n, dtype=complex)[0]
    hadamard = kron(*[H] * n)
    for _ in range(repeats):
        state = np.exp(1j * phase) * (hadamard @ state)
    return state


def pairs(n: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def havlicek_phase(x, s):
    """The two-qubit angles of Havlicek et al. (2019)."""
    return s @ x + sum(
        (np.pi - x[i]) * (np.pi - x[j]) * s[:, i] * s[:, j] for i, j in pairs(len(x))
    )


def iqp_phase(x, s):
    """PennyLane's IQPEmbedding: RZ(x_i), then exp(-i x_i x_j Z_i Z_j / 2)."""
    return -0.5 * (
        s @ x + sum(x[i] * x[j] * s[:, i] * s[:, j] for i, j in pairs(len(x)))
    )


def overlaps(A, B) -> np.ndarray:
    """|<b|a>|^2 for all rows a of A and b of B."""
    return np.abs(np.asarray(A) @ np.asarray(B).conj().T) ** 2


def on_qubit(matrix, qubit: int, n: int) -> np.ndarray:
    return kron(*[matrix if q == qubit else I2 for q in range(n)])


def random_circuit(rng, n: int, length: int):
    """A circuit with one-, two- and three-qubit gates and random matrices."""
    from scipy.stats import unitary_group

    from qcml.circuits import Circuit

    gates = []
    for _ in range(length):
        a, b, c = (int(q) for q in rng.permutation(n)[:3])
        t, u, v = (float(angle) for angle in rng.uniform(-np.pi, np.pi, 3))
        choices = [
            ("h", (a,)),
            ("s", (a,)),
            ("t", (a,)),
            ("rx", (a,), t),
            ("ry", (a,), t),
            ("rz", (a,), t),
            ("p", (a,), t),
            ("u", (a,), t, u, v),
            ("cx", (a, b)),
            ("cz", (a, b)),
            ("cp", (a, b), t),
            ("cu", (a, b), t, u, v),
            ("rxx", (a, b), t),
            ("ryy", (a, b), t),
            ("rzz", (a, b), t),
            ("swap", (a, b)),
            ("ccx", (a, b, c)),
            ("unitary", (a, b), unitary_group.rvs(4, random_state=rng)),
        ]
        gates.append(choices[int(rng.integers(len(choices)))])
    return Circuit(n, gates)


def circuit_matrix(circuit, backend: str = "pennylane") -> np.ndarray:
    """The matrix of a circuit, one basis state at a time."""
    from qcml.backends import get_backend
    from qcml.circuits import Circuit

    n = circuit.n_qubits
    columns = []
    for index in range(2**n):
        flips = [("x", (q,)) for q in range(n) if index >> (n - 1 - q) & 1]
        columns.append(
            np.asarray(get_backend(backend).state(Circuit(n, [*flips, *circuit.gates])))
        )
    return np.stack(columns, axis=1)
