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
"""Cross-architecture benchmark: the same workloads on every machine, then compared.

Run it on each computer you care about (Apple chip, Intel Mac, Linux x86-64 or ARM,
Windows, a machine with a GPU), copy the ``result.json`` files to one place and merge
them::

    python -m qcml.bench.crossarch run --output results/this-machine
    python -m qcml.bench.crossarch compare results/*/result.json

Two questions are answered: **how fast** is each operation here, and do all machines
**agree** on the numbers (they must, up to rounding). The design, the method and its
limits are in ``design/cross-arch-harness.md`` and ``docs/guides/cross-architecture.md``.

Every case runs in a fresh process with the thread limits in its environment, so a
crash or a hang loses one case, not the run. Results are written to a checkpoint after
each case; ``--resume`` continues an interrupted run.
"""

from __future__ import annotations

import argparse
import fnmatch
import gc
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qcml.bench.machine import (
    describe_machine,
    load_per_core,
    machine_label,
    pinned_cores,
    thread_environment,
)

__all__ = [
    "CASES",
    "SCHEMA",
    "SIZES",
    "Case",
    "Comparison",
    "Settings",
    "Skip",
    "Workload",
    "compare_results",
    "load_results",
    "main",
    "measure",
    "run_suite",
    "select_cases",
    "time_statistics",
]

#: The version of the result file format. A new major number means an incompatible file.
SCHEMA = "qcml-crossarch/1"

#: Load per core above which a machine is called busy: other programs steal time.
BUSY_LOAD = 0.25

#: Problem sizes of every case, from a smoke test to a long measurement.
SIZES = ("tiny", "small", "medium", "large")

_RESULT_MARK = "QCML_CROSSARCH_RESULT "
_DONE = ("ok", "skipped")  # finished cases are not run again by --resume


# --------------------------------------------------------------------------- #
# Settings, cases and workloads
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Settings:
    """How a run is made. Two results are comparable when these agree.

    Attributes:
        size: One of :data:`SIZES`.
        threads: Threads every library may use; ``None`` leaves the library defaults
            (all cores).
        repeats: Most timed calls per case.
        warmup: Calls made and thrown away after the first call.
        budget: Seconds of timed calls after which a case stops early.
        timeout: Seconds of wall time after which a case's process is killed.
        seed: Seed of the random data.
    """

    size: str = "small"
    threads: int | None = 1
    repeats: int = 7
    warmup: int = 1
    budget: float = 20.0
    timeout: float = 900.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.size not in SIZES:
            raise ValueError(f"size must be one of {SIZES}, got {self.size!r}")
        thread_environment(self.threads)  # validates
        if self.repeats < 1 or self.warmup < 0:
            raise ValueError("repeats must be at least 1 and warmup at least 0")
        if self.budget <= 0 or self.timeout <= 0:
            raise ValueError("budget and timeout must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Settings:
        return cls(**data)


class Skip(Exception):
    """Raised by a case that cannot run here; the message says why."""


@dataclass
class Workload:
    """What a case hands to the timer.

    Attributes:
        run: The timed call. It must finish all asynchronous work (see
            ``jax.block_until_ready``), and may be called many times.
        digest: Turns the result of ``run`` into a few floats that summarise it.
            They are compared across machines, so they must not depend on the sign
            of an eigenvector or the order of equal values.
        work: Amount of work in one call, in the unit of ``unit`` times its time.
        unit: Name of the rate, such as ``"GFLOP/s"``.
        info: Extra facts to record, such as the device.
    """

    run: Callable[[], Any]
    digest: Callable[[Any], dict[str, float]]
    work: float | None = None
    unit: str = ""
    info: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Case:
    """One benchmark: a name, what it needs, its sizes and how to build it.

    Attributes:
        name: Dotted name; ``--cases "sim.*"`` selects a family.
        summary: One line for ``list``.
        requires: Importable modules; the case is skipped if one is missing.
        sizes: Parameters for each size in :data:`SIZES`.
        build: ``build(params, settings)`` makes the data (not timed) and returns
            a :class:`Workload`. It raises :class:`Skip` when the machine cannot run it.
        tolerance: Largest allowed scaled difference of a digest between machines
            (see :func:`compare_results`).
    """

    name: str
    summary: str
    requires: tuple[str, ...]
    sizes: dict[str, dict[str, int]]
    build: Callable[[dict[str, int], Settings], Workload]
    tolerance: float = 1e-9


def _sizes(**by_size: dict[str, int]) -> dict[str, dict[str, int]]:
    missing = set(SIZES) - set(by_size)
    if missing:
        raise ValueError(f"missing sizes: {sorted(missing)}")
    return by_size


def _need(*modules: str) -> None:
    for module in modules:
        try:
            found = importlib.util.find_spec(module)
        except (ImportError, ValueError):
            found = None
        if found is None:
            raise Skip(f"{module} is not installed")


def _finite(values: dict[str, float]) -> dict[str, float]:
    out = {key: float(value) for key, value in values.items()}
    bad = [key for key, value in out.items() if not math.isfinite(value)]
    if bad:
        raise ArithmeticError(f"the digest has non-finite values: {bad}")
    return out


# --------------------------------------------------------------------------- #
# The cases
# --------------------------------------------------------------------------- #


def _blas_matmul(params, settings) -> Workload:
    import numpy as np

    n = params["n"]
    rng = np.random.default_rng(settings.seed)
    a, b = rng.standard_normal((n, n)), rng.standard_normal((n, n))
    return Workload(
        run=lambda: a @ b,
        digest=lambda c: {
            "frobenius_per_n": np.linalg.norm(c) / n,
            "trace_per_n": np.trace(c) / n,
        },
        work=2 * n**3 / 1e9,
        unit="GFLOP/s",
    )


def _blas_eigvalsh(params, settings) -> Workload:
    import numpy as np

    n = params["n"]
    a = np.random.default_rng(settings.seed).standard_normal((n, n))
    symmetric = (a + a.T) / 2
    return Workload(
        run=lambda: np.linalg.eigvalsh(symmetric),
        digest=lambda w: {
            "sum_per_n": w.sum() / n,
            "largest": w[-1],
            "smallest": w[0],
        },
    )


def _rbf_data(params, settings):
    import numpy as np

    rng = np.random.default_rng(settings.seed)
    return rng.uniform(-1, 1, (params["points"], params["features"]))


def _gram_digest(K) -> dict[str, float]:
    import numpy as np

    K = np.asarray(K, dtype=float)
    return {"mean": K.mean(), "corner": K[0, -1], "min": K.min()}


def _rbf_numpy(params, settings) -> Workload:
    from qcml.kernels import rbf_kernel

    X = _rbf_data(params, settings)
    return Workload(
        run=lambda: rbf_kernel(X, X, backend="numpy"),
        digest=_gram_digest,
        work=params["points"] ** 2 / 1e6,
        unit="M entries/s",
    )


def _rbf_jax_cpu(params, settings) -> Workload:
    import jax

    from qcml.kernels import rbf_kernel

    X = _rbf_data(params, settings)
    cpu = jax.devices("cpu")[0]

    def run():
        with jax.default_device(cpu):
            return jax.block_until_ready(rbf_kernel(X, X, backend="jax"))

    return Workload(
        run=run,
        digest=_gram_digest,
        work=params["points"] ** 2 / 1e6,
        unit="M entries/s",
        info={"device": str(cpu), "x64": bool(jax.config.jax_enable_x64)},
    )


def _rbf_torch_cpu(params, settings) -> Workload:
    import torch

    from qcml.kernels import rbf_kernel

    if settings.threads is not None:
        torch.set_num_threads(settings.threads)
    X = torch.as_tensor(_rbf_data(params, settings))
    return Workload(
        run=lambda: rbf_kernel(X, X, backend="torch"),
        digest=lambda K: _gram_digest(K.numpy()),
        work=params["points"] ** 2 / 1e6,
        unit="M entries/s",
        info={"threads": int(torch.get_num_threads())},
    )


def _layered_circuit(n: int, layers: int):
    """Layers of ``ry``, ``rz`` and a ring of ``cx``: the circuit of docs/guides/speed.md."""
    from qcml.circuits import Circuit, Parameter

    gates: list = []
    count = 0
    for _ in range(layers):
        for name in ("ry", "rz"):
            for q in range(n):
                gates.append((name, (q,), Parameter(count)))
                count += 1
        gates += [("cx", (q, (q + 1) % n)) for q in range(n)]
    return Circuit(n, gates), count


def _sim_state(params, settings) -> Workload:
    import numpy as np

    from qcml.backends import get_backend

    n, layers = params["qubits"], params["layers"]
    circuit, count = _layered_circuit(n, layers)
    angles = np.random.default_rng(settings.seed).uniform(0, 2 * np.pi, count)
    backend = get_backend("qcml")

    def digest(state):
        probability = np.abs(np.asarray(state)) ** 2
        return {
            "norm_squared": probability.sum(),
            "inverse_participation": (probability**2).sum(),
            "first_probability": probability[0],
        }

    return Workload(
        run=lambda: backend.state(circuit, angles),
        digest=digest,
        work=len(circuit.gates) * 2**n / 1e6,
        unit="M amplitude updates/s",
    )


def _sim_gradient(params, settings) -> Workload:
    import numpy as np

    from qcml.backends import get_backend

    n, layers = params["qubits"], params["layers"]
    circuit, count = _layered_circuit(n, layers)
    angles = np.random.default_rng(settings.seed).uniform(0, 2 * np.pi, count)
    z = [("I" * q + "Z" + "I" * (n - q - 1), 1.0 / n) for q in range(n)]
    zz = [("ZZ" + "I" * (n - 2), 1.0 / n)]
    objective = get_backend("qcml").expectation_objective(circuit, z + zz)

    def digest(result):
        value, gradient = result
        gradient = np.asarray(gradient, dtype=float)
        return {
            "value": value,
            "gradient_norm": np.linalg.norm(gradient),
            "gradient_sum": gradient.sum(),
        }

    return Workload(
        run=lambda: objective.value_and_grad(angles),
        digest=digest,
        work=len(circuit.gates) * 2**n / 1e6,
        unit="M amplitude updates/s",
        info={"parameters": count},
    )


def _quantum_kernel_zz(params, settings) -> Workload:
    import numpy as np

    from qcml.kernels import zz_feature_map_kernel

    X = np.random.default_rng(settings.seed).uniform(
        0, np.pi, (params["points"], params["qubits"])
    )
    return Workload(
        run=lambda: np.asarray(zz_feature_map_kernel.gram_matrix(X, X)),
        digest=_gram_digest,
        work=params["points"] ** 2 / 1e6,
        unit="M entries/s",
    )


def _accel_digest(c, n: int) -> dict[str, float]:
    """Summary numbers of a product ``c`` that may live on a GPU.

    The tensor moves to the host *before* it becomes float64: Metal (MPS) tensors
    cannot hold float64, so converting on the device raises ``TypeError``.
    """
    import numpy as np

    c = c.cpu().double().numpy()
    return {
        "frobenius_per_n": float(np.linalg.norm(c) / n),
        "trace_per_n": float(np.trace(c) / n),
    }


def _accel_matmul_torch(params, settings) -> Workload:
    import numpy as np
    import torch

    n = params["n"]
    if torch.cuda.is_available():
        device, sync = torch.device("cuda"), torch.cuda.synchronize
        name = torch.cuda.get_device_name(0)
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device, sync = torch.device("mps"), torch.mps.synchronize
        name = "Apple GPU (Metal, MPS)"
    else:
        raise Skip("PyTorch finds no CUDA or Metal (MPS) device")
    rng = np.random.default_rng(settings.seed)
    a, b = (
        torch.as_tensor(rng.standard_normal((n, n)).astype(np.float32), device=device)
        for _ in range(2)
    )

    def run():
        c = a @ b
        sync()
        return c

    return Workload(
        run=run,
        digest=lambda c: _accel_digest(c, n),
        work=2 * n**3 / 1e9,
        unit="GFLOP/s",
        info={"device": name, "dtype": "float32"},
    )


def _accel_matmul_jax(params, settings) -> Workload:
    import jax
    import jax.numpy as jnp
    import numpy as np

    n = params["n"]
    device = jax.devices()[0]
    if device.platform == "cpu":
        raise Skip("JAX finds no GPU device (install a GPU or Metal plugin)")
    rng = np.random.default_rng(settings.seed)
    a, b = (
        jax.device_put(
            jnp.asarray(rng.standard_normal((n, n)).astype("float32")), device
        )
        for _ in range(2)
    )

    def digest(c):
        c = np.asarray(c, dtype=float)
        return {
            "frobenius_per_n": np.linalg.norm(c) / n,
            "trace_per_n": np.trace(c) / n,
        }

    return Workload(
        run=lambda: jax.block_until_ready(a @ b),
        digest=digest,
        work=2 * n**3 / 1e9,
        unit="GFLOP/s",
        info={"device": f"{device.platform}:{device.device_kind}", "dtype": "float32"},
    )


def _register() -> dict[str, Case]:
    rbf = _sizes(
        tiny={"points": 50, "features": 5},
        small={"points": 1000, "features": 20},
        medium={"points": 2000, "features": 20},
        large={"points": 4000, "features": 20},
    )
    circuit = _sizes(
        tiny={"qubits": 6, "layers": 2},
        small={"qubits": 12, "layers": 4},
        medium={"qubits": 16, "layers": 4},
        large={"qubits": 20, "layers": 4},
    )
    cases = [
        Case(
            "blas.matmul",
            "float64 matrix product (the linear-algebra library)",
            ("numpy",),
            _sizes(
                tiny={"n": 64}, small={"n": 512}, medium={"n": 1024}, large={"n": 2048}
            ),
            _blas_matmul,
        ),
        Case(
            "blas.eigvalsh",
            "eigenvalues of a symmetric float64 matrix",
            ("numpy",),
            _sizes(
                tiny={"n": 32}, small={"n": 256}, medium={"n": 512}, large={"n": 1024}
            ),
            _blas_eigvalsh,
        ),
        Case(
            "kernel.rbf.numpy",
            "classical RBF Gram matrix, NumPy",
            ("numpy",),
            rbf,
            _rbf_numpy,
        ),
        Case(
            "kernel.rbf.jax-cpu",
            "classical RBF Gram matrix, JAX on the CPU",
            ("jax",),
            rbf,
            _rbf_jax_cpu,
            tolerance=1e-5,  # JAX computes in float32 unless 64-bit mode is on
        ),
        Case(
            "kernel.rbf.torch-cpu",
            "classical RBF Gram matrix, PyTorch on the CPU",
            ("torch",),
            rbf,
            _rbf_torch_cpu,
        ),
        Case(
            "sim.state.qcml",
            "state of a layered circuit on qcml's own simulator (Rust)",
            ("qcml._native",),
            circuit,
            _sim_state,
        ),
        Case(
            "sim.gradient.qcml",
            "energy and all gradients on qcml's own simulator (Rust)",
            ("qcml._native",),
            _sizes(
                tiny={"qubits": 4, "layers": 2},
                small={"qubits": 10, "layers": 3},
                medium={"qubits": 14, "layers": 3},
                large={"qubits": 18, "layers": 3},
            ),
            _sim_gradient,
        ),
        Case(
            "quantum.kernel.zz",
            "quantum kernel Gram matrix (ZZ feature map, qcml's own simulator)",
            ("qcml._native",),
            _sizes(
                tiny={"qubits": 3, "points": 8},
                small={"qubits": 6, "points": 40},
                medium={"qubits": 8, "points": 80},
                large={"qubits": 10, "points": 100},
            ),
            _quantum_kernel_zz,
        ),
        Case(
            "accel.matmul.torch",
            "float32 matrix product on a CUDA or Metal (MPS) GPU, PyTorch",
            ("torch",),
            _sizes(
                tiny={"n": 128},
                small={"n": 2048},
                medium={"n": 4096},
                large={"n": 8192},
            ),
            _accel_matmul_torch,
            tolerance=1e-3,
        ),
        Case(
            "accel.matmul.jax",
            "float32 matrix product on a GPU device, JAX",
            ("jax",),
            _sizes(
                tiny={"n": 128},
                small={"n": 2048},
                medium={"n": 4096},
                large={"n": 8192},
            ),
            _accel_matmul_jax,
            tolerance=1e-3,
        ),
    ]
    return {case.name: case for case in cases}


#: Every case, by name, in the order they run.
CASES: dict[str, Case] = _register()


def select_cases(
    include: Sequence[str] | None = None, exclude: Sequence[str] | None = None
) -> list[str]:
    """Names of the cases that match ``include`` and not ``exclude``.

    Args:
        include: Patterns such as ``"sim.*"`` (shell style). ``None``: all cases.
        exclude: Patterns to leave out.

    Returns:
        Case names in their usual order.

    Raises:
        ValueError: If a pattern matches no case, which is usually a typing mistake.

    Example:
        >>> select_cases(["sim.*"], ["*.gradient.*"])
        ['sim.state.qcml']
    """
    names = list(CASES)
    for pattern in [*(include or []), *(exclude or [])]:
        if not fnmatch.filter(names, pattern):
            raise ValueError(f"no case matches {pattern!r}; see `list` for the names")
    chosen = [
        name
        for name in names
        if (not include or any(fnmatch.fnmatch(name, p) for p in include))
        and not any(fnmatch.fnmatch(name, p) for p in exclude or [])
    ]
    if not chosen:
        raise ValueError("the patterns leave no case to run")
    return chosen


# --------------------------------------------------------------------------- #
# Measuring
# --------------------------------------------------------------------------- #


def time_statistics(
    walls: Sequence[float], cpus: Sequence[float] | None = None
) -> dict[str, float | int | None]:
    """Summary of repeated timings, in seconds.

    Args:
        walls: Wall-clock time of each call.
        cpus: CPU time of each call (all threads together), if known.

    Returns:
        ``repeats``, ``median``, ``min``, ``max``, ``mean``, ``stdev``, ``mad`` (median
        absolute deviation), ``iqr`` (inter-quartile range) and ``cpu_to_wall``, the
        median CPU time divided by the median wall time: how many cores were busy.
        Quantities that need two calls are ``None`` for one call.

    Example:
        >>> stats = time_statistics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        >>> stats["median"], stats["mad"], stats["cpu_to_wall"]
        (2.0, 1.0, 1.0)
    """
    if not walls:
        raise ValueError("no timings")
    median = statistics.median(walls)
    many = len(walls) > 1
    quartiles = statistics.quantiles(walls, n=4, method="inclusive") if many else None
    return {
        "repeats": len(walls),
        "median": median,
        "min": min(walls),
        "max": max(walls),
        "mean": statistics.fmean(walls),
        "stdev": statistics.stdev(walls) if many else None,
        "mad": statistics.median(abs(w - median) for w in walls),
        "iqr": quartiles[2] - quartiles[0] if quartiles else None,
        "cpu_to_wall": (
            statistics.median(cpus) / median if cpus and median > 0 else None
        ),
    }


def measure(workload: Workload, settings: Settings) -> tuple[Any, dict[str, Any]]:
    """Time a workload: the first call alone, then warm-up, then repeated calls.

    The garbage collector is off while timing. Timing stops early once the timed calls
    add up to ``settings.budget`` seconds, but not before three calls (one, if the first
    call alone was over the budget).

    Args:
        workload: What to run.
        settings: ``repeats``, ``warmup`` and ``budget`` are used.

    Returns:
        The result of the last call, and the seconds: ``first`` and the entries of
        :func:`time_statistics`.
    """
    gc.collect()
    start = time.perf_counter()
    result = workload.run()
    first = time.perf_counter() - start
    slow = first > settings.budget
    for _ in range(0 if slow else settings.warmup):
        workload.run()
    floor = 1 if slow else min(3, settings.repeats)
    walls: list[float] = []
    cpus: list[float] = []
    spent = 0.0
    gc.collect()
    gc.disable()
    try:
        while len(walls) < settings.repeats:
            cpu0, wall0 = time.process_time(), time.perf_counter()
            result = workload.run()
            wall = time.perf_counter() - wall0
            cpus.append(time.process_time() - cpu0)
            walls.append(wall)
            spent += wall
            if spent >= settings.budget and len(walls) >= floor:
                break
    finally:
        gc.enable()
    return result, {"first": first, **time_statistics(walls, cpus)}


def _peak_memory_mb() -> float | None:
    try:
        import resource
    except ImportError:  # Windows
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS counts bytes, Linux kilobytes.
    return round(peak / 2**20 if sys.platform == "darwin" else peak / 1024, 1)


def _work(name: str, settings: Settings) -> dict[str, Any]:
    """Run one case in this process and describe the outcome."""
    started = time.perf_counter()
    if name == "probe":
        return {"case": name, "status": "ok", "machine": describe_machine()}
    case = CASES[name]
    params = case.sizes[settings.size]
    record: dict[str, Any] = {
        "case": name,
        "params": params,
        "tolerance": case.tolerance,
    }
    try:
        _need(*case.requires)
        workload = case.build(params, settings)
    except Skip as why:
        return {**record, "status": "skipped", "reason": str(why)}
    result, seconds = measure(workload, settings)
    median = seconds["median"]
    record |= {
        "status": "ok",
        "seconds": seconds,
        "digest": _finite(workload.digest(result)),
        "info": workload.info,
        "peak_memory_mb": _peak_memory_mb(),
        "elapsed": time.perf_counter() - started,
    }
    if workload.work is not None and median > 0:
        record["rate"] = {"value": workload.work / median, "unit": workload.unit}
    return record


# --------------------------------------------------------------------------- #
# Running a suite
# --------------------------------------------------------------------------- #


def _tail(text: str, size: int = 600) -> str:
    text = text.strip()
    return text if len(text) <= size else "..." + text[-size:]


def _pinner(cores: list[int] | None) -> Callable[[], None] | None:
    """A function for ``preexec_fn`` that pins the new process, where that is possible.

    It runs in the child before the program starts, so that every thread the program
    creates later inherits the cores (a thread that already exists would not).
    """
    if not cores or not hasattr(os, "sched_setaffinity"):
        return None

    def pin() -> None:
        os.sched_setaffinity(0, cores)

    return pin


def _spawn(
    name: str,
    settings: Settings,
    cores: list[int] | None = None,
    command: list[str] | None = None,
) -> dict[str, Any]:
    """Run one case in a new process and return its record.

    A crash, a timeout and an exception all become a record with ``status``
    ``"failed"`` or ``"timeout"``; none of them raises.

    Args:
        name: Case name, or ``"probe"`` to describe the machine.
        settings: Run settings; the thread limits go into the environment.
        cores: Cores to pin the process to (Linux only).
        command: Replaces the worker command. For tests.
    """
    command = command or [
        sys.executable,
        "-m",
        "qcml.bench.crossarch",
        "worker",
        name,
        "--settings",
        json.dumps(settings.to_dict()),
    ]
    environment = {
        **os.environ,
        **thread_environment(settings.threads),
        "PYTHONUNBUFFERED": "1",
    }
    try:
        done = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=settings.timeout,
            env=environment,
            preexec_fn=_pinner(cores),
        )
    except subprocess.TimeoutExpired:
        return {
            "case": name,
            "status": "timeout",
            "reason": f"no result after {settings.timeout:g} s",
        }
    for line in reversed(done.stdout.splitlines()):
        if line.startswith(_RESULT_MARK):
            return json.loads(line[len(_RESULT_MARK) :])
    return {
        "case": name,
        "status": "failed",
        "reason": f"the process ended with status {done.returncode} and no result: "
        + _tail(done.stderr),
    }


def _read_checkpoint(path: Path) -> tuple[dict | None, dict[str, dict]]:
    """The header and the latest record of each case in a checkpoint file."""
    header, records = None, {}
    lines = path.read_text().splitlines() if path.exists() else []
    for line in lines:
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue  # a write that a crash cut short; that case simply runs again
        if entry.get("kind") == "header":
            header = entry
        else:
            records[entry["case"]] = entry
    return header, records


def _append(path: Path, entry: dict[str, Any]) -> None:
    broken = path.exists() and path.stat().st_size and path.read_bytes()[-1:] != b"\n"
    with path.open("a") as handle:
        if broken:
            handle.write("\n")  # end the line that a crash left unfinished
        handle.write(json.dumps(entry) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_atomic(path: Path, data: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def _fmt_seconds(value: float | None) -> str:
    if value is None:
        return "-"
    if value < 1e-3:
        return f"{value * 1e6:.3g} µs"
    if value < 1:
        return f"{value * 1e3:.3g} ms"
    return f"{value:.3g} s"


def _wait_until_idle(seconds: float, say: Callable[[str], None]) -> None:
    """Wait up to ``seconds`` for the load per core to fall below :data:`BUSY_LOAD`."""
    deadline = time.monotonic() + seconds
    announced = False
    while True:
        load = load_per_core()
        if load is None or load <= BUSY_LOAD:
            return
        if not announced:
            say(f"waiting up to {seconds:.0f} s for the machine to be idle ...")
            announced = True
        if time.monotonic() >= deadline:
            return
        time.sleep(min(5.0, max(0.0, deadline - time.monotonic())))


def run_suite(
    output: str | Path,
    settings: Settings | None = None,
    cases: Sequence[str] | None = None,
    resume: bool = False,
    label: str | None = None,
    progress: Callable[[str], None] | None = None,
    wait_idle: float = 0.0,
) -> Path:
    """Run the cases on this machine and write ``result.json``.

    Each case runs in its own process. After every case the outcome is appended to
    ``checkpoint.jsonl`` in ``output``, so an interrupted run loses at most one case.

    Args:
        output: Folder for ``checkpoint.jsonl`` and ``result.json``.
        settings: Run settings (default: :class:`Settings`).
        cases: Case names (default: all, see :data:`CASES`).
        resume: Continue the run in ``output``. Cases that finished (``ok`` or
            ``skipped``) are kept; ``failed`` and ``timeout`` ones run again.
        label: Name of this machine in the comparison (default: derived from the
            processor, the chip architecture and the system).
        progress: Called with a line of text after each case.
        wait_idle: Seconds to wait before starting for the machine to become idle
            (load per core below :data:`BUSY_LOAD`). After that the run starts
            anyway, with a warning, and the result records the load.

    Returns:
        The path of ``result.json``.

    Raises:
        FileExistsError: If ``output`` has a checkpoint and ``resume`` is false.
        ValueError: If ``resume`` is true and the settings differ from the checkpoint
            (it would mix two experiments), or a case name is unknown.
        RuntimeError: If a worker process cannot even describe the machine.
    """
    settings = settings or Settings()
    names = list(cases) if cases is not None else list(CASES)
    unknown = [name for name in names if name not in CASES]
    if unknown:
        raise ValueError(f"unknown cases: {unknown}; see `list` for the names")
    say = progress or (lambda line: None)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint, result_path = output / "checkpoint.jsonl", output / "result.json"

    header, records = _read_checkpoint(checkpoint)
    if header is not None and not resume:
        raise FileExistsError(
            f"{checkpoint} exists. Use --resume to continue that run, or another "
            "--output folder."
        )
    cores = pinned_cores(settings.threads)
    if wait_idle > 0:
        _wait_until_idle(wait_idle, say)
    busy = load_per_core()
    if busy is not None and busy > BUSY_LOAD:
        say(
            f"warning: the machine is busy (load {busy:.2f} per core, idle is "
            f"below {BUSY_LOAD}): close other programs, or the timings are noise"
        )
    if header is None:
        machine = _spawn("probe", settings, cores)
        if machine["status"] != "ok":
            raise RuntimeError(
                f"cannot describe the machine: {machine.get('reason', machine)}"
            )
        info = machine["machine"]
        header = {
            "kind": "header",
            "schema": SCHEMA,
            "label": label or machine_label(info),
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "settings": settings.to_dict(),
            "pinning": {"cores": cores, "pinned": bool(cores)},
            "machine": info,
        }
        _append(checkpoint, header)
    else:
        before = {**header["settings"], "timeout": None}
        now = {**settings.to_dict(), "timeout": None}
        if before != now:
            raise ValueError(
                "the settings differ from the checkpoint's; start a new run in "
                f"another folder instead.\n  checkpoint: {header['settings']}\n"
                f"  now:        {settings.to_dict()}"
            )
        say(f"resuming: {sum(r['status'] in _DONE for r in records.values())} done")

    for name in names:
        if name in records and records[name]["status"] in _DONE:
            continue
        record = _spawn(name, settings, cores)
        record["finished"] = datetime.now(UTC).isoformat(timespec="seconds")
        record["load_per_core"] = load_per_core()
        records[name] = record
        _append(checkpoint, record)
        seconds = (record.get("seconds") or {}).get("median")
        detail = (
            _fmt_seconds(seconds) if seconds is not None else record.get("reason", "")
        )
        say(f"{name:<24} {record['status']:<8} {detail}")

    counts = dict.fromkeys(("ok", "skipped", "failed", "timeout"), 0)
    for record in records.values():
        counts[record["status"]] = counts.get(record["status"], 0) + 1
    ordered = [records[name] for name in CASES if name in records]
    _write_atomic(
        result_path,
        {
            "schema": SCHEMA,
            **{
                k: header[k]
                for k in ("label", "created", "settings", "pinning", "machine")
            },
            "finished": datetime.now(UTC).isoformat(timespec="seconds"),
            "summary": counts,
            "load_per_core": {
                "start": busy,
                "max": max(
                    (
                        r["load_per_core"]
                        for r in ordered
                        if r.get("load_per_core") is not None
                    ),
                    default=None,
                ),
            },
            "cases": ordered,
        },
    )
    return result_path


# --------------------------------------------------------------------------- #
# Comparing machines
# --------------------------------------------------------------------------- #


def load_results(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    """Read result files. A folder stands for its ``result.json``.

    Args:
        paths: Files or folders written by :func:`run_suite`.

    Raises:
        FileNotFoundError: If a folder has only a checkpoint (an unfinished run).
        ValueError: If a file is not a result of this format or has another major
            version of the schema.
    """
    results = []
    for path in map(Path, paths):
        file = path / "result.json" if path.is_dir() else path
        if not file.exists():
            hint = " (the run is unfinished: use run --resume)" if path.is_dir() else ""
            raise FileNotFoundError(f"no result at {file}{hint}")
        data = json.loads(file.read_text())
        schema = str(data.get("schema", ""))
        if schema != SCHEMA:
            raise ValueError(f"{file} has schema {schema!r}, expected {SCHEMA!r}")
        results.append(data)
    return results


def _scaled_gap(a: float, b: float) -> float:
    return abs(a - b) / max(1.0, abs(a), abs(b))


@dataclass
class Comparison:
    """The merged view of several machines.

    Attributes:
        labels: Machine names, in the order given (the first is the default baseline).
        baseline: The machine that speed factors refer to.
        machines: One summary dictionary per machine.
        warnings: Reasons why the comparison may not be like with like.
        timings: One row per case with the outcome on every machine.
        agreement: One row per case and digest value with the spread and PASS or FAIL.
    """

    labels: list[str]
    baseline: str
    machines: list[dict[str, Any]]
    warnings: list[str]
    timings: list[dict[str, Any]]
    agreement: list[dict[str, Any]]

    @property
    def ok(self) -> bool:
        """``False`` if any digest differs by more than its tolerance."""
        return all(row["status"] != "FAIL" for row in self.agreement)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "ok": self.ok}

    def to_markdown(self) -> str:
        """The comparison as Markdown tables."""

        def cell(text: Any) -> str:
            return str(text).replace("|", "\\|").replace("\n", " ")

        def table(head: list[str], rows: list[list[str]]) -> str:
            lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
            return "\n".join(
                lines + ["| " + " | ".join(cell(c) for c in r) + " |" for r in rows]
            )

        out = ["## Machines\n"]
        out.append(
            table(
                ["machine", "system", "processor", "cores", "memory", "python", "qcml"],
                [
                    [
                        m["label"],
                        m["system"],
                        m["processor"],
                        m["cores"],
                        m["memory"],
                        m["python"],
                        m["qcml"],
                    ]
                    for m in self.machines
                ],
            )
        )
        if self.warnings:
            out += ["\n## Warnings\n", *[f"- {w}" for w in self.warnings]]
        head = ["case", "size"]
        for label in self.labels:
            head += [f"{label}: median", "vs baseline"]
        rows = []
        for row in self.timings:
            line = [f"`{row['case']}`", row["size"]]
            for label in self.labels:
                entry = row["machines"][label]
                line += [entry["text"], entry["factor_text"]]
            rows.append(line)
        out += [
            f"\n## Timing (baseline: `{self.baseline}`; factor above 1 is faster)\n",
            table(head, rows),
        ]
        rows = [
            [
                f"`{r['case']}`",
                r["digest"],
                f"{r['spread']:.2e}" if r["spread"] is not None else "-",
                f"{r['tolerance']:.0e}",
                r["status"],
            ]
            for r in self.agreement
        ]
        out += [
            "\n## Agreement of the numbers across machines\n",
            table(
                ["case", "digest", "largest scaled difference", "tolerance", ""], rows
            ),
            "\nResult: **" + ("all machines agree**" if self.ok else "DISAGREEMENT**"),
        ]
        return "\n".join(out) + "\n"


def _machine_row(result: dict[str, Any]) -> dict[str, Any]:
    hw, machine = result["machine"]["hardware"], result["machine"]
    cores = hw.get("physical_cores")
    memory = hw.get("memory_bytes")
    libs = machine.get("libraries", {})
    qcml = machine.get("qcml", {})
    return {
        "label": result["label"],
        "system": f"{hw['system']} {hw['hardware_arch']}"
        + (" (Python translated)" if hw.get("translated") else ""),
        "processor": hw.get("processor") or "?",
        "cores": f"{cores}/{hw['logical_cores']}"
        if cores
        else str(hw["logical_cores"]),
        "memory": f"{memory / 2**30:.0f} GB" if memory else "?",
        "python": machine["python"]["version"],
        "qcml": f"{libs.get('qcml', '?')} @ {qcml.get('commit') or 'no git'}",
    }


def _warnings(results: list[dict[str, Any]], labels: list[str]) -> list[str]:
    notes = []
    for key in ("size", "threads"):
        values = {str(r["settings"][key]) for r in results}
        if len(values) > 1:
            notes.append(
                f"`{key}` differs ({', '.join(sorted(values))}): timings are not "
                "comparable, and digests are compared only for equal sizes"
            )
    commits = {r["machine"]["qcml"].get("commit") for r in results}
    versions = {r["machine"]["libraries"].get("qcml") for r in results}
    if len(commits) > 1 or len(versions) > 1:
        notes.append(
            "qcml differs between machines (commit or version): a gap may be a "
            "code change, not the hardware"
        )
    for library in ("numpy", "jax", "torch", "scipy"):
        values = {r["machine"]["libraries"].get(library) for r in results} - {None}
        if len(values) > 1:
            notes.append(
                f"{library} has several versions ({', '.join(sorted(values))}): "
                "part of a gap may come from the library"
            )
    for label, result in zip(labels, results, strict=True):
        hw = result["machine"]["hardware"]
        if hw.get("power_source") == "battery":
            notes.append(f"`{label}` ran on battery power: expect lower speed")
        busiest = (result.get("load_per_core") or {}).get("max")
        if busiest is not None and busiest > BUSY_LOAD:
            notes.append(
                f"`{label}` was busy during the run (load up to {busiest:.2f} per "
                f"core; idle is below {BUSY_LOAD}): timings carry noise from other "
                "programs"
            )
        if hw.get("translated"):
            notes.append(
                f"`{label}` runs an Intel Python under Rosetta on an Apple chip: it "
                "measures the translation, not the chip"
            )
        if (
            not result["pinning"]["pinned"]
            and result["settings"]["threads"] is not None
        ):
            notes.append(
                f"`{label}` could not pin the process to cores: check cpu_to_wall"
            )
        if hw.get("frequency_governor") not in (None, "performance"):
            notes.append(
                f"`{label}` has frequency governor `{hw['frequency_governor']}`, "
                "not `performance`: the clock may vary during a run"
            )
    return notes


def compare_results(
    results: Sequence[dict[str, Any]], baseline: str | None = None
) -> Comparison:
    """Merge the results of several machines: timings, speed factors, agreement.

    Digests of a case are compared for the machines that ran it with the same
    parameters. The *scaled difference* of two values is
    ``|a - b| / max(1, |a|, |b|)``; the largest over all pairs is compared with the
    case's tolerance.

    Args:
        results: Dictionaries from :func:`load_results`.
        baseline: Label of the machine that speed factors refer to (default: the
            first).

    Returns:
        A :class:`Comparison`. Its ``ok`` is ``False`` if a digest disagrees.

    Raises:
        ValueError: If ``results`` is empty or ``baseline`` is not one of the labels.
    """
    if not results:
        raise ValueError("nothing to compare")
    labels: list[str] = []
    for result in results:
        label, number = result["label"], 1
        while label in labels:
            number += 1
            label = f"{result['label']}#{number}"
        labels.append(label)
    baseline = baseline or labels[0]
    if baseline not in labels:
        raise ValueError(f"baseline {baseline!r} is not one of {labels}")
    by_machine = {
        label: {r["case"]: r for r in result["cases"]}
        for label, result in zip(labels, results, strict=True)
    }
    names = [
        name for name in CASES if any(name in found for found in by_machine.values())
    ]
    names += sorted({n for f in by_machine.values() for n in f} - set(CASES))

    timings, agreement = [], []
    for name in names:
        sizes = {
            r["settings"]["size"]
            for r, label in zip(results, labels, strict=True)
            if name in by_machine[label]
        }
        reference = by_machine[baseline].get(name)
        row = {"case": name, "size": "/".join(sorted(sizes)), "machines": {}}
        for label in labels:
            record = by_machine[label].get(name)
            if record is None:
                cell = {"status": "missing", "text": "not run", "factor_text": "-"}
            elif record["status"] != "ok":
                why = record.get("reason", "")
                cell = {
                    "status": record["status"],
                    "text": record["status"] + (f": {why}"[:60] if why else ""),
                    "factor_text": "-",
                }
            else:
                median = record["seconds"]["median"]
                rate = record.get("rate")
                text = _fmt_seconds(median)
                if rate:
                    text += f" ({rate['value']:.3g} {rate['unit']})"
                cell = {
                    "status": "ok",
                    "median": median,
                    "text": text,
                    "factor_text": "-",
                }
                if (
                    reference
                    and reference["status"] == "ok"
                    and reference["params"] == record["params"]
                    and median > 0
                ):
                    cell["factor"] = reference["seconds"]["median"] / median
                    cell["factor_text"] = (
                        "baseline" if label == baseline else f"x{cell['factor']:.2f}"
                    )
            row["machines"][label] = cell
        timings.append(row)

        done = [
            (label, by_machine[label][name])
            for label in labels
            if by_machine[label].get(name, {}).get("status") == "ok"
        ]
        groups: dict[str, list] = {}
        for label, record in done:
            groups.setdefault(json.dumps(record["params"], sort_keys=True), []).append(
                (label, record)
            )
        for members in groups.values():
            tolerance = max(rec["tolerance"] for _, rec in members)
            for key in sorted(members[0][1]["digest"]):
                values = [
                    rec["digest"][key] for _, rec in members if key in rec["digest"]
                ]
                spread = (
                    max(_scaled_gap(a, b) for a in values for b in values)
                    if len(values) > 1
                    else None
                )
                agreement.append(
                    {
                        "case": name,
                        "digest": key,
                        "machines": [label for label, _ in members],
                        "spread": spread,
                        "tolerance": tolerance,
                        "status": (
                            "single machine"
                            if spread is None
                            else "PASS"
                            if spread <= tolerance
                            else "FAIL"
                        ),
                    }
                )
    return Comparison(
        labels=labels,
        baseline=baseline,
        machines=[
            _machine_row({**r, "label": lb})
            for r, lb in zip(results, labels, strict=True)
        ],
        warnings=_warnings(list(results), labels),
        timings=timings,
        agreement=agreement,
    )


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #


def _threads(text: str) -> int | None:
    if text.lower() in ("all", "default"):
        return None
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number or 'all'") from None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qcml.bench.crossarch",
        description=__doc__.split("\n\n")[0],
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run the cases on this machine")
    run.add_argument("--output", "-o", default="crossarch-results", type=Path)
    run.add_argument("--size", choices=SIZES, default="small")
    run.add_argument(
        "--threads",
        type=_threads,
        default=1,
        help="threads per library; 'all' keeps the library defaults (default: 1)",
    )
    run.add_argument("--repeats", type=int, default=7)
    run.add_argument("--warmup", type=int, default=1)
    run.add_argument(
        "--budget", type=float, default=20.0, help="seconds of timing per case"
    )
    run.add_argument(
        "--timeout", type=float, default=900.0, help="seconds per case process"
    )
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--cases", nargs="+", metavar="PATTERN", help="e.g. 'sim.*'")
    run.add_argument("--exclude", nargs="+", metavar="PATTERN")
    run.add_argument("--resume", action="store_true", help="continue a run in --output")
    run.add_argument("--label", help="name of this machine in comparisons")
    run.add_argument(
        "--wait-idle",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="wait up to this long for the machine to be idle before starting",
    )

    compare = commands.add_parser(
        "compare", help="merge the results of several machines"
    )
    compare.add_argument(
        "results", nargs="+", type=Path, help="result.json files or folders"
    )
    compare.add_argument(
        "--baseline", help="label of the machine speed factors refer to"
    )
    compare.add_argument("--format", choices=("markdown", "json"), default="markdown")

    commands.add_parser("machine", help="print what is known about this machine (JSON)")
    commands.add_parser("list", help="list the cases")

    worker = commands.add_parser("worker", help=argparse.SUPPRESS)
    worker.add_argument("case")
    worker.add_argument("--settings", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """The command line. Returns the exit status.

    Exit status: 0 on success; 1 if a case failed or timed out (``run``) or the machines
    disagree (``compare``); 2 for a wrong command line.
    """
    args = _parser().parse_args(argv)

    if args.command == "worker":
        settings = Settings.from_dict(json.loads(args.settings))
        try:
            record = _work(args.case, settings)
        except Exception as error:
            traceback.print_exc()
            record = {
                "case": args.case,
                "status": "failed",
                "reason": f"{type(error).__name__}: {error}"[:500],
            }
        print(_RESULT_MARK + json.dumps(record))
        return 0

    if args.command == "list":
        for case in CASES.values():
            needs = ", ".join(case.requires)
            print(f"{case.name:<24} {case.summary}  [needs {needs}]")
        return 0

    if args.command == "machine":
        print(json.dumps(describe_machine(), indent=2))
        return 0

    if args.command == "compare":
        comparison = compare_results(load_results(args.results), args.baseline)
        if args.format == "json":
            print(json.dumps(comparison.to_dict(), indent=2))
        else:
            print(comparison.to_markdown())
        return 0 if comparison.ok else 1

    settings = Settings(
        size=args.size,
        threads=args.threads,
        repeats=args.repeats,
        warmup=args.warmup,
        budget=args.budget,
        timeout=args.timeout,
        seed=args.seed,
    )
    names = select_cases(args.cases, args.exclude)
    path = run_suite(
        args.output,
        settings,
        names,
        resume=args.resume,
        label=args.label,
        progress=lambda line: print(line, flush=True),
        wait_idle=args.wait_idle,
    )
    summary = json.loads(path.read_text())["summary"]
    print(f"\n{summary}\nresult: {path}")
    return 1 if summary["failed"] or summary["timeout"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
