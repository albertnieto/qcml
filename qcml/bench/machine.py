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
"""Describe the computer a benchmark runs on, and control its threads.

A timing means little without the machine that produced it. :func:`describe_machine`
collects what matters (processor, cores, memory, operating system, library versions,
GPU devices, power source) in one dictionary that goes into every result file of
:mod:`qcml.bench.crossarch`.

Nothing that identifies a person or a computer is recorded: no host name, user name,
network address or file path. Only the environment variables in
:data:`RECORDED_VARIABLES` are kept.

This module uses only the standard library at import time. NumPy, JAX and PyTorch are
imported inside :func:`runtime_libraries`, and only when they are installed.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

#: Variables that set how many threads a numerical library may use.
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "RAYON_NUM_THREADS",
)

#: The only environment variables whose values are written to a result file.
RECORDED_VARIABLES = (*THREAD_VARIABLES, "XLA_FLAGS", "JAX_PLATFORMS", "JAX_ENABLE_X64")

#: Packages whose version is recorded when they are installed.
LIBRARIES = (
    "qcml",
    "numpy",
    "scipy",
    "scikit-learn",
    "pandas",
    "jax",
    "jaxlib",
    "jax-metal",
    "torch",
    "pennylane",
    "optax",
    "flax",
    "qiskit",
    "cirq-core",
    "qutip",
    "qulacs",
)

_FEATURES = ("sse4_2", "avx", "avx2", "avx512f", "fma", "neon", "asimd", "sve")


def _run(command: list[str], timeout: float = 5.0) -> str | None:
    """Output of a command, or ``None`` if it is missing, fails or is too slow."""
    try:
        done = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip()


def _sysctl(name: str) -> str | None:
    return _run(["sysctl", "-n", name])


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def thread_environment(threads: int | None) -> dict[str, str]:
    """Environment variables that limit every numerical library to ``threads``.

    The variables are read when a library is imported, so they must be in the
    environment of a *new* process. ``None`` means "leave the libraries' defaults" and
    gives no variables.

    Args:
        threads: Number of threads, or ``None``.

    Returns:
        Names and values to add to the environment of a child process.

    Raises:
        ValueError: If ``threads`` is not a positive integer.
    """
    if threads is None:
        return {}
    if isinstance(threads, bool) or int(threads) != threads or threads < 1:
        raise ValueError(f"threads must be a positive integer or None, got {threads!r}")
    environment = dict.fromkeys(THREAD_VARIABLES, str(int(threads)))
    if threads == 1:
        flags = os.environ.get("XLA_FLAGS", "")
        extra = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
        environment["XLA_FLAGS"] = f"{flags} {extra}".strip()
    return environment


def pinned_cores(threads: int | None) -> list[int] | None:
    """The cores a child process is pinned to, or ``None`` if pinning is not possible.

    Pinning needs ``os.sched_setaffinity``, which only Linux (and some BSDs) have. The
    first ``threads`` cores that this process may use are chosen.

    Args:
        threads: Number of threads, or ``None`` for no pinning.
    """
    if threads is None or not hasattr(os, "sched_getaffinity"):
        return None
    allowed = sorted(os.sched_getaffinity(0))
    return allowed[: int(threads)] or None


def _cpu_brand(system: str) -> str | None:
    if system == "Darwin":
        return _sysctl("machdep.cpu.brand_string")
    if system == "Linux":
        text = _read("/proc/cpuinfo") or ""
        for key in ("model name", "Model", "Hardware", "cpu model"):
            found = re.search(rf"^{key}\s*:\s*(.+)$", text, re.MULTILINE)
            if found:
                return found.group(1).strip()
        lscpu = _run(["lscpu"]) or ""
        found = re.search(r"^Model name:\s*(.+)$", lscpu, re.MULTILINE)
        return found.group(1).strip() if found else None
    return platform.processor() or None


def _physical_cores(system: str) -> int | None:
    if system == "Darwin":
        value = _sysctl("hw.physicalcpu")
        return int(value) if value and value.isdigit() else None
    if system == "Linux":
        text = _read("/proc/cpuinfo") or ""
        pairs = re.findall(
            r"physical id\s*:\s*(\d+)\s*\n(?:.*\n)*?core id\s*:\s*(\d+)", text
        )
        return len(set(pairs)) or None
    return None


def _memory_bytes(system: str) -> int | None:
    if system == "Darwin":
        value = _sysctl("hw.memsize")
        return int(value) if value and value.isdigit() else None
    if system == "Linux":
        found = re.search(r"MemTotal:\s*(\d+) kB", _read("/proc/meminfo") or "")
        return int(found.group(1)) * 1024 if found else None
    return None


def _cpu_features(system: str) -> list[str]:
    words: set[str] = set()
    if system == "Linux":
        text = _read("/proc/cpuinfo") or ""
        for line in text.splitlines():
            if line.lower().startswith(("flags", "features")):
                words.update(line.split(":", 1)[1].split())
    elif system == "Darwin":
        for name in ("machdep.cpu.features", "machdep.cpu.leaf7_features"):
            words.update((_sysctl(name) or "").lower().split())
        if _sysctl("hw.optional.neon") == "1":
            words.add("neon")
    return sorted(feature for feature in _FEATURES if feature in words)


def _cpu_quota() -> float | None:
    """Cores allowed by a container's CPU quota (Linux cgroups), if there is one."""
    limit = _read("/sys/fs/cgroup/cpu.max")
    if limit:
        quota, _, period = limit.partition(" ")
        if quota != "max" and period.isdigit() and int(period) > 0:
            return round(int(quota) / int(period), 2)
        return None
    quota, period = (
        _read(f"/sys/fs/cgroup/cpu/cpu.cfs_{x}_us") for x in ("quota", "period")
    )
    if quota and period and int(quota) > 0 and int(period) > 0:
        return round(int(quota) / int(period), 2)
    return None


def _power_source(system: str) -> str | None:
    """``"ac"`` or ``"battery"``, or ``None`` if unknown (desktops, servers)."""
    if system == "Darwin":
        text = _run(["pmset", "-g", "batt"]) or ""
        if "AC Power" in text:
            return "ac"
        if "Battery Power" in text:
            return "battery"
    if system == "Linux":
        for supply in sorted(Path("/sys/class/power_supply").glob("*")):
            if _read(f"{supply}/type") == "Mains" and _read(f"{supply}/online"):
                return "ac" if _read(f"{supply}/online") == "1" else "battery"
    return None


def _is_translated() -> bool:
    """Whether this Python is an Intel build that macOS runs on an Apple chip."""
    return platform.system() == "Darwin" and _sysctl("sysctl.proc_translated") == "1"


def _hardware_arch(system: str) -> str:
    """The architecture of the chip, which differs from Python's under Rosetta."""
    if system == "Darwin" and _sysctl("hw.optional.arm64") == "1":
        return "arm64"
    return platform.machine().lower() or "unknown"


def load_per_core() -> float | None:
    """How busy the computer is: the 1-minute load average per logical core.

    Around 0 means idle; 1 means every core has a task waiting or running, so a
    timing taken now is mostly noise. ``None`` where the system does not say
    (Windows).
    """
    try:
        return round(os.getloadavg()[0] / (os.cpu_count() or 1), 3)
    except (AttributeError, OSError):
        return None


def hardware() -> dict[str, Any]:
    """The computer: operating system, processor, cores, memory, power."""
    system = platform.system()
    return {
        "system": system,
        "release": platform.release(),
        "platform": platform.platform(),
        "hardware_arch": _hardware_arch(system),
        "python_arch": platform.machine().lower(),
        "translated": _is_translated(),
        "processor": _cpu_brand(system),
        "logical_cores": os.cpu_count(),
        "physical_cores": _physical_cores(system),
        "usable_cores": (
            len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
        ),
        "cpu_quota_cores": _cpu_quota() if system == "Linux" else None,
        "memory_bytes": _memory_bytes(system),
        "cpu_features": _cpu_features(system),
        "power_source": _power_source(system),
        "frequency_governor": _read(
            "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
        ),
    }


def library_versions() -> dict[str, str]:
    """Installed version of every package in :data:`LIBRARIES` (nothing is imported)."""
    found = {}
    for name in LIBRARIES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found


def qcml_commit() -> str | None:
    """The commit of a qcml source checkout, with ``-dirty`` if it was changed."""
    here = Path(__file__).resolve().parent
    text = _run(
        ["git", "-C", str(here), "describe", "--always", "--dirty", "--abbrev=12"]
        + ["--exclude=*"]
    )
    return text or None


def _numpy_blas() -> str | None:
    try:
        import numpy

        config = numpy.show_config(mode="dicts")
        blas = config["Build Dependencies"]["blas"]
        return f"{blas.get('name')} {blas.get('version', '')}".strip()
    except Exception:  # an unusual build: the field is informational
        return None


def runtime_libraries() -> dict[str, Any]:
    """What the numerical libraries can use: BLAS, JAX devices, PyTorch GPUs.

    This imports NumPy, JAX and PyTorch when they are installed, which takes seconds,
    and it starts their device backends. Every failure is written into the result
    instead of being raised: a broken GPU plugin is information about the machine.
    """
    info: dict[str, Any] = {"numpy_blas": _numpy_blas()}
    try:
        import jax

        info["jax"] = {
            "default_backend": jax.default_backend(),
            "devices": [f"{d.platform}:{d.device_kind}" for d in jax.devices()],
            "cpu_devices": len(jax.devices("cpu")),
            "x64": bool(jax.config.jax_enable_x64),
        }
    except ImportError:
        info["jax"] = None
    except Exception as error:
        info["jax"] = {"error": f"{type(error).__name__}: {error}"[:200]}
    try:
        import torch

        mps = getattr(torch.backends, "mps", None)
        info["torch"] = {
            "cuda": bool(torch.cuda.is_available()),
            "cuda_device": (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
            ),
            "mps": bool(mps is not None and mps.is_available()),
            "threads": int(torch.get_num_threads()),
        }
    except ImportError:
        info["torch"] = None
    except Exception as error:
        info["torch"] = {"error": f"{type(error).__name__}: {error}"[:200]}
    return info


def _native_loaded() -> dict[str, Any]:
    try:
        from qcml import _native  # noqa: F401
    except ImportError as error:
        return {"loaded": False, "error": str(error)[:200]}
    return {"loaded": True}


def describe_machine(runtime: bool = True) -> dict[str, Any]:
    """Everything worth knowing about this machine, as plain JSON-ready data.

    Args:
        runtime: Also import the numerical libraries to learn the BLAS, the JAX
            devices and the PyTorch GPUs. Slower, and needed to explain GPU results.

    Returns:
        A dictionary with the keys ``hardware``, ``python``, ``libraries``,
        ``qcml`` and ``environment``, and ``runtime`` if requested.

    Example:
        >>> info = describe_machine(runtime=False)
        >>> sorted(info)[:3]
        ['environment', 'hardware', 'libraries']
        >>> "hostname" in str(info).lower()
        False
    """
    info: dict[str, Any] = {
        "hardware": hardware(),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "build": platform.python_compiler(),
            "free_threaded": bool(
                getattr(sys, "_is_gil_enabled", lambda: True)() is False
            ),
        },
        "libraries": library_versions(),
        "qcml": {"commit": qcml_commit(), "native": _native_loaded()},
        "environment": {
            k: os.environ[k] for k in RECORDED_VARIABLES if k in os.environ
        },
    }
    if runtime:
        info["runtime"] = runtime_libraries()
    return info


def machine_label(info: dict[str, Any]) -> str:
    """A short, file-name-safe name such as ``apple-m3-max-arm64-darwin``.

    Args:
        info: The result of :func:`describe_machine`.
    """
    hw = info["hardware"]
    name = (hw.get("processor") or "cpu").lower()
    for noise in ("(r)", "(tm)", "cpu", "processor", "@"):
        name = name.replace(noise, " ")
    name = re.sub(r"\d+(\.\d+)?\s*ghz", " ", name)
    name = re.sub(r"[^a-z0-9]+", "-", name).strip("-")[:40].strip("-") or "cpu"
    return f"{name}-{hw['hardware_arch']}-{hw['system'].lower()}"
