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
"""Does a backend give the same numbers as PennyLane?"""

from __future__ import annotations

import numpy as np

from qcml.backends.base import Backend
from qcml.circuits import Circuit, Parameter
from qcml.noise import NoiseModel

__all__ = ["check_backend"]


def _circuits() -> list:
    """``(name, circuit, params)`` that use every gate without a measurement."""
    a, b, c = Parameter(0), Parameter(1), Parameter(2)
    rng = np.random.default_rng(0)
    start = rng.normal(size=8) + 1j * rng.normal(size=8)
    matrix = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
    # Different angles on every qubit, so that a wrong qubit order shows.
    spread = [("ry", (q,), 0.3 + 0.5 * q) for q in range(3)]
    fixed = [
        *spread,
        ("h", (0,)),
        ("x", (1,)),
        ("y", (2,)),
        ("z", (0,)),
        ("s", (1,)),
        ("t", (2,)),
        ("cx", (0, 1)),
        ("cz", (1, 2)),
        ("swap", (0, 2)),
        ("ccx", (2, 0, 1)),
        ("barrier", (0, 1, 2)),
        ("delay", (1,), 1e-8),
    ]
    angles = [
        *spread,
        ("rx", (0,), a),
        ("ry", (1,), b),
        ("rz", (2,), c),
        ("p", (0,), a),
        ("u", (1,), a, b, c),
        ("cu", (2, 0), a, b, c),
        ("crz", (0, 2), b),
        ("cp", (1, 0), c),
        ("rxx", (0, 1), a),
        ("ryy", (1, 2), b),
        ("rzz", (2, 0), c),
        ("pauli_rot", (2, 0, 1), a, "XZY"),
        ("controlled", (1, 2, 0), 2, "ry", b),
        ("gphase", (), 0.7),
    ]
    start = start / np.linalg.norm(start)
    matrices = [("amplitudes", (0, 1, 2), start), ("unitary", (2, 0), matrix)]
    values = np.array([0.4, -1.1, 2.3])
    return [
        ("fixed gates", Circuit(3, fixed), None),
        ("gates with angles", Circuit(3, angles), values),
        ("a batch of angles", Circuit(3, angles), np.stack([values, -2 * values])),
        ("amplitudes and unitary", Circuit(3, matrices), None),
    ]


_OBSERVABLE = [("ZII", 0.5), ("IXY", -1.3), ("YZX", 0.8), ("III", 0.2)]


def _results(backend: Backend, circuit: Circuit, params):
    """``(what, value)`` for everything that is compared."""
    yield "state", lambda: backend.state(circuit, params)
    yield "probabilities", lambda: backend.probabilities(circuit, params)
    yield "expectation", lambda: backend.expectation(circuit, _OBSERVABLE, params)
    if params is not None and params.ndim == 1:
        objective = backend.expectation_objective(circuit, _OBSERVABLE)
        yield "gradient", lambda: objective.value_and_grad(params)[1]
    if params is not None and params.ndim == 2:
        measured = [("expectation", _OBSERVABLE), ("probabilities", [2, 0])]
        weights = np.random.default_rng(1).normal(size=(len(params), 5))
        yield (
            "weighted gradient",
            lambda: backend.weighted_gradient(circuit, params, measured, weights),
        )


def _noisy() -> tuple[Circuit, NoiseModel]:
    """Errors and a measurement on qubits in mixed order."""
    gates = [
        ("h", (2,)),
        ("cx", (2, 0)),
        ("ry", (1,), 0.7),
        ("ccx", (1, 2, 0)),
        ("measure", (2,), 0),
        ("if", (), ("bit", 0), (("x", (1,)),), ()),
        ("rxx", (0, 1), 0.4),
        ("reset", (0,)),
        ("h", (0,)),
    ]
    noise = NoiseModel(depolarizing=0.05, amplitude_damping=0.1, readout=0.02)
    return Circuit(3, gates), noise


def check_backend(backend: str | Backend, atol: float = 1e-6) -> None:
    """Compare a backend with PennyLane on circuits that use every gate.

    It compares states (with their global phase), probabilities, expectation
    values and gradients, also for a batch of parameters (with
    :meth:`~qcml.backends.base.Backend.weighted_gradient`), and the density matrix
    of a circuit with noise and a measurement, which uses the backend's
    :meth:`~qcml.backends.base.Backend.apply_kraus`.

    Args:
        backend: A backend or its name.
        atol: Largest difference allowed.

    Raises:
        ValueError: Lists everything that failed or differs.

    Example:
        >>> from qcml.backends import check_backend
        >>> check_backend("pennylane")
    """
    from qcml.backends import get_backend

    if isinstance(backend, str):
        backend = get_backend(backend)
    try:
        reference = get_backend("pennylane")
    except ImportError:  # not installed
        reference = get_backend()
    problems = []
    try:
        circuit, noise = _noisy()
        want = reference.density_matrix(circuit, noise=noise)
        got = np.asarray(backend.density_matrix(circuit, noise=noise))
        if got.shape != want.shape or not np.allclose(got, want, rtol=0, atol=atol):
            problems.append("noise: the density matrix differs from qcml's")
    except Exception as error:
        problems.append(f"noise: failed with {error!r}")
    for name, circuit, params in _circuits():
        expected = dict(_results(reference, circuit, params))
        try:
            found = list(_results(backend, circuit, params))
        except Exception as error:
            problems.append(f"{name}: failed with {error!r}")
            continue
        for what, compute in found:
            want = np.asarray(expected[what]())
            try:
                got = np.asarray(compute())
            except Exception as error:
                problems.append(f"{name}, {what}: failed with {error!r}")
                continue
            if got.shape != want.shape:
                problems.append(
                    f"{name}, {what}: differs from PennyLane, shape {got.shape} "
                    f"instead of {want.shape}"
                )
            elif not np.allclose(got, want, rtol=0, atol=atol):
                worst = np.abs(got - want).max()
                problems.append(
                    f"{name}, {what}: differs from PennyLane by {worst:.3g}"
                )
    if problems:
        raise ValueError("the backend does not pass the check:\n" + "\n".join(problems))
