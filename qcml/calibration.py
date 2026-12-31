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
r"""A noise model from the calibration data of a chip.

IBM publishes, for each of its chips, the decay times and readout errors of the
qubits and the error and length of every gate (the *backend properties* format
of McKay et al., 2018, arXiv:1809.03452). The model built from them follows
Georgopoulos, Emary and Zuliani (2021, arXiv:2101.02109): after each gate a
depolarizing error, then relaxation and dephasing for the time of the gate; and
errors when the qubits are read.

Versions read: arXiv:1809.03452v1 and arXiv:2101.02109v4.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from qcml.noise import (
    GateError,
    NoiseModel,
    depolarizing_channel,
    thermal_relaxation_channel,
)

__all__ = ["noise_model_from_properties"]

_SECONDS = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "ns": 1e-9}
# The chip's gate, and the gate of qcml that stands for the same pulses.
# sx is rx(pi/2); ecr is cx up to one-qubit gates.
_GATES = {
    "x": "x",
    "sx": "rx",
    "rx": "rx",
    "cx": "cx",
    "ecr": "cx",
    "cz": "cz",
    "rzz": "rzz",
}


def _values(parameters: list) -> dict[str, float]:
    """``{name: value}``, times in seconds."""
    return {
        p["name"]: p["value"] * _SECONDS.get(p.get("unit", ""), 1.0) for p in parameters
    }


def _depolarizing_probability(
    error: float, duration: float, times: list, subtract_relaxation: bool
) -> float:
    """Strength of the depolarizing error that gives the reported gate error.

    The average gate fidelity is ``(d F + 1) / (d + 1)`` with the process
    fidelity ``F``. Relaxation after depolarizing with probability ``p`` has
    ``F = (1 - q) F_relax + q / d**2``, where ``q = p d**2 / (d**2 - 1)``.
    """
    d = 2 ** len(times)
    wanted = ((d + 1) * (1 - error) - 1) / d
    relaxation = 1.0
    if subtract_relaxation:
        for t1, t2 in times:
            kraus = thermal_relaxation_channel(duration, t1, t2).kraus
            relaxation *= sum(abs(np.trace(k)) ** 2 for k in kraus) / 4
    q = (relaxation - wanted) / (relaxation - 1 / d**2)
    return float(np.clip(q * (1 - 1 / d**2), 0, 1))


def noise_model_from_properties(
    properties: dict | str | Path,
    qubits: Sequence[int] | None = None,
    subtract_relaxation: bool = True,
) -> NoiseModel:
    """The noise model of a chip.

    Only the chip's own gates have errors; simulating another one raises an
    error. They are ``x``, ``rx`` (for ``sx``), ``cx`` or ``cz`` or ``rzz`` in
    the listed directions, and the free ``rz``, ``p``, ``z``, ``s``, ``t``. On a
    chip with ``ecr`` gates, ``cx`` stands for ``ecr``.

    Args:
        properties: The backend properties, as a dictionary or a JSON file, for
            example from ``backend.properties().to_dict()`` in Qiskit.
        qubits: The chip's qubits to use; qubit ``i`` of a circuit is
            ``qubits[i]``. Default: all of them, in order.
        subtract_relaxation: The reported gate error includes the relaxation
            during the gate. ``True`` makes depolarizing and relaxation together
            give the reported error. ``False`` takes it for depolarizing alone,
            as Georgopoulos et al. do, which counts relaxation twice.

    Returns:
        A model with ``t1``, ``t2``, ``readout``, ``durations``, one
        :class:`~qcml.noise.GateError` per gate and ``native``.

    Raises:
        ValueError: For missing values or unknown qubits.
    """
    if isinstance(properties, str | Path):
        properties = json.loads(Path(properties).read_text(encoding="utf-8"))
    if not isinstance(properties, dict) or not all(
        isinstance(properties.get(key), list) for key in ("qubits", "gates")
    ):
        raise ValueError(
            "properties must be backend properties: a dictionary (or JSON file) "
            "with the lists 'qubits' and 'gates'"
        )
    try:
        return _noise_model(properties, qubits, subtract_relaxation)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(
            f"these backend properties have the wrong form: {error!r}"
        ) from error


def _noise_model(properties, qubits, subtract_relaxation) -> NoiseModel:
    chip = properties["qubits"]
    qubits = list(range(len(chip)) if qubits is None else qubits)
    if len(set(qubits)) != len(qubits) or any(
        q not in range(len(chip)) for q in qubits
    ):
        raise ValueError(f"qubits must be different numbers below {len(chip)}")
    position = {q: i for i, q in enumerate(qubits)}

    t1s, t2s, readout, durations = [], [], [], {}
    for i, q in enumerate(qubits):
        values = _values(chip[q])
        try:
            t1, t2 = values["T1"], values["T2"]
            wrong = values.get("readout_error")
            pair = (
                values.get("prob_meas1_prep0", wrong),
                values.get("prob_meas0_prep1", wrong),
            )
        except KeyError as missing:
            raise ValueError(
                f"qubit {q} has no {missing.args[0]}; choose other qubits with qubits="
            ) from None
        if None in pair or not (t1 > 0 and t2 > 0):
            raise ValueError(f"qubit {q} has no readout error or a time of 0")
        t1s.append(t1)
        t2s.append(min(t2, 2 * t1))  # calibration noise can exceed the limit
        readout.append(pair)
        if "readout_length" in values:
            durations["measure", (i,)] = values["readout_length"]

    errors, native, broken = [], {}, []
    for gate in properties["gates"]:
        if not all(q in position for q in gate["qubits"]):
            continue
        at = tuple(position[q] for q in gate["qubits"])
        values = _values(gate["parameters"])
        length = values.get("gate_length", 0.0)
        if gate["gate"] == "reset":
            durations["reset", at] = length
        name = _GATES.get(gate["gate"])
        if name is None or at in native.get(name, ()):
            continue  # virtual, or sx and rx of one qubit (same pulse)
        error = values.get("gate_error", 0.0)
        if error >= 1:  # how a gate that failed calibration is reported
            broken.append((gate["gate"], tuple(gate["qubits"])))
            continue
        native.setdefault(name, []).append(at)
        durations[name, at] = length
        p = _depolarizing_probability(
            error, length, [(t1s[i], t2s[i]) for i in at], subtract_relaxation
        )
        if p:
            channel = depolarizing_channel(p, len(at))
            where = at if len(at) > 1 else (at[0],)
            errors.append(GateError(channel, gates=[name], qubits=where))
    if broken:
        warnings.warn(
            f"{len(broken)} gates have error 1 (not working) and are left out, "
            f"such as {broken[0]}",
            stacklevel=2,
        )
    return NoiseModel(
        t1=t1s,
        t2=t2s,
        readout=readout,
        durations=durations,
        errors=errors,
        native=native,
    )
