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
"""The same benchmark on an ideal, a noisy and a real quantum computer.

:func:`compare_backends` runs :func:`~qcml.bench.benchmark.run_benchmark` once
per backend, and :func:`noisy_backends` makes pretend machines with noise and a
limited number of *shots* (times each circuit is run and measured).

Example:
    >>> from qcml.bench import compare_backends, noisy_backends, summarize
    >>> from qcml.noise import NoiseModel
    >>> backends = noisy_backends({"noisy": NoiseModel(depolarizing=0.05)}, shots=100)
    >>> list(backends)
    ['ideal', 'noisy']
    >>> results = compare_backends(
    ...     ["SVC"], ["two_curves"], backends, seeds=[0], n_samples=40
    ... )
    >>> results[["model", "condition", "affected"]].values.tolist()
    [['SVC', 'ideal', False], ['SVC', 'noisy', False]]
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from qcml.bench.benchmark import (
    _backend_parameters,
    _resolve_model,
    run_benchmark,
)
from qcml.hardware import HardwareBackend, SimulatedDevice
from qcml.noise import NoiseModel

logger = logging.getLogger(__name__)

__all__ = ["compare_backends", "noisy_backends"]


def noisy_backends(
    noise: Mapping[str, NoiseModel | None],
    shots: int = 1024,
    *,
    seed: int = 0,
    simulator: str = "pennylane",
    ideal: bool = True,
) -> dict:
    """Simulated machines for :func:`compare_backends`.

    Args:
        noise: ``{label: NoiseModel}``. ``None`` instead of a model: no noise,
            only the limited number of shots.
        shots: Times each circuit is run.
        seed: Seed of the measurement results.
        simulator: Backend that computes the probabilities.
        ideal: Also include ``"ideal"``, the exact simulation without noise or
            shots.

    Returns:
        ``{label: backend}``. The same call gives the same scores again.

    Raises:
        ValueError: If a label is ``"ideal"`` while ``ideal`` is true.
    """
    if ideal and "ideal" in noise:
        raise ValueError('the label "ideal" is taken: rename it or pass ideal=False')
    out: dict = {"ideal": None} if ideal else {}
    for label, model in noise.items():
        out[label] = HardwareBackend(
            SimulatedDevice(noise=model, seed=seed, backend=simulator),
            shots=shots,
            max_total_shots=10**15,  # nothing is paid for a simulation
        )
    return out


def compare_backends(
    models,
    datasets,
    backends: Mapping,
    *,
    results_path: str | os.PathLike | None = None,
    **kwargs,
) -> pd.DataFrame:
    """How the scores change from one backend to another.

    Both training and testing run on the backend. Only qcml quantum models that
    take ``backend=`` can be moved; the others give the same scores every time,
    and the column ``affected`` is ``False`` for them.

    Args:
        models: As in :func:`~qcml.bench.benchmark.run_benchmark`.
        datasets: As there.
        backends: ``{label: backend}``, for example from
            :func:`noisy_backends`. ``None`` is the exact simulation; a
            :class:`~qcml.hardware.HardwareBackend` can be a real computer, with
            its limit on shots.
        results_path: ``runs.csv`` saves the condition ``noisy`` in
            ``runs.noisy.csv``, and so on.
        **kwargs: Other arguments of
            :func:`~qcml.bench.benchmark.run_benchmark`.

    Returns:
        The tables of ``run_benchmark``, one after another, with the columns
        ``condition`` and ``affected``. ``summarize`` and ``to_markdown`` keep
        the conditions apart.

    Raises:
        ValueError: For no backends, ``backend=``, or a label that cannot be part
            of a file name.
    """
    if not backends:
        raise ValueError("backends is empty")
    if "backend" in kwargs:
        raise ValueError("give backends in backends=, not backend=")
    if results_path is not None:
        bad = [label for label in backends if not label or set(label) & set("/\\")]
        if bad:
            raise ValueError(f"these labels cannot be part of a file name: {bad}")
    if not isinstance(models, Mapping):
        models = {m: m for m in models}
    affected = {}
    for label, spec in models.items():
        estimator, _ = _resolve_model(spec, kwargs.get("task", "classification"))
        affected[label] = bool(_backend_parameters(estimator))
        module = type(estimator).__module__
        if not affected[label] and module.startswith("qcml.models.quantum"):
            logger.warning(
                "%s cannot run on a backend: its scores ignore noise and shots",
                label,
            )
    tables = []
    for condition, backend in backends.items():
        path = None
        if results_path is not None:
            path = Path(results_path).with_suffix(f".{condition}.csv")
        table = run_benchmark(
            models, datasets, backend=backend, results_path=path, **kwargs
        )
        table.insert(2, "condition", condition)
        table.insert(3, "affected", table["model"].map(affected))
        tables.append(table)
    return pd.concat(tables, ignore_index=True)
