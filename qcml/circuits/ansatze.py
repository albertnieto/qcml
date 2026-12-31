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

"""Ansatze: the trainable part of a circuit.

Each :class:`Ansatz` knows the shape of its weights and how to apply them.
``full``, ``ring``, ``nq`` and ``none`` are small blocks used inside hybrid
networks. ``qcnn``, ``one_kernel``, ``two_kernels`` and ``two_design`` are
whole quantum classifiers for amplitude-encoded images; their pooling uses
mid-circuit measurements and their weights are expected in ``[0, 1]``
(they are mapped to ``[-pi, pi]``).

Source: the ansatze compared in arXiv:2506.20355v2, Sections II and III (no
entanglement, full, ring, NQ, QCNN, two kernels, the simplified two design; the QCNN
idea is Cong et al., arXiv:1810.03787). ``full`` and ``two_design`` are PennyLane's
``StronglyEntanglingLayers`` and ``SimplifiedTwoDesign``. ``one_kernel`` is not in that
paper: it is the single-filter form of ``two_kernels``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pennylane as qml


@dataclass(frozen=True)
class Ansatz:
    """A trainable block.

    Attributes:
        shape: ``shape(n_wires, layers, levels)``, the shape of the weights.
        apply: ``apply(weights, wires, layers, seed, levels)`` places the
            operations.
        keep: ``keep(n_wires, layers, levels)``, the qubits (positions in ``wires``) still
            carrying information at the end.
    """

    shape: Callable[[int, int], tuple[int, ...]]
    apply: Callable
    keep: Callable[[int, int], list[int]]


def _all(n_wires, layers=1, levels=None):
    return list(range(n_wires))


# --- blocks for hybrid networks ---------------------------------------------


def _none_apply(weights, wires, layers=1, seed=0, levels=None):
    """No entanglement: each qubit gets RZ or nothing, chosen once by ``seed``."""
    used = np.random.default_rng(seed).integers(0, 2, size=len(wires))
    for i, wire in enumerate(wires):
        if used[i]:
            qml.RZ(weights[i], wires=wire)


def _full_apply(weights, wires, layers=1, seed=0, levels=None):
    qml.StronglyEntanglingLayers(weights, wires=wires)


def _ring_apply(weights, wires, layers=1, seed=0, levels=None):
    wires = list(wires)
    for i, wire in enumerate(wires):
        qml.RY(weights[i, 0], wires=wire)
        qml.RZ(weights[i, 1], wires=wire)
    for i, wire in enumerate(wires):
        qml.CZ(wires=[wire, wires[(i + 1) % len(wires)]])


def _nq_apply(weights, wires, layers=1, seed=0, levels=None):
    """Three rounds of RY, RZ on all but the last qubit, CNOTs in between."""
    wires = list(wires)
    n = len(wires)
    for block in range(3):
        for i in range(n - 1):
            qml.RY(weights[i + 4 * block, 0], wires=wires[i])
            qml.RZ(weights[i + 4 * block, 1], wires=wires[i])
        if block < 2:
            for i in range(n - 2):
                qml.CNOT(wires=[wires[-i - 3], wires[-i - 2]])


# --- whole quantum classifiers ----------------------------------------------


def _scale(weights):
    return weights * 2 * math.pi - math.pi


def _design_size(n_wires, layers):
    return (n_wires - 1) * layers * 2 + n_wires


def _design(weights, wires, layers):
    """``SimplifiedTwoDesign`` from a flat weight vector."""
    n = len(wires)
    qml.SimplifiedTwoDesign(
        initial_layer_weights=weights[:n],
        weights=weights[n:].reshape((layers, n - 1, 2)),
        wires=wires,
    )


def _two_design_apply(weights, wires, layers=10, seed=0, levels=None):
    _design(_scale(weights), list(wires), layers)


def _qcnn_layout(n_wires, levels=None):
    """Sizes of the convolution and pooling blocks of each QCNN level."""
    active, dropped, blocks = n_wires, 0, []
    for _ in range(levels or int(math.log2(n_wires))):
        conv = active + dropped
        if active % 2:
            active, dropped = active - 1, dropped + 1
        active //= 2
        blocks.append((conv, active))
    return blocks, active + dropped


def _qcnn_shape(n_wires, layers=10, levels=None):
    blocks, n_dense = _qcnn_layout(n_wires, levels)
    size = sum(15 * conv + 3 * pool for conv, pool in blocks)
    return (size + _design_size(n_dense, layers),)


def _qcnn_apply(weights, wires, layers=10, seed=0, levels=None):
    """``levels`` (default log2(n)) of convolution and pooling, then a two-design.

    ``layers`` is the depth of the final two-design.
    """
    weights = _scale(weights)
    active, dropped = list(wires), []
    offset = 0
    for conv_size, pool_size in _qcnn_layout(len(active), levels)[0]:
        conv = sorted(active + dropped)
        n = len(conv)
        # The reference layout reserves conv_size unitaries and uses one per pair.
        unitaries = weights[offset : offset + 15 * conv_size].reshape((-1, 15))
        starts = list(range(0, n, 2)) + (list(range(1, n, 2)) if n != 2 else [])
        for k, i in enumerate(starts):
            qml.ArbitraryUnitary(unitaries[k], wires=[conv[i], conv[(i + 1) % n]])
        offset += 15 * conv_size
        if len(active) % 2:
            dropped.append(active.pop())
        half = len(active) // 2
        pool = weights[offset : offset + 3 * pool_size].reshape((-1, 3))
        for k, (source, sink) in enumerate(zip(active[:-half], active[half:])):
            qml.cond(qml.measure(sink), qml.U3)(*pool[k], source)
        offset += 3 * pool_size
        active = active[:-half]
    _design(weights[offset:], active + dropped, layers)


def _qcnn_keep(n_wires, layers=10, levels=None):
    active, dropped = list(range(n_wires)), []
    for _ in range(levels or int(math.log2(n_wires))):
        if len(active) % 2:
            dropped.append(active.pop())
        active = active[: len(active) // 2]
    return sorted(active + dropped)


def _one_kernel_shape(n_wires, layers=10, levels=None):
    levels = levels or 1
    return (18 * levels + _design_size(n_wires - levels, layers),)


def _one_kernel_apply(weights, wires, layers=10, seed=0, levels=None):
    """``levels`` times: a unitary on two neighbours, one of which is pooled."""
    levels = levels or 1
    weights = _scale(weights)
    wires = list(wires)
    for k in range(levels):
        block = weights[18 * k : 18 * (k + 1)]
        qml.ArbitraryUnitary(block[:15], wires=[wires[k], wires[k + 1]])
        qml.cond(qml.measure(wires[k]), qml.U3)(*block[15:], wires[k + 1])
    _design(weights[18 * levels :], wires[levels:], layers)


def _one_kernel_keep(n_wires, layers=10, levels=None):
    return list(range(levels or 1, n_wires))


def _two_kernels_shape(n_wires, layers=10, levels=None):
    levels = levels or 1
    return (36 * levels + _design_size(n_wires - 2 * levels, layers),)


def _two_kernels_apply(weights, wires, layers=10, seed=0, levels=None):
    """``levels`` times: two unitaries on two pairs, one qubit of each pooled."""
    levels = levels or 1
    weights = _scale(weights)
    active = list(wires)
    for k in range(levels):
        blocks = [weights[18 * (op * levels + k) :][:18] for op in range(2)]
        for op, block in enumerate(blocks):
            qml.ArbitraryUnitary(block[:15], wires=active[2 * op : 2 * op + 2])
        for op, block in enumerate(blocks):
            source, sink = active[2 * op], active[2 * op + 1]
            qml.cond(qml.measure(source), qml.U3)(*block[15:], sink)
        active = [w for i, w in enumerate(active) if i not in (0, 2)]
    _design(weights[36 * levels :], active, layers)


def _two_kernels_keep(n_wires, layers=10, levels=None):
    keep = list(range(n_wires))
    for _ in range(levels or 1):
        keep = [w for i, w in enumerate(keep) if i not in (0, 2)]
    return keep


ANSATZE: dict[str, Ansatz] = {
    "none": Ansatz(lambda n, layers=1, levels=None: (n,), _none_apply, _all),
    "full": Ansatz(lambda n, layers=2, levels=None: (layers, n, 3), _full_apply, _all),
    "ring": Ansatz(lambda n, layers=1, levels=None: (3 * n, 2), _ring_apply, _all),
    "nq": Ansatz(lambda n, layers=1, levels=None: (3 * n, 2), _nq_apply, _all),
    "two_design": Ansatz(
        lambda n, layers=10, levels=None: (_design_size(n, layers),),
        _two_design_apply,
        _all,
    ),
    "qcnn": Ansatz(_qcnn_shape, _qcnn_apply, _qcnn_keep),
    "one_kernel": Ansatz(_one_kernel_shape, _one_kernel_apply, _one_kernel_keep),
    "two_kernels": Ansatz(_two_kernels_shape, _two_kernels_apply, _two_kernels_keep),
}


def get_ansatz(name: str) -> Ansatz:
    """The ansatz called ``name``.

    Raises:
        ValueError: For an unknown name.
    """
    if name not in ANSATZE:
        raise ValueError(f"ansatz must be one of {sorted(ANSATZE)}, got {name!r}.")
    return ANSATZE[name]
