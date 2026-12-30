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

"""Qubitization: a walk whose phases are the eigenvalues (Low and Chuang, 2019).

Source: Low and Chuang, arXiv:1610.06546v3, the "iterate" of Section 4 (the block
encoding turned into a walk whose eigenphases are functions of the eigenvalues), used in
Theorem 1. Differs: only the walk is built here, for an encoding that is its own inverse; the signal
processing that the paper puts on top of it is in :mod:`qcml.algorithms.qsvt`.
"""

from __future__ import annotations

import numpy as np

from qcml.algorithms.amplitude import phase_oracle
from qcml.algorithms.block_encoding import BlockEncoding
from qcml.circuits import Circuit


def qubitization_walk(encoding: BlockEncoding) -> Circuit:
    """``W = (2 |0><0| - I) U``, with ``|0>`` on the extra qubits of ``U``.

    For each eigenvalue ``lambda`` of the encoded matrix, ``W`` has the two
    phases ``+-arccos(lambda / alpha)``, and the corner of ``W^k`` is the
    Chebyshev polynomial ``T_k(A / alpha)``. Phase estimation on ``W`` therefore
    reads energies: ``lambda = alpha cos(2 pi phi)``.

    Args:
        encoding: From :func:`~qcml.algorithms.block_encode`, of a ``PauliSum``
            or a Hermitian matrix.

    Raises:
        ValueError: If the encoding is not its own inverse.
    """
    if not encoding.self_inverse:
        raise ValueError(
            "the walk needs an encoding that is its own inverse: "
            "a PauliSum or a Hermitian matrix"
        )
    m = encoding.n_ancillas
    reflect = phase_oracle(m, ["0" * m]).gates  # I - 2|0><0|
    return Circuit(
        encoding.circuit.n_qubits,
        [*encoding.circuit.gates, *reflect, ("gphase", (), np.pi)],
    )
