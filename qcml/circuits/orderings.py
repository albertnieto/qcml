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

"""Order in which the pixels of an image enter the amplitudes.

Two-qubit gates on neighbouring qubits mix fixed groups of amplitudes, so the
order decides which pixels a "quantum convolution" combines
(Lozano-Cruz et al., arXiv:2506.20355, appendix A).

Version read: arXiv:2506.20355v2, Figure 11. Differs: ``square`` and
``vertical_horizontal`` are the transpose of the figure (pixel ``(row, column)`` gets the
amplitude that the figure draws at ``(column, row)``), so which gate mixes which
direction is swapped. The code follows the authors' tables, which are indexed that way.
The ``random`` ordering is own design.
"""

from __future__ import annotations

import numpy as np

ORDERINGS = ("flat", "random", "square", "vertical_horizontal")


def amplitude_order(name: str, size: int, seed: int = 41) -> np.ndarray:
    """Position in the state vector of every pixel of a ``size`` x ``size`` image.

    Args:
        name: One of :data:`ORDERINGS`.
        size: Image height (= width). ``square`` and ``vertical_horizontal`` need a
            multiple of 4.
        seed: Seed of the ``random`` ordering.

    Returns:
        ``position`` of shape ``(size * size,)``: pixel ``i`` (row by row) goes to
        amplitude ``position[i]``.

    Raises:
        ValueError: For an unknown name or an unsuitable size.

    Example:
        >>> from qcml.circuits import amplitude_order
        >>> amplitude_order("square", 4)[:4].tolist()
        [0, 2, 4, 6]
    """
    if name not in ORDERINGS:
        raise ValueError(f"ordering must be one of {list(ORDERINGS)}, got {name!r}.")
    if name == "flat":
        return np.arange(size * size)
    if name == "random":
        table = np.arange(size * size)
        np.random.RandomState(seed).shuffle(table)
        table = table.reshape(size, size)
    else:
        if size % 4:
            raise ValueError(f"ordering {name!r} needs a size divisible by 4.")
        row, col = np.indices((size, size))
        if name == "square":
            table = (
                (row // 4) * (size // 2) * 8 + (col // 2) * 8 + (row % 4) * 2 + col % 2
            )
        else:
            table = (col // 4) * 4 * size + col % 4 + row * 4
    # The tables are indexed (column, row), as in the paper's code.
    return table.T.reshape(-1)
