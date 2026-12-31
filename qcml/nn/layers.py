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

"""Quantum circuits as PyTorch layers.

arXiv versions of the works named above: arXiv:2506.20355v2.
"""

from __future__ import annotations

import math

import pennylane as qml
import torch
from torch import nn

from qcml.circuits.ansatze import get_ansatz
from qcml.circuits.encodings import get_encoding, qaoa_weights_shape
from qcml.circuits.measurements import expectation_values


class _Circuit(nn.Module):
    """Encoding, ansatz and one expectation value per qubit, for a batch.

    ``as_published`` keeps behaviour of the code behind arXiv:2506.20355: QAOA
    weights drawn again at every call, the ``none`` ansatz choosing its gates
    again at every call and receiving no gradient, and (``frozen``) ansatz
    weights that are never trained.
    """

    def __init__(
        self,
        encoding,
        ansatz,
        measurement,
        n_qubits,
        encoding_layers=1,
        ansatz_layers=None,
        blocks=1,
        seed=0,
        frozen=False,
        as_published=False,
    ):
        super().__init__()
        if measurement not in ("x", "y", "z"):
            raise ValueError(f"measurement must be x, y or z, got {measurement!r}.")
        encode = get_encoding(encoding)
        block = get_ansatz(ansatz)
        ansatz_layers = ansatz_layers or (2 if ansatz == "full" else 1)
        self.n_qubits = n_qubits
        self.redraw = as_published and ansatz == "none"
        self.encoding_shape = None
        generator = torch.Generator().manual_seed(seed)

        def uniform(shape):
            return 2 * math.pi * torch.rand(shape, generator=generator)

        if encoding.startswith("qaoa"):
            self.encoding_shape = qaoa_weights_shape(n_qubits, encoding_layers)
            self.register_buffer("encoding_weights", uniform(self.encoding_shape))
        self.fresh_encoding = as_published and self.encoding_shape is not None
        weights = uniform((blocks, *block.shape(n_qubits, ansatz_layers)))
        if frozen or self.redraw:
            self.register_buffer("weights", weights)
        else:
            self.weights = nn.Parameter(weights)

        wires = range(n_qubits)
        device = qml.device("default.qubit", wires=n_qubits)

        def circuit(x, weights, encoding_weights):
            encode(x, wires, encoding_layers, encoding_weights)
            for b in range(blocks):
                gate_seed = int(torch.randint(2**31, ())) if self.redraw else seed
                block.apply(weights[b], wires, ansatz_layers, gate_seed)
            return expectation_values(measurement, wires)

        self.qnode = qml.QNode(
            circuit, device, interface="torch", diff_method="backprop"
        )

    def forward(self, x):
        encoding_weights = None
        if self.fresh_encoding:
            encoding_weights = torch.randn(self.encoding_shape, device=x.device)
        elif self.encoding_shape is not None:
            encoding_weights = self.encoding_weights
        out = self.qnode(x, self.weights, encoding_weights)
        return torch.stack(list(out), dim=-1).to(x.dtype)


class QuantumLinear(nn.Module):
    """Splits a feature vector into chunks, one independent circuit per chunk.

    Args:
        in_features: Length of the input; a multiple of the chunk size, which is
            ``n_qubits`` (``2**n_qubits`` for ``encoding="amplitude"``).
        n_qubits: Qubits per circuit. The output has ``n_qubits`` per chunk.
        encoding, ansatz, measurement: Names, see :mod:`qcml.circuits`.

    Raises:
        ValueError: If ``in_features`` cannot be split.
    """

    def __init__(
        self,
        in_features,
        n_qubits=8,
        encoding="angle_x",
        ansatz="full",
        measurement="z",
        encoding_layers=1,
        ansatz_layers=None,
        seed=0,
        as_published=False,
    ):
        super().__init__()
        self.chunk = 2**n_qubits if encoding == "amplitude" else n_qubits
        if in_features % self.chunk:
            raise ValueError(
                f"in_features={in_features} is not a multiple of {self.chunk}."
            )
        n_circuits = in_features // self.chunk
        self.out_features = n_circuits * n_qubits
        self.circuits = nn.ModuleList(
            _Circuit(
                encoding,
                ansatz,
                measurement,
                n_qubits,
                encoding_layers,
                ansatz_layers,
                seed=seed + i,
                as_published=as_published,
            )
            for i in range(n_circuits)
        )

    def forward(self, x):
        chunks = x.split(self.chunk, dim=1)
        return torch.cat([c(part) for c, part in zip(self.circuits, chunks)], dim=1)


class QuantumConvolution(nn.Module):
    """One small circuit slid over every patch of every channel (stride 1).

    An input ``(batch, C, H, W)`` gives ``(batch, C * q, H', W')`` with
    ``q = kernel_size**2`` qubits and ``H' = H - kernel_size + 1``. The same
    weights are used for all positions and channels. The ansatz is applied
    ``blocks`` times.

    ``as_published=True`` reproduces the layer used for arXiv:2506.20355: the
    weights are random and never trained, and the output is reshaped without
    reordering, which mixes qubits, channels and positions.
    """

    def __init__(
        self,
        kernel_size=2,
        encoding="angle_x",
        ansatz="full",
        measurement="z",
        encoding_layers=1,
        ansatz_layers=None,
        blocks=1,
        seed=0,
        as_published=False,
    ):
        super().__init__()
        self.kernel_size = kernel_size
        self.n_qubits = kernel_size**2
        self.as_published = as_published
        self.circuit = _Circuit(
            encoding,
            ansatz,
            measurement,
            self.n_qubits,
            encoding_layers,
            ansatz_layers,
            blocks=blocks,
            seed=seed,
            frozen=as_published,
            as_published=as_published,
        )

    def forward(self, x):
        batch, channels, height, width = x.shape
        k = self.kernel_size
        patches = x.unfold(2, k, 1).unfold(3, k, 1).reshape(-1, self.n_qubits)
        out = self.circuit(patches)
        h, w = height - k + 1, width - k + 1
        if self.as_published:
            return out.reshape(batch, -1, h, w)
        out = out.reshape(batch, channels, h, w, self.n_qubits)
        return out.permute(0, 1, 4, 2, 3).reshape(batch, -1, h, w)
