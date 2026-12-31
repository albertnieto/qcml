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

"""The three architectures of arXiv:2506.20355.

arXiv versions of the works named above: arXiv:2506.20355v2.
"""

from __future__ import annotations

import math

import pennylane as qml
import torch
from torch import nn

from qcml.circuits.ansatze import get_ansatz
from qcml.circuits.measurements import expectation_values, pauli_string_observables
from qcml.circuits.orderings import amplitude_order
from qcml.nn.layers import QuantumConvolution, QuantumLinear


class HQNNParallel(nn.Module):
    """Classical convolutions, a layer of parallel circuits, then dense layers.

    Images of 16 or 32 pixels are reduced to 768 features. With
    ``quantum=False`` the circuits are removed (the classical baseline).

    Raises:
        ValueError: For another image size.
    """

    def __init__(
        self, n_classes, in_channels=3, image_size=16, quantum=True, **quantum_kwargs
    ):
        super().__init__()
        if image_size not in (16, 32):
            raise ValueError(f"image_size must be 16 or 32, got {image_size}.")
        widths = [6, 12] if image_size == 16 else [6, 12, 24, 48]
        layers, channels = [], in_channels
        for i, width in enumerate(widths):
            layers += [
                nn.Conv2d(channels, width, 3, stride=1 if i == 0 else 2, padding=1),
                nn.LeakyReLU(),
            ]
            channels = width
        self.features = nn.Sequential(*layers)
        n_features = 768
        self.quantum = None
        if quantum:
            self.quantum = QuantumLinear(n_features, **quantum_kwargs)
            n_features = self.quantum.out_features
        self.head = nn.Sequential(
            nn.Linear(n_features, n_features),
            nn.LeakyReLU(),
            nn.Linear(n_features, n_features // 2),
            nn.LeakyReLU(),
            nn.Linear(n_features // 2, n_classes),
        )

    def forward(self, x):
        x = self.features(x).flatten(1)
        if self.quantum is not None:
            scale = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
            x = self.quantum(2 * math.pi * x / scale)
        return self.head(x)


class HQNNQuanv(nn.Module):
    """A quantum convolution, one classical convolution, then dense layers.

    With ``quantum=False`` the first layer is a classical convolution.
    ``as_published=True`` reproduces the code behind the paper, where the first
    dense layer was created after the optimiser and so was never trained (in
    the quantum model and in the baseline).
    """

    def __init__(
        self,
        n_classes,
        in_channels=3,
        image_size=16,
        quantum=True,
        kernel_size=2,
        n_filters=32,
        hidden=128,
        as_published=False,
        **quantum_kwargs,
    ):
        super().__init__()
        if quantum:
            self.first = QuantumConvolution(
                kernel_size, as_published=as_published, **quantum_kwargs
            )
            size = image_size - kernel_size + 1
            channels = in_channels * kernel_size**2
        else:
            self.first = nn.Sequential(
                nn.Conv2d(in_channels, n_filters, 3, stride=2, padding=1), nn.ReLU()
            )
            size = (image_size + 1) // 2
            channels = n_filters
        self.conv = nn.Conv2d(channels, n_filters, 3, stride=2, padding=1)
        size = (size + 1) // 2
        self.fc1 = nn.Linear(n_filters * size * size, hidden)
        self.fc2 = nn.Linear(hidden, n_classes)
        if as_published:
            self.fc1.requires_grad_(False)

    def forward(self, x):
        x = torch.relu(self.conv(self.first(x))).flatten(1)
        return self.fc2(torch.relu(self.fc1(x)))


class PureQuantumNet(nn.Module):
    """A single circuit on the amplitude-encoded image: QCNN and SEQNN.

    Args:
        ansatz: ``"qcnn"``, ``"one_kernel"``, ``"two_kernels"`` or ``"two_design"``.
        measurement: ``"z"``, ``"paulis"`` or ``"histogram"``. Class ``i`` is read
            from the ``i``-th qubit, Pauli string or outcome.
        ordering: See :func:`qcml.circuits.amplitude_order`.
        ansatz_layers: Depth of the final two-design (10 in the paper; 15 is its
            deeper variant).
        levels: Convolution and pooling levels before it. Default: log2(qubits)
            for ``qcnn``, 1 for ``one_kernel`` and ``two_kernels``.
        logit_scale: The outputs are multiplied by this before the softmax.

    Raises:
        ValueError: If the circuit cannot give one output per class.
    """

    def __init__(
        self,
        n_classes,
        in_channels=3,
        image_size=16,
        ansatz="qcnn",
        measurement="z",
        ordering="flat",
        ansatz_layers=10,
        levels=None,
        logit_scale=15.0,
        seed=42,
    ):
        super().__init__()
        n_pixels = image_size * image_size
        n_qubits = math.ceil(math.log2(in_channels * n_pixels))
        block = get_ansatz(ansatz)
        layers = ansatz_layers
        keep = block.keep(n_qubits, layers, levels)
        self.logit_scale = logit_scale
        self.n_classes = n_classes

        # Channel by channel, each channel in the chosen pixel order.
        order = torch.as_tensor(amplitude_order(ordering, image_size))
        position = torch.cat([order + c * n_pixels for c in range(in_channels)])
        self.register_buffer("position", position)
        self.n_amplitudes = 2**n_qubits

        if measurement == "z":
            if len(keep) < n_classes:
                raise ValueError(
                    f"{n_classes} classes but only {len(keep)} qubits to measure."
                )
            measure = lambda: expectation_values("z", keep[:n_classes])  # noqa: E731
        elif measurement == "paulis":
            observables = pauli_string_observables(keep, n_classes, seed=seed)
            measure = lambda: [qml.expval(o) for o in observables]  # noqa: E731
        elif measurement == "histogram":
            n_out = max(1, math.ceil(math.log2(n_classes)))
            measure = lambda: qml.probs(wires=keep[:n_out])  # noqa: E731
        else:
            raise ValueError(
                f"measurement must be z, paulis or histogram, got {measurement!r}."
            )

        generator = torch.Generator().manual_seed(seed)
        self.weights = nn.Parameter(
            torch.rand(block.shape(n_qubits, layers, levels), generator=generator)
        )
        wires = range(n_qubits)

        def circuit(x, weights):
            qml.AmplitudeEmbedding(x, wires=wires, normalize=True)
            block.apply(weights, wires, layers, seed, levels)
            return measure()

        self.qnode = qml.QNode(
            circuit,
            qml.device("default.qubit", wires=n_qubits),
            interface="torch",
            diff_method="backprop",
        )

    def forward(self, x):
        flat = x.flatten(1)
        state = flat.new_zeros((len(flat), self.n_amplitudes))
        state[:, self.position] = flat
        out = self.qnode(state, self.weights)
        if isinstance(out, (list, tuple)):
            out = torch.stack(list(out), dim=-1)
        return self.logit_scale * out[:, : self.n_classes].to(x.dtype)


__all__ = ["HQNNParallel", "HQNNQuanv", "PureQuantumNet"]
