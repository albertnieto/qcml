# Copyright 2024 Albert Nieto

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import numpy as np
import pennylane as qml


def compute_bloch_vector(state) -> list[float]:
    """Return the Bloch vector ``[<X>, <Y>, <Z>]`` of a one-qubit state.

    For ``|psi> = alpha|0> + beta|1>`` the coordinates are
    ``x = 2 Re(conj(alpha) beta)``, ``y = 2 Im(conj(alpha) beta)`` and
    ``z = |alpha|^2 - |beta|^2``.

    Args:
        state: Complex vector with two entries (the amplitudes of ``|0>`` and
            ``|1>``).

    Returns:
        The three real coordinates.
    """
    alpha, beta = state[0], state[1]
    overlap = np.conj(alpha) * beta
    return [
        float(2 * np.real(overlap)),
        float(2 * np.imag(overlap)),
        float(np.abs(alpha) ** 2 - np.abs(beta) ** 2),
    ]


def plot_bloch_vector(vectors, title="", color="b"):
    """Draw Bloch vectors on a Bloch sphere (needs the optional ``qutip``)."""
    try:
        import matplotlib.pyplot as plt
        from qutip import Bloch
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "plot_bloch_vector needs matplotlib and qutip. Install them with: pip install 'qcml[viz,bloch]'"
        ) from exc
    bloch = Bloch()
    for vec in vectors:
        bloch.add_vectors(vec)
    bloch.vector_color = [color] * len(vectors)
    bloch.show()
    plt.title(title)
    plt.show()


def _one_qubit_device():
    return qml.device("default.qubit", wires=1)


def angle_embedding_vectors(thetas) -> list[list[float]]:
    """Bloch vectors of ``AngleEmbedding(theta, rotation="Y")`` for each theta."""

    @qml.qnode(_one_qubit_device())
    def circuit(theta):
        qml.AngleEmbedding(features=[theta], wires=[0], rotation="Y")
        return qml.state()

    return [compute_bloch_vector(circuit(theta)) for theta in thetas]


def amplitude_embedding_vectors(pairs) -> list[list[float]]:
    """Bloch vectors of ``AmplitudeEmbedding`` (normalised) for each pair."""

    @qml.qnode(_one_qubit_device())
    def circuit(x0, x1):
        qml.AmplitudeEmbedding(features=[x0, x1], wires=[0], normalize=True)
        return qml.state()

    return [compute_bloch_vector(circuit(x0, x1)) for x0, x1 in pairs]


def iqp_embedding_vectors(data) -> list[list[float]]:
    """Bloch vectors of a one-qubit ``IQPEmbedding`` for each value."""

    @qml.qnode(_one_qubit_device())
    def circuit(x):
        qml.IQPEmbedding(x, wires=[0])
        return qml.state()

    return [compute_bloch_vector(circuit([x])) for x in data]


def plot_angle_embedding(thetas):
    """Plot angle embeddings on the Bloch sphere."""
    plot_bloch_vector(
        angle_embedding_vectors(thetas),
        title="Bloch Sphere: Angle Embedding (R_y(θ))",
        color="b",
    )


def plot_amplitude_embedding(pairs):
    """Plot amplitude embeddings on the Bloch sphere."""
    plot_bloch_vector(
        amplitude_embedding_vectors(pairs),
        title="Bloch Sphere: Amplitude Embedding",
        color="r",
    )


def plot_iqp_embedding(data):
    """Plot IQP embeddings on the Bloch sphere."""
    plot_bloch_vector(
        iqp_embedding_vectors(data), title="Bloch Sphere: IQP Embedding", color="r"
    )


if __name__ == "__main__":
    plot_angle_embedding([x * np.pi / 10 for x in range(1, 11)])
    plot_amplitude_embedding([(x, x + 1) for x in range(1, 10)])
    plot_iqp_embedding(np.linspace(0, np.pi, 10))
