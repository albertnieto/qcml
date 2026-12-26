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
"""Noise learning: the noise put into a simulator must come out again."""

from __future__ import annotations

from math import exp

import numpy as np
import pytest

from qcml.backends import get_backend
from qcml.circuits import Circuit
from qcml.noise import GateError, NoiseModel
from qcml.noise_learning import learn_gate_noise, pauli_lindblad_channel

BACKEND = get_backend("pennylane")


def device(noise):
    return lambda circuit: BACKEND.probabilities(circuit, noise=noise)


def test_one_rate_is_a_pauli_channel():
    """Eq. 1: chance (1 - exp(-2 lambda)) / 2 of the Pauli."""
    kraus = pauli_lindblad_channel({"X": 0.3}).kraus
    chances = sorted(np.linalg.norm(k) ** 2 / 2 for k in kraus)
    np.testing.assert_allclose(chances, [(1 - exp(-0.6)) / 2, (1 + exp(-0.6)) / 2])


@pytest.mark.parametrize(
    ("gate", "rates"),
    [
        # each word and its image under the gate have the same fidelity
        ("cx", {"XI": 0.01, "XX": 0.01, "IX": 0.02, "ZZ": 0.005, "IZ": 0.005}),
        ("cz", {"ZI": 0.02, "IZ": 0.01, "ZZ": 0.015}),
        ("h", {"Y": 0.03, "X": 0.01, "Z": 0.01}),
    ],
)
def test_noise_with_the_symmetry_is_learned_despite_spam(gate, rates):
    n = 1 if gate == "h" else 2
    error = GateError(pauli_lindblad_channel(rates), [gate])
    noise = NoiseModel(errors=[error], readout=[(0.03, 0.06)] * n)
    learned = learn_gate_noise(gate, device(noise), randomizations=1)
    for word, rate in learned.rates.items():
        assert rate == pytest.approx(rates.get(word, 0), abs=1e-9)
    np.testing.assert_allclose(learned.channel.choi(), error.channel.choi(), atol=1e-9)


def test_the_single_layer_way_needs_no_symmetry():
    rates = {"IZ": 0.03, "XI": 0.01}  # Z on the target alone breaks symmetry
    error = GateError(pauli_lindblad_channel(rates), ["cx"])
    noise = NoiseModel(errors=[error], readout=0.04)

    def run(circuit):
        # readout errors only when measuring: preparation is perfect
        return BACKEND.probabilities(circuit, noise=noise)

    exact = learn_gate_noise("cx", run, randomizations=1, pairs="single_layer")
    np.testing.assert_allclose(exact.channel.choi(), error.channel.choi(), atol=1e-9)
    assumed = learn_gate_noise("cx", run, randomizations=1)
    assert abs(assumed.rates["IZ"] - 0.03) > 0.005  # the known limit


def test_random_pauli_gates_turn_other_noise_into_pauli_noise():
    """Amplitude damping is not Pauli noise; a product of pairs stays right."""
    noise = NoiseModel(amplitude_damping=0.02)
    learned = learn_gate_noise("cz", device(noise), randomizations=8, seed=1)
    # ZI is kept by cz; damping shrinks Z by 0.98 per gate after twirling, and
    # the random Pauli gates damp as well (up to two one-qubit gates per step)
    assert 0.93 < learned.fidelities["ZI"] < 0.98


def test_the_learned_error_can_be_used():
    error = GateError(pauli_lindblad_channel({"IX": 0.05}), ["cx"])
    learned = learn_gate_noise(
        "cx", device(NoiseModel(errors=[error])), randomizations=1
    )
    circuit = Circuit(3, [("cx", (2, 0))])
    np.testing.assert_allclose(
        BACKEND.probabilities(circuit, noise=NoiseModel(errors=[learned.error()])),
        BACKEND.probabilities(circuit, noise=NoiseModel(errors=[error])),
        atol=1e-9,
    )


def test_with_a_limited_number_of_shots():
    rates = {"ZI": 0.02, "ZZ": 0.02}
    noise = NoiseModel(errors=[GateError(pauli_lindblad_channel(rates), ["cz"])])
    rng = np.random.default_rng(0)

    def run(circuit):
        probabilities = BACKEND.probabilities(circuit, noise=noise)
        return rng.multinomial(4000, probabilities / probabilities.sum()) / 4000

    learned = learn_gate_noise("cz", run, randomizations=2)
    assert learned.rates["ZZ"] == pytest.approx(0.02, abs=0.006)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"gate": "t"}, "gate must"),
        ({"pairs": "no"}, "pairs"),
        ({"depths": (2,)}, "depths"),
        ({"depths": (1, 3)}, "depths"),
        ({"randomizations": 0}, "randomizations"),
    ],
)
def test_bad_arguments(arguments, message):
    with pytest.raises(ValueError, match=message):
        learn_gate_noise(**{"gate": "cx", "run": None, **arguments})


def test_too_much_noise():
    with pytest.raises(ValueError, match="no signal"):
        learn_gate_noise("x", lambda c: np.array([0.5, 0.5]))


@pytest.mark.parametrize("rates", [{}, {"XQ": 0.1}, {"X": -0.1}, {"X": 0.1, "XX": 0}])
def test_bad_rates(rates):
    with pytest.raises(ValueError, match="Pauli words|negative"):
        pauli_lindblad_channel(rates)
