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

"""Checks of a circuit before training it.

Fisher information and effective dimension follow Abbas et al.
(arXiv:2011.00027). Expressibility and entangling capability follow Sim, Johnson and Aspuru-Guzik
(arXiv:1905.10876); the barren plateau test follows McClean et al.
(arXiv:1803.11173).

Versions read: arXiv:2011.00027v1 (Eq. 2), arXiv:1905.10876v1 (Eqs. 19 and 21) and
arXiv:1803.11173v1 (Figure 2). Differs: the integral over the parameters in the
effective dimension is replaced by an average over random samples.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from qcml.algorithms.common import as_backend
from qcml.backends import Backend
from qcml.circuits import Circuit, Parameter

_SHIFTABLE = frozenset({"rx", "ry", "rz", "p", "rxx", "ryy", "rzz"})


def _random_states(circuit: Circuit, count: int, rng, backend) -> np.ndarray:
    backend = as_backend(backend)
    if circuit.n_params == 0:
        return np.tile(np.asarray(backend.state(circuit)), (count, 1))
    params = rng.uniform(0, 2 * np.pi, (count, circuit.n_params))
    return np.asarray(backend.state(circuit, params))


def expressibility(
    circuit: Circuit,
    n_pairs: int = 5000,
    bins: int = 75,
    seed: int = 0,
    backend: str | Backend = "qcml",
) -> float:
    r"""How close the states of a circuit are to random states (Sec. II A).

    The fidelities ``F = |<psi(a)|psi(b)>|^2`` of random parameter pairs are
    counted in ``bins`` bins, and compared with those of Haar random states,
    ``P(F) = (N - 1) (1 - F)^(N - 2)`` with ``N = 2**n``, by the
    Kullback-Leibler divergence. **Lower means more expressible**; 0 is the best.
    The value depends on ``bins`` and ``n_pairs``, so compare circuits with the
    same ones. The paper uses 75 bins and 5000 fidelities.

    Args:
        circuit: Its parameters are drawn uniformly from ``[0, 2 pi)``.
        n_pairs: Number of fidelities.
        bins: Number of equal bins between 0 and 1.
        seed: Seed of the parameters.
        backend: Name or :class:`~qcml.backends.Backend`.

    Raises:
        ValueError: If ``n_pairs`` or ``bins`` is too small.

    Examples:
        >>> from qcml.algorithms import expressibility
        >>> from qcml.circuits import Circuit
        >>> round(expressibility(Circuit(1, [])), 2)  # one state only
        4.32
    """
    if n_pairs < 1:
        raise ValueError(f"n_pairs must be at least 1, got {n_pairs}")
    if bins < 2:
        raise ValueError(f"bins must be at least 2, got {bins}")
    rng = np.random.default_rng(seed)
    first = _random_states(circuit, n_pairs, rng, backend)
    second = _random_states(circuit, n_pairs, rng, backend)
    fidelities = np.abs(np.sum(first.conj() * second, axis=1)) ** 2
    counts, edges = np.histogram(np.clip(fidelities, 0, 1), bins=bins, range=(0, 1))
    used = counts > 0
    seen = counts[used] / n_pairs
    low, high = edges[:-1][used], edges[1:][used]
    # Chance of a bin for Haar states: (1 - low)^(N-1) - (1 - high)^(N-1).
    # In logarithms, because it gets too small for floating point numbers.
    power = 2**circuit.n_qubits - 1
    with np.errstate(divide="ignore"):
        log_haar = power * np.log1p(-low) + np.log1p(
            -(((1 - high) / (1 - low)) ** power)
        )
    return float(np.sum(seen * (np.log(seen) - log_haar)))


def meyer_wallach(states) -> np.ndarray:
    """The entanglement measure ``Q`` of each state (Eq. 19).

    ``Q = 2 (1 - mean_j tr(rho_j^2))``, with ``rho_j`` the state of qubit ``j``
    alone: 0 when no qubit is entangled, 1 at most.

    Args:
        states: State vectors, shape ``(..., 2**n)``.
    """
    states = np.asarray(states)
    n = states.shape[-1].bit_length() - 1
    batch = states.shape[:-1]
    purity = 0.0
    for j in range(n):
        split = states.reshape(batch + (2**j, 2, -1))
        rho = np.einsum("...iaj,...ibj->...ab", split, split.conj())
        purity = purity + np.sum(np.abs(rho) ** 2, axis=(-2, -1))
    return 2 * (1 - purity / n)


def entangling_capability(
    circuit: Circuit,
    n_samples: int = 5000,
    seed: int = 0,
    backend: str | Backend = "qcml",
) -> float:
    """Average :func:`meyer_wallach` over random parameters (Eq. 21).

    Raises:
        ValueError: If ``n_samples`` is below 1.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be at least 1, got {n_samples}")
    rng = np.random.default_rng(seed)
    return float(meyer_wallach(_random_states(circuit, n_samples, rng, backend)).mean())


def random_layered_circuit(
    n_qubits: int, layers: int, seed: int | np.random.Generator = 0
) -> Circuit:
    """The random circuit of McClean et al. (Fig. 2).

    ``ry(pi/4)`` on every qubit, then ``layers`` times: a rotation about a
    randomly chosen axis (X, Y or Z) on every qubit, and ``cz`` along the chain.
    Every rotation has its own parameter.

    Args:
        n_qubits: Number of qubits.
        layers: Number of layers.
        seed: Seed, or a generator, that picks the axes.
    """
    rng = np.random.default_rng(seed)
    gates: list[tuple] = [("ry", (q,), np.pi / 4) for q in range(n_qubits)]
    count = 0
    for _ in range(layers):
        for qubit in range(n_qubits):
            name = ("rx", "ry", "rz")[rng.integers(3)]
            gates.append((name, (qubit,), Parameter(count)))
            count += 1
        gates += [("cz", (q, q + 1)) for q in range(n_qubits - 1)]
    return Circuit(n_qubits, gates)


def _check_shift(circuit: Circuit, parameter: int) -> None:
    uses = [
        (gate[0], value)
        for gate in circuit.gates
        for value in gate[2:]
        if isinstance(value, Parameter) and value.index == parameter
    ]
    if not uses:
        raise ValueError(f"no parameter number {parameter} in the circuit")
    name, value = uses[0]
    if len(uses) != 1 or name not in _SHIFTABLE or abs(value.scale) != 1:
        raise ValueError(
            f"parameter {parameter} must be used once, unscaled, in one of "
            f"{sorted(_SHIFTABLE)}"
        )


def gradient_variance(
    circuit: Circuit | Callable[[np.random.Generator], Circuit],
    observable: Sequence[tuple[str, float]],
    parameter: int = 0,
    n_samples: int = 200,
    seed: int = 0,
    backend: str | Backend = "qcml",
) -> tuple[float, float]:
    """Mean and variance of one gradient component at random points.

    A **barren plateau** is a variance that falls exponentially with the number
    of qubits: run this for growing sizes and see whether it does. McClean et
    al. show it for deep random circuits.

    Args:
        circuit: A circuit, or a function that takes a random generator and
            returns a circuit (to average over random circuits, as the paper
            does).
        observable: ``(word, coefficient)`` pairs.
        parameter: Which gradient component; used once, in a rotation.
        n_samples: Number of random points, uniform in ``[0, 2 pi)``.
        seed: Seed of the points.
        backend: Name or :class:`~qcml.backends.Backend`.

    Returns:
        ``(mean, variance)``.

    Raises:
        ValueError: If the parameter shift rule does not fit the parameter.
    """
    backend = as_backend(backend)
    rng = np.random.default_rng(seed)

    def slopes(made: Circuit, points: np.ndarray) -> np.ndarray:
        _check_shift(made, parameter)
        step = np.zeros(made.n_params)
        step[parameter] = np.pi / 2
        both = np.vstack([points + step, points - step])
        values = np.asarray(backend.expectation(made, observable, both))
        plus, minus = np.split(values, 2)
        return (plus - minus) / 2

    if isinstance(circuit, Circuit):
        _check_shift(circuit, parameter)
        found = slopes(
            circuit, rng.uniform(0, 2 * np.pi, (n_samples, circuit.n_params))
        )
    else:
        found = []
        for _ in range(n_samples):
            made = circuit(rng)
            found.append(slopes(made, rng.uniform(0, 2 * np.pi, (1, made.n_params))))
        found = np.concatenate(found)
    return float(np.mean(found)), float(np.var(found))


def fisher_information(probabilities: Callable, params, inputs) -> np.ndarray:
    r"""How strongly the outputs of a model react to each parameter.

    .. math::
        F(\theta) = \frac1N \sum_x \sum_y
        \frac{\nabla p(y|x;\theta)\,\nabla p(y|x;\theta)^T}{p(y|x;\theta)}

    Args:
        probabilities: ``probabilities(params, x)`` returns the chance of each
            outcome, written with JAX (a PennyLane QNode returning
            ``qml.probs`` with ``interface="jax"`` works).
        params: Shape ``(n_params,)``, or ``(n_sets, n_params)`` for one matrix
            per set.
        inputs: Data points, shape ``(N, n_features)``.

    Returns:
        ``(n_params, n_params)``, or ``(n_sets, n_params, n_params)``.

    Raises:
        ValueError: If the shapes do not fit.
    """
    params = np.asarray(params, dtype=float)
    inputs = np.asarray(inputs, dtype=float)
    if params.ndim not in (1, 2) or params.size == 0:
        raise ValueError("params must have shape (n_params,) or (n_sets, n_params)")
    if inputs.ndim != 2 or len(inputs) == 0:
        raise ValueError("inputs must have shape (N, n_features)")
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    def one(theta, x):
        p = probabilities(theta, x)
        slope = jax.jacrev(probabilities)(theta, x)
        # an outcome that cannot happen tells nothing
        weight = jnp.where(p > 1e-12, 1 / jnp.where(p > 1e-12, p, 1.0), 0.0)
        return (slope * weight[:, None]).T @ slope

    over_inputs = jax.jit(
        lambda theta: jax.vmap(one, in_axes=(None, 0))(theta, inputs).mean(axis=0)
    )
    sets = np.atleast_2d(params)
    out = np.stack([np.asarray(over_inputs(jnp.asarray(t))) for t in sets])
    return out if params.ndim == 2 else out[0]


def effective_dimension(
    probabilities: Callable,
    inputs,
    n_params: int | None = None,
    params=None,
    n_data: int | Sequence[int] = 1000,
    gamma: float = 1.0,
    n_samples: int = 100,
    seed: int = 0,
):
    r"""How many directions of the parameters matter for ``n_data`` data points.

    Abbas et al. (2021), Eq. 2, with the integral over the parameters replaced
    by an average over samples:

    .. math::
        d_{\gamma,n} = \frac{2 \log \mathbb E_\theta
        \sqrt{\det\big(1 + \kappa \hat F(\theta)\big)}}{\log \kappa},
        \qquad \kappa = \frac{\gamma n}{2\pi \log n},

    where :math:`\hat F` is the :func:`fisher_information` scaled so that its
    average trace is the number of parameters. Divide by the number of
    parameters to compare models of different sizes. Larger means the model
    uses more of its parameters; it does **not** by itself mean the model will
    predict better.

    Args:
        probabilities: As for :func:`fisher_information`.
        inputs: Data points from the distribution of interest.
        n_params: Number of parameters; ``n_samples`` sets are drawn uniformly
            from ``[0, 2 pi)``.
        params: Instead of ``n_params``, the parameter sets to average over, or
            one set (such as trained weights) for the value near it.
        n_data: Number of data points the model would be trained on, or a list.
        gamma: A constant in ``(0, 1]`` from the paper.
        n_samples: Number of parameter sets to draw.
        seed: Seed of the draws.

    Returns:
        A number, or one per entry of ``n_data``.

    Raises:
        ValueError: If the arguments do not fit, ``n_data`` is too small for
            the formula, or the model does not depend on its parameters.

    Examples:
        >>> import jax.numpy as jnp
        >>> from qcml.algorithms.diagnostics import effective_dimension
        >>> def one_angle_used_twice(theta, x):
        ...     p = jnp.cos((theta[0] + theta[1]) * x[0] / 2) ** 2
        ...     return jnp.array([p, 1 - p])
        >>> d = effective_dimension(one_angle_used_twice, [[1.0]], n_params=2)
        >>> round(float(d), 1)  # two parameters, one direction
        1.2
    """
    if (n_params is None) == (params is None):
        raise ValueError("give n_params or params, not both")
    if not 0 < gamma <= 1:
        raise ValueError(f"gamma must be in (0, 1], got {gamma}")
    if params is None:
        if n_params < 1 or n_samples < 1:
            raise ValueError("n_params and n_samples must be at least 1")
        rng = np.random.default_rng(seed)
        params = rng.uniform(0, 2 * np.pi, (n_samples, n_params))
    sizes = np.atleast_1d(np.asarray(n_data, dtype=float))
    if np.any(sizes <= 1):
        raise ValueError("n_data must be above 1")
    kappa = gamma * sizes / (2 * np.pi * np.log(sizes))
    if np.any(kappa <= 1):
        raise ValueError("n_data is too small: gamma n / (2 pi log n) must be above 1")
    matrices = fisher_information(probabilities, np.atleast_2d(params), inputs)
    d = matrices.shape[-1]
    trace = np.trace(matrices, axis1=1, axis2=2).mean()
    if trace <= 1e-12:
        raise ValueError("the outputs do not depend on the parameters")
    eigenvalues = np.clip(np.linalg.eigvalsh(d * matrices / trace), 0, None)
    out = []
    for k in kappa:
        half_logdet = 0.5 * np.log1p(k * eigenvalues).sum(axis=1)
        top = half_logdet.max()
        mean = top + np.log(np.exp(half_logdet - top).mean())
        out.append(2 * mean / np.log(k))
    return out[0] if np.ndim(n_data) == 0 else np.array(out)
