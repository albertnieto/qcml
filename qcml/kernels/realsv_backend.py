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

"""Quantum kernels computed by the realsv simulator.

This module only wraps :mod:`realsv.qml`, where the simulation lives. The
kernels it returns have the same form as the other qcml quantum kernels: a
function of two vectors with a ``.gram_matrix(X1, X2)`` fast path, so they work
with :class:`qcml.models.SVCCustom`, :func:`qcml.utils.kernel.compute_gram_matrix`
and :mod:`qcml.kernels.analysis`.

realsv is not a dependency of qcml. Install it separately (see
``docs/guides/realsv.md``); importing this module without it raises an
``ImportError`` that says so.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from qcml.kernels._shapes import pairwise

__all__ = ["realsv_fidelity_kernel", "realsv_projected_kernel", "require_realsv"]


def require_realsv() -> Any:
    """Import and return :mod:`realsv.qml`, or explain how to install realsv."""
    try:
        import realsv.qml as qml
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ImportError(
            "The realsv backend needs the realsv package, which is not publicly "
            "available yet. With access to it: "
            "pip install git+https://github.com/albertnieto/real-sv-"
        ) from error
    return qml


def _attach(pairwise, gram):
    pairwise.gram_matrix = gram
    return pairwise


def realsv_fidelity_kernel(feature_map="iqp", n_qubits: int | None = None, **options):
    r"""Fidelity kernel :math:`|\langle\phi(y)|\phi(x)\rangle|^2` simulated by realsv.

    Args:
        feature_map: ``"iqp"``, ``"havlicek"``, ``"angle"``, or a function
            ``x -> [(gate, qubits, params), ...]`` (see :mod:`realsv.qml`).
        n_qubits: Number of qubits (default: one per feature).
        **options: Options of a named feature map, such as ``repeats=2``.

    Returns:
        A kernel ``k(x1, x2)`` with ``k.gram_matrix(X1, X2)``.

    Example:
        >>> import numpy as np
        >>> k = realsv_fidelity_kernel("iqp")
        >>> x = np.array([0.1, 0.2, 0.3])
        >>> round(float(k(x, x)), 6)
        1.0
    """
    qml = require_realsv()

    def gram(X1, X2=None, **_):
        return qml.fidelity_gram(feature_map, X1, X2, n_qubits=n_qubits, **options)

    def kernel(x1, x2):
        return pairwise(gram, x1, x2)

    return _attach(kernel, gram)


def realsv_projected_kernel(
    feature_map="iqp",
    gamma: float | None = None,
    gamma_factor: float = 1.0,
    n_qubits: int | None = None,
    **options,
):
    r"""Projected quantum kernel (Huang et al., 2021) simulated by realsv.

    With ``gamma=None`` the bandwidth is ``gamma_factor / (n_features Var)``,
    computed from the first data set given to ``gram_matrix``. A single pair of
    vectors has no such data set, so pass ``gamma`` when you call the kernel on
    one pair.

    Example:
        >>> import numpy as np
        >>> k = realsv_projected_kernel("iqp", gamma=1.0)
        >>> x = np.array([0.1, 0.2, 0.3])
        >>> round(float(k(x, x)), 6)
        1.0
    """
    qml = require_realsv()

    def gram(X1, X2=None, **_):
        return qml.projected_gram(
            feature_map,
            X1,
            X2,
            gamma=gamma,
            gamma_factor=gamma_factor,
            n_qubits=n_qubits,
            **options,
        )

    def kernel(x1, x2):
        if gamma is None and np.ndim(x2) < 2:
            raise ValueError(
                "A single pair has no data to set the bandwidth: pass gamma=..., "
                "or use kernel.gram_matrix(X1, X2)."
            )
        return pairwise(gram, x1, x2)

    return _attach(kernel, gram)
