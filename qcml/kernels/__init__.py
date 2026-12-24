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

"""Classical and quantum kernel functions.

Classical kernels accept a ``backend`` argument (``"numpy"``, ``"jax"`` or
``"torch"``). Quantum kernels are built with PennyLane and are imported lazily,
so ``import qcml.kernels`` stays fast when only classical kernels are needed.
"""

from __future__ import annotations

import importlib
from typing import Any

from .analysis import (
    KernelConcentrationWarning,
    center_gram,
    check_gram,
    classical_shadows,
    depolarize_kernel,
    effective_dimension,
    geometric_difference,
    kernel_concentration,
    kernel_target_alignment,
    model_complexity,
    nearest_psd,
    normalize_trace,
    sample_kernel,
    shadow_gram,
)
from .approximation import NystromFeatures, RandomFourierFeatures
from .bandwidth import median_gamma
from .classical import (
    anova_kernel,
    arc_cosine_kernel,
    cauchy_kernel,
    chi_squared_kernel,
    cosine_kernel,
    exponential_chi2_kernel,
    gaussian_kernel,
    histogram_intersection_kernel,
    inverse_multiquadric_kernel,
    laplacian_kernel,
    linear_kernel,
    matern_kernel,
    periodic_kernel,
    polynomial_kernel,
    rational_quadratic_kernel,
    rbf_kernel,
    sigmoid_kernel,
    spectral_mixture_kernel,
)
from .combine import product_kernel, sum_kernel
from .multiple import learn_kernel_weights

_QUANTUM_KERNELS = (
    "separable_kernel",
    "projected_quantum_kernel",
    "iqp_embedding_kernel",
    "angle_embedding_kernel",
    "amplitude_embedding_kernel",
    "projected_quantum_features",
    "default_projected_gamma",
    "pauli_feature_map_kernel",
    "z_feature_map_kernel",
    "zz_feature_map_kernel",
    "hardware_efficient_kernel",
    "covariant_kernel",
)

_CUSTOM_KERNELS = (
    "fidelity_kernel",
    "noisy_fidelity_kernel",
    "shadow_kernel",
    "projected_kernel",
    "pauli_observables",
    "train_kernel_alignment",
)

_QISKIT_KERNELS = (
    "qiskit_states",
    "qiskit_fidelity_kernel",
    "qiskit_projected_kernel",
)

_REALSV_KERNELS = ("realsv_fidelity_kernel", "realsv_projected_kernel")

__all__ = [
    "classical_shadows",
    "shadow_gram",
    "depolarize_kernel",
    "sample_kernel",
    "KernelConcentrationWarning",
    "kernel_concentration",
    "center_gram",
    "check_gram",
    "nearest_psd",
    "learn_kernel_weights",
    "NystromFeatures",
    "RandomFourierFeatures",
    "inverse_multiquadric_kernel",
    "cauchy_kernel",
    "exponential_chi2_kernel",
    "arc_cosine_kernel",
    "spectral_mixture_kernel",
    "median_gamma",
    "product_kernel",
    "sum_kernel",
    "effective_dimension",
    "geometric_difference",
    "kernel_target_alignment",
    "model_complexity",
    "normalize_trace",
    "anova_kernel",
    "chi_squared_kernel",
    "cosine_kernel",
    "gaussian_kernel",
    "histogram_intersection_kernel",
    "laplacian_kernel",
    "matern_kernel",
    "periodic_kernel",
    "rational_quadratic_kernel",
    "linear_kernel",
    "polynomial_kernel",
    "rbf_kernel",
    "sigmoid_kernel",
    *_QUANTUM_KERNELS,
    *_CUSTOM_KERNELS,
    *_QISKIT_KERNELS,
    *_REALSV_KERNELS,
]


def __getattr__(name: str) -> Any:
    if name in _QUANTUM_KERNELS:
        module = importlib.import_module(".quantum_kernels", __name__)
        return getattr(module, name)
    if name in _CUSTOM_KERNELS:
        module = importlib.import_module(".custom", __name__)
        return getattr(module, name)
    if name in _QISKIT_KERNELS:
        module = importlib.import_module(".qiskit_kernels", __name__)
        return getattr(module, name)
    if name in _REALSV_KERNELS:
        module = importlib.import_module(".realsv_backend", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
