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

import inspect

import numpy as np
from sklearn.svm import SVC as SVC_base

from qcml.kernels import (
    anova_kernel,
    chi_squared_kernel,
    gaussian_kernel,
    histogram_intersection_kernel,
    laplacian_kernel,
    linear_kernel,
    polynomial_kernel,
    rbf_kernel,
    sigmoid_kernel,
)

# scikit-learn's own default for SVC(probability=...): False on older releases,
# a "deprecated" sentinel from 1.9 on. Using it avoids a FutureWarning on every fit.
_PROBABILITY_DEFAULT = (
    inspect.signature(SVC_base.__init__).parameters["probability"].default
)


class SVCCustom(SVC_base):
    """scikit-learn ``SVC`` that uses the kernels from :mod:`qcml.kernels`.

    Args:
        kernel: A qcml kernel name (``"rbf"``, ``"laplacian"``, ``"anova"``, ...),
            ``"precomputed"``, or any callable ``k(X, Y) -> Gram matrix``.
        **kernel_params: Extra keyword arguments for the qcml kernel, for
            example ``gamma=0.5`` for ``"laplacian"``.

    The other arguments are those of :class:`sklearn.svm.SVC`.
    """

    def __init__(
        self,
        C=1.0,
        kernel="rbf",
        degree=3,
        gamma="scale",
        coef0=0.0,
        shrinking=True,
        probability=_PROBABILITY_DEFAULT,
        tol=0.001,
        max_iter=-1,
        random_state=None,
        **kernel_params,
    ):
        # Define a mapping from string to kernel function
        kernel_map = {
            "sigmoid": sigmoid_kernel,
            "laplacian": laplacian_kernel,
            "anova": anova_kernel,
            "chi_squared": chi_squared_kernel,
            "histogram_intersection": histogram_intersection_kernel,
            "linear": linear_kernel,
            "polynomial": polynomial_kernel,
            "gaussian": gaussian_kernel,
            "rbf": rbf_kernel,
        }

        # Check if the kernel string is in the kernel map
        if kernel in kernel_map:
            kernel_function = kernel_map[kernel]

            def custom_kernel(X, Y):
                # qcml kernels broadcast over leading axes, so the whole Gram
                # matrix is computed in one vectorised call.
                X, Y = np.asarray(X), np.asarray(Y)
                return np.asarray(
                    kernel_function(X[:, None, :], Y[None, :, :], **kernel_params)
                )

            kernel = custom_kernel
        elif not callable(kernel) and kernel != "precomputed":
            raise ValueError(
                f"Unknown kernel '{kernel}' specified. Available kernels are: {list(kernel_map.keys())} or 'precomputed'."
            )

        super().__init__(
            C=C,
            kernel=kernel,
            degree=degree,
            gamma=gamma,
            coef0=coef0,
            shrinking=shrinking,
            probability=probability,
            tol=tol,
            max_iter=max_iter,
            random_state=random_state,
        )
