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

import logging

import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from qcml._validation import allow_batches

logger = logging.getLogger(__name__)


def kernel_transform(
    X_train,
    X_val,
    y_train,
    y_val,
    kernel_func,
    kernel_params=None,
    n_centers=10,
    scale_data=None,
    random_state=None,
):
    """
    Apply a kernel transformation to the training and validation data.

    Parameters:
    - X_train: Training data, shape (n_train_samples, n_features).
    - X_val: Validation data, shape (n_val_samples, n_features).
    - kernel_func: Kernel function to be applied.
    - kernel_params: Additional parameters for the kernel function.
    - n_centers: Number of centers to choose from X_train.
    - scale_data: 'standardization' or 'minmax' to choose the scaling method, or None for no scaling.
    - random_state: Seed for choosing the centers. Set it for reproducible benchmarks.

    Returns:
    - X_train_transformed: Transformed training data, shape (n_train_samples, n_centers).
    - X_val_transformed: Transformed validation data, shape (n_val_samples, n_centers).
    """
    # Optionally scale the data
    if scale_data == "standardization":
        scaler = StandardScaler()
    elif scale_data == "minmax":
        scaler = MinMaxScaler()
    else:
        scaler = None

    if scaler is not None:
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)

    logger.debug(
        f"Transforming data with kernel: {kernel_func.__name__}, parameters: {kernel_params}, and scaling with: {scale_data}"
    )
    # Choose random centers from X_train
    rng = np.random.default_rng(random_state)
    n_centers = min(n_centers, X_train.shape[0])
    indices = rng.choice(X_train.shape[0], size=n_centers, replace=False)
    centers = X_train[indices]

    # Ensure kernel_params is a dictionary
    if kernel_params is None:
        kernel_params = {}

    # Compute the kernel matrix for X_train and centers
    X_train_transformed = compute_gram_matrix(
        X_train, centers, kernel_func, **kernel_params
    )

    # Compute the kernel matrix for X_val and centers
    X_val_transformed = compute_gram_matrix(
        X_val, centers, kernel_func, **kernel_params
    )
    logger.debug(
        f"Transformation done: {kernel_func.__name__}, parameters: {kernel_params}, and scaling with: {scale_data}"
    )
    return X_train_transformed, X_val_transformed, y_train, y_val


def _blocked_vmap_gram(X1, X2, kernel_func, block_size=100, **kernel_params):
    """Evaluate a pairwise kernel on all pairs, ``block_size`` rows at a time."""
    import jax
    import jax.numpy as jnp

    def kernel(x1, x2):
        return kernel_func(x1, x2, **kernel_params)

    pairwise = jax.vmap(jax.vmap(kernel, in_axes=(None, 0)), in_axes=(0, None))
    rows = []
    for i in range(0, X1.shape[0], block_size):
        X1_block = X1[i : i + block_size]
        rows.append(
            jnp.concatenate(
                [
                    pairwise(X1_block, X2[j : j + block_size])
                    for j in range(0, X2.shape[0], block_size)
                ],
                axis=1,
            )
        )
    return jnp.concatenate(rows, axis=0)


def _blocked_broadcast_gram(X1, X2, kernel_func, block_size=100, **kernel_params):
    """Evaluate a broadcasting kernel on all pairs, ``block_size`` rows at a time.

    qcml kernels reduce over the last axis, so ``k(X1[:, None, :], X2[None])``
    returns the whole ``(n1, n2)`` block in one call, on any backend.
    """
    with allow_batches():
        rows = [
            kernel_func(
                X1[i : i + block_size, None, :], X2[None, :, :], **kernel_params
            )
            for i in range(0, X1.shape[0], block_size)
        ]
    if all(isinstance(r, np.ndarray) for r in rows):
        return np.concatenate(rows, axis=0)
    if type(rows[0]).__module__.startswith("torch"):
        import torch

        return torch.cat(rows, dim=0)
    import jax.numpy as jnp

    return jnp.concatenate(rows, axis=0)


def _agrees_with_single_pairs(matrix, X1, X2, kernel_func, **kernel_params) -> bool:
    """Whether a few entries of ``matrix`` equal the kernel of the single pair.

    A kernel for single vectors that indexes features (``x[0]``) picks rows when
    it gets blocks, and the result can still have the right shape.
    """
    n1, n2 = matrix.shape
    if not n1 or not n2:
        return True
    for i, j in {(0, 0), (0, n2 - 1), (n1 - 1, 0), (n1 - 1, n2 - 1)}:
        try:
            single = kernel_func(X1[i], X2[j], **kernel_params)
            single, entry = float(single), float(matrix[i, j])
        except Exception:  # takes blocks only, or is traced by JAX
            return True
        if not np.isclose(single, entry, rtol=1e-4, atol=1e-6, equal_nan=True):
            return False
    return True


def compute_gram_matrix(X1, X2, kernel_func, **kernel_params):
    """Return the matrix ``K[i, j] = kernel_func(X1[i], X2[j], **kernel_params)``.

    Three ways are tried, fastest first:

    1. If ``kernel_func`` has a ``gram_matrix`` attribute (all quantum kernels in
       :mod:`qcml.kernels` do), it is used: it simulates every data point once
       instead of once per pair.
    2. Otherwise the kernel is called on blocks of pairs by broadcasting
       (``k(X1[:, None, :], X2[None, :, :])``). This works for every classical
       kernel in :mod:`qcml.kernels`, on the NumPy, JAX and PyTorch backends,
       and keeps the input's array type.
    3. If broadcasting fails, gives the wrong shape, or a few entries differ
       from the kernel of the single pair (a custom kernel written for single
       vectors), the kernel is vectorised with :func:`jax.vmap` in
       blocks of 100 x 100. The kernel must then be written with JAX.

    Args:
        X1: Array of shape ``(n1, n_features)``.
        X2: Array of shape ``(n2, n_features)``. For kernels with data-dependent
            defaults (such as the bandwidth of the projected quantum kernel) this
            is the reference set, so pass the training data here.
        kernel_func: Pairwise kernel ``k(x1, x2, **kernel_params)``.
        **kernel_params: Keyword arguments for ``kernel_func``.

    Returns:
        Array of shape ``(n1, n2)``.

    Example:
        >>> import numpy as np
        >>> from qcml.kernels import rbf_kernel
        >>> X = np.array([[0.0, 0.0], [1.0, 0.0]])
        >>> compute_gram_matrix(X, X, rbf_kernel, gamma=1.0).round(3)
        array([[1.   , 0.368],
               [0.368, 1.   ]])
    """
    fast_gram = getattr(kernel_func, "gram_matrix", None)
    Gram_matrix = None
    if fast_gram is not None:
        Gram_matrix = fast_gram(X1, X2, **kernel_params)
    else:
        is_array = hasattr(X1, "shape") and hasattr(X2, "shape")
        A = X1 if is_array else np.asarray(X1)
        B = X2 if is_array else np.asarray(X2)
        if kernel_params.get("backend") == "torch":
            import torch

            A, B = torch.as_tensor(np.asarray(A)), torch.as_tensor(np.asarray(B))
        broadcast_error = None
        try:
            Gram_matrix = _blocked_broadcast_gram(A, B, kernel_func, **kernel_params)
            if tuple(Gram_matrix.shape) != (A.shape[0], B.shape[0]):
                Gram_matrix = None
            elif not _agrees_with_single_pairs(
                Gram_matrix, A, B, kernel_func, **kernel_params
            ):
                Gram_matrix = None
        except Exception as error:  # not a broadcasting kernel: fall back to vmap
            broadcast_error = error
            Gram_matrix = None
        if Gram_matrix is None:
            import jax

            try:
                Gram_matrix = _blocked_vmap_gram(
                    jax.numpy.asarray(X1),
                    jax.numpy.asarray(X2),
                    kernel_func,
                    **kernel_params,
                )
            except jax.errors.JAXTypeError as error:
                # The kernel is not written with JAX, so what it said the first
                # time (for example about the data) is the useful message.
                if broadcast_error is None:
                    raise
                raise broadcast_error from error

    # Log details about the computation after the matrix has been computed
    logger.debug(
        f"Computed Gram matrix with kernel function: {getattr(kernel_func, '__name__', kernel_func)}, "
        f"kernel_params: {kernel_params}, input sizes: {X1.shape}, {X2.shape}, "
        f"output size: {Gram_matrix.shape}"
    )

    return Gram_matrix
