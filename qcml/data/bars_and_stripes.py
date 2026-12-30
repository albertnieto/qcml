# Copyright 2024 Xanadu Quantum Technologies Inc.
# Modified by Albert Nieto, 2024.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The "bars and stripes" dataset of Bowles et al. (arXiv:2403.07059v2, appendix E).

Source: adapted from XanaduAI/qml-benchmarks, commit 95e5a07e8e9e75ba7e24e67fb32b030112a1309a,
``src/qml_benchmarks/data/bars_and_stripes.py``.
Differs: a ``random_state``; bars get label -1 and stripes +1, as the docstring of the
source says, while its code gives them +1 and -1.
"""

from __future__ import annotations

import numpy as np
from sklearn.utils import check_random_state

from qcml._validation import check_generator


@check_generator
def generate_bars_and_stripes(n_samples, height, width, noise_std, random_state=None):
    """Generate noisy "bars and stripes" images.

    Every pixel starts at ``-1``. With probability 1/2 the image gets random
    horizontal bars (each row is set to ``1`` with probability 1/2) and label
    ``-1``; otherwise it gets random vertical stripes and label ``1``. Gaussian
    noise is then added to every pixel. An image with no bar and no stripe is
    the same in both classes; this happens with probability about
    ``2**-min(height, width)``.

    Args:
        n_samples (int): Number of images.
        height (int): Image height in pixels.
        width (int): Image width in pixels.
        noise_std (float): Standard deviation of the pixel noise.
        random_state (int, RandomState or None): Seed. ``None`` uses NumPy's global
            random state.

    Returns:
        tuple[ndarray, ndarray]: Images ``X`` of shape ``(n_samples, 1, height, width)``
        and labels ``y`` in ``{-1, 1}``. Use ``X.reshape(n_samples, -1)`` for the
        models that take flat inputs.

    Example:
        >>> X, y = generate_bars_and_stripes(4, 4, 4, noise_std=0.1, random_state=0)
        >>> X.shape
        (4, 1, 4, 4)
    """
    rng = check_random_state(random_state)
    X = np.ones([n_samples, 1, height, width]) * -1
    y = np.zeros([n_samples])

    for i in range(len(X)):
        if rng.rand() > 0.5:
            rows = np.where(rng.rand(height) > 0.5)[0]
            X[i, 0, rows, :] = 1.0
            y[i] = -1
        else:
            columns = np.where(rng.rand(width) > 0.5)[0]
            X[i, 0, :, columns] = 1.0
            y[i] = +1
        X[i, 0] = X[i, 0] + rng.normal(0, noise_std, size=X[i, 0].shape)

    return X, y
