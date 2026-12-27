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
"""Input checks shared by the data generators."""

from __future__ import annotations

import functools
import inspect
import numbers


def check_n_samples(generate):
    """Make ``generate`` reject an ``n_samples`` below 1 with a ``ValueError``."""
    signature = inspect.signature(generate)

    @functools.wraps(generate)
    def checked(*args, **kwargs):
        n = signature.bind_partial(*args, **kwargs).arguments.get("n_samples")
        if isinstance(n, numbers.Real) and n < 1:
            raise ValueError(f"n_samples must be at least 1, got {n}.")
        return generate(*args, **kwargs)

    return checked
