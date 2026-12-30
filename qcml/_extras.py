# Copyright 2026 Albert Nieto
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http:#www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Clear errors for libraries that ``pip install qcml`` leaves out."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

# The library, and the extra that installs it
_EXTRAS = {
    "flax": "jax",
    "jax": "jax",
    "jaxlib": "jax",
    "optax": "jax",
    "pennylane": "pennylane",
}


@contextmanager
def needed_for(what: str, extra: str | None = None) -> Iterator[None]:
    """Imports in this block say how to install what they need.

    Args:
        what: What the user asked for, to start the message with.
        extra: The extra that has everything (default: the one of the library).

    Raises:
        ImportError: In place of the error for a missing library.
    """
    try:
        yield
    except ModuleNotFoundError as error:
        library = (error.name or "").partition(".")[0]
        if library not in _EXTRAS:
            raise
        raise ImportError(
            f"{what} needs {library}, which is not installed: "
            f'pip install "qcml[{extra or _EXTRAS[library]}]"',
            name=error.name,
        ) from error
