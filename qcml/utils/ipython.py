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

"""A notebook command: ``%scroll_output 200px`` limits the height of outputs.

In a notebook, ``import qcml.utils.ipython`` (or
``%load_ext qcml.utils.ipython``) adds the command.
"""

from IPython import get_ipython
from IPython.display import HTML, display


def scroll_output(line: str = "") -> None:
    """Make output cells scroll, with at most the height in ``line``.

    Args:
        line: A CSS height such as ``"200px"`` (default ``"300px"``).
    """
    height = line.strip() or "300px"
    display(
        HTML(
            f"""
        <style>
            .output_area pre {{
                max-height: {height};
                overflow-y: scroll;
            }}
            .output_area {{
                max-height: {height};
                overflow-y: scroll;
            }}
        </style>
    """
        )
    )


def load_ipython_extension(ipython) -> None:
    """Add ``%scroll_output`` to a notebook."""
    ipython.register_magic_function(scroll_output, "line")


if get_ipython() is not None:  # outside a notebook, importing does nothing
    load_ipython_extension(get_ipython())
