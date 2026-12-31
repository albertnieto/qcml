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
"""Where the ``generate_*.py`` scripts write their files. Own design."""

from __future__ import annotations

import argparse
from pathlib import Path


def output_folder(description: str) -> Path:
    """The folder from ``--output``; ``datasets/`` by default, which git ignores."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets"),
        help="folder for the files (default: %(default)s)",
    )
    return parser.parse_args().output
