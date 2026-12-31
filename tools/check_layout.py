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
"""Refuse files that do not belong in the repository.

    python tools/check_layout.py

Looks at the files that git tracks or has staged. A new entry in the root folder must be
added to ``ROOT`` below, on purpose and with a line in the map of AGENTS.md. Run by
pre-commit, by CI and by tests/test_layout.py.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent
FOLDERS = {
    ".github",
    "benchmarks",
    "design",
    "docs",
    "examples",
    "paper",
    "qcml",
    "rust",
    "tests",
    "tools",
}
FILES = {
    ".editorconfig",
    ".gitignore",
    ".pre-commit-config.yaml",
    "AGENTS.md",
    "BACKLOG.md",
    "CHANGELOG.md",
    "CITATION.cff",
    "CODE_OF_CONDUCT.md",
    "CONTRIBUTING.md",
    "LICENSE",
    "Makefile",
    "README.es-ES.md",
    "README.md",
    "RELEASING.md",
    "SECURITY.md",
    "mkdocs.yml",
    "pyproject.toml",
}
# Data and results are made by scripts. Only these folders keep some, on purpose.
DATA_FOLDERS = ("benchmarks/", "paper/data/")
DATA_ENDINGS = (
    *(".csv", ".tsv", ".npy", ".npz", ".pkl", ".pickle", ".joblib", ".parquet"),
    *(".h5", ".hdf5", ".jsonl", ".log", ".zip", ".gz", ".tar", ".ipynb"),
)
LARGEST = 1_000_000  # bytes


def problems(paths: list[str], sizes: dict[str, int]) -> list[str]:
    """One line for each file that breaks a rule."""
    found = []
    for name in sorted({p.split("/")[0] for p in paths if "/" in p} - FOLDERS):
        found.append(f"{name}/: this folder does not belong in the root")
    for path in sorted(paths):
        if "/" not in path and path not in FILES:
            found.append(f"{path}: this file does not belong in the root")
        if path.lower().endswith(DATA_ENDINGS) and not path.startswith(DATA_FOLDERS):
            found.append(f"{path}: data and results are not kept in git")
        if sizes.get(path, 0) > LARGEST:
            found.append(f"{path}: larger than {LARGEST:,} bytes")
    return found


def tracked() -> list[str]:
    """Every file in the index of git."""
    command = ["git", "-C", str(REPOSITORY), "ls-files", "-z"]
    output = subprocess.run(command, check=True, capture_output=True, text=True).stdout
    return [path for path in output.split("\0") if path]


def main() -> int:
    paths = tracked()
    files = {path: REPOSITORY / path for path in paths}
    sizes = {path: f.stat().st_size for path, f in files.items() if f.is_file()}
    found = problems(paths, sizes)
    for line in found:
        print(line)
    if found:
        print("See 'Where files go' in AGENTS.md.")
    return bool(found)


if __name__ == "__main__":
    sys.exit(main())
