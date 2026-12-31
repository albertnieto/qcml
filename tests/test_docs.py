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
"""Every code example in the documentation runs.

The blocks of a page run in order, sharing their names, as a reader would type
them. ``docs/examples.md`` only includes the scripts of ``examples/``, which
``test_examples.py`` runs.
"""

from __future__ import annotations

import re
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted(
    p
    for p in [*ROOT.glob("docs/**/*.md"), ROOT / "README.md"]
    if p.name not in ("examples.md", "changelog.md", "contributing.md")
    and "```python" in p.read_text()
)


def _missing_package(error: BaseException | None) -> str | None:
    """The optional package behind an ImportError, also when qcml re-raised it."""
    while error is not None:
        if isinstance(error, ModuleNotFoundError) and error.name:
            return None if error.name.split(".")[0] == "qcml" else error.name
        error = error.__cause__ or error.__context__
    return None


@pytest.fixture
def jax_settings():
    """A page may set a folder for compiled code; the next tests must not write there."""
    yield
    if "jax" in sys.modules:
        import jax
        from jax.experimental.compilation_cache import compilation_cache

        if jax.config.jax_compilation_cache_dir is not None:
            jax.config.update("jax_compilation_cache_dir", None)
            compilation_cache.reset_cache()


@pytest.mark.slow
@pytest.mark.usefixtures("jax_settings")
@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_the_code_of_a_page_runs(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # examples may write files
    blocks = re.findall(r"```python\n(.*?)```", page.read_text(), re.S)
    names: dict = {"__name__": "docs"}
    for number, block in enumerate(blocks):
        code = compile(textwrap.dedent(block), f"{page.name}, block {number}", "exec")
        try:
            exec(code, names)
        except ImportError as error:
            package = _missing_package(error)
            if package is None:
                raise
            pytest.skip(f"needs the optional package {package}")


@pytest.mark.parametrize(
    ("page", "extra"),
    [
        ("README.md", "jax"),
        ("docs/getting-started.md", "jax"),
        ("docs/guides/custom-kernels.md", "pennylane"),
        ("docs/guides/differential-equations.md", "pennylane"),
        ("docs/guides/encodings.md", "jax"),
        ("docs/guides/kernels.md", "pennylane"),
        ("docs/guides/models.md", "pennylane"),
        ("docs/guides/quantum-ml.md", "pennylane"),
        ("docs/guides/speed.md", "jax"),
    ],
)
def test_pages_say_which_extra_their_code_needs(page, extra):
    text = (Path(__file__).parents[1] / page).read_text(encoding="utf-8")
    assert f'needs `pip install "qcml[{extra}]"`' in " ".join(text.split())
