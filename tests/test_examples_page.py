"""The examples page of the documentation includes every script."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
PAGE = (ROOT / "docs" / "examples.md").read_text()
EXAMPLES = sorted((ROOT / "examples").glob("*.py"))


@pytest.mark.parametrize("script", EXAMPLES, ids=[p.name for p in EXAMPLES])
def test_the_page_includes_the_script(script):
    # Exactly this spelling: with a space inside, the marker is shown as text.
    assert f'--8<-- "examples/{script.name}"' in PAGE
