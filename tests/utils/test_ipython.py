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
"""The notebook helper."""

from __future__ import annotations

import subprocess
import sys

import pytest

pytest.importorskip("IPython")


def test_importing_outside_a_notebook_works():
    import qcml.utils.ipython  # noqa: F401


def test_the_command_is_added_to_a_notebook(monkeypatch):
    from qcml.utils import ipython

    added = []

    class Shell:
        def register_magic_function(self, function, kind):
            added.append((function.__name__, kind))

    ipython.load_ipython_extension(Shell())
    assert added == [("scroll_output", "line")]
    shown = []
    monkeypatch.setattr(ipython, "display", shown.append)
    ipython.scroll_output("120px")
    assert "max-height: 120px" in shown[0].data


def test_import_in_a_fresh_interpreter_outside_ipython():
    # issue #20: a new process, so that nothing has imported IPython before
    code = "from qcml.utils.ipython import scroll_output"
    subprocess.run([sys.executable, "-c", code], check=True)
