"""Commands never import matplotlib (a font-cache build on first use). Since 0.5 no command uses it: `analyze-e0`
went with the old command line."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
PROBE = (
    "import sys\n"
    "from loopmath import cmd\n"
    "code = cmd.main(['guide', '--json'])\n"
    "print('matplotlib' in sys.modules, code)\n"
)


def test_a_command_does_not_import_matplotlib():
    pytest.importorskip("matplotlib")
    env = dict(os.environ, PYTHONPATH=str(SRC))
    out = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, env=env,
                         check=True).stdout.splitlines()[-1]
    assert out == "False 0"
