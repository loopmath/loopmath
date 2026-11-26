"""The one number rule for `adapt plugin-eval`: the reader sits off the model path, so the commands that read the
log and fit (`describe`, `self refit`, `experiment list`) never import it. The numbers themselves are checked
outside the suite, as tests/harness_runs/test_hr_one_number_rule.py states for the run importers."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[4] / "src"  # loopmath
PLUGIN = Path(__file__).resolve().parents[2]
PATH = os.pathsep.join([str(HERE), str(PLUGIN / "src")])  # and the plugin, so an import of the reader would load it

PROBE = r"""
import contextlib, io, json, sys
EXTRA
from loopmath import cmd
from loopmath.app import build
from loopmath.plugin import load_plugins
app = build({"plugins": lambda: load_plugins([])})
home = sys.argv[1]
codes = []
for argv in (["describe"], ["self", "refit"], ["experiment", "list"]):
    with contextlib.redirect_stdout(io.StringIO()):
        codes.append(cmd.main([*argv, "--home", home, "--json"], app))
print(json.dumps({"codes": codes, "modules": sorted(m for m in sys.modules if m.startswith("loopmath"))}))
"""


def _probe(tmp_path, extra: str = "") -> dict:
    """The model path's commands in a process of their own, with loopmath and this plugin's source on its path, so
    an import of the reader, even an optional one, would load it."""
    (tmp_path / "home").mkdir()
    env = {**os.environ, "PYTHONPATH": PATH, "HOME": str(tmp_path / "home"),
           "LOOPMATH_HOME": str(tmp_path / "store"), "LOOPMATH_CACHE_DIR": str(tmp_path / "cache"),
           "CLAUDE_CONFIG_DIR": str(tmp_path / "no-claude"), "CODEX_HOME": str(tmp_path / "no-codex"), "NO_COLOR": "1"}
    out = subprocess.run([sys.executable, "-c", PROBE.replace("EXTRA", extra), str(tmp_path / "store")], env=env,
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got["codes"] == [0, 0, 0], out.stderr[-2000:]
    return got


def test_the_model_path_never_imports_the_plugin_eval_reader(tmp_path):
    assert "loopmath_adapters.adapters.plugin_eval" not in _probe(tmp_path)["modules"]


def test_the_probe_sees_an_optional_import_of_the_reader(tmp_path):
    """The review's probe (round 1): with core alone on the path an optional import fails quietly and the check
    above passes; with the plugin on it, the reader loads and the check sees it."""
    optional = "try:\n    import loopmath_adapters.adapters.plugin_eval\nexcept ImportError:\n    pass"
    assert "loopmath_adapters.adapters.plugin_eval" in _probe(tmp_path, optional)["modules"]


def test_the_reader_imports_no_pricing_ingest_or_report_module():
    text = (PLUGIN / "src" / "loopmath_adapters" / "adapters" / "plugin_eval.py").read_text(encoding="utf-8")
    for name in ("price", "pricing", "ingest", "report", "graph", "subprocess"):
        assert f"import {name}" not in text and f"from ..{name}" not in text and f"from .{name}" not in text, name
