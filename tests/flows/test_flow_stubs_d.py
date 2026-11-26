"""Runs of `python -m loopmath` write no `update.json`. (The pins of the old command list, from the `flow` group on,
went with the old command line in 0.5.)"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ARGVS = ([], ["--help"], ["--json"], ["--version"], ["not-a-command"], ["not-a-command", "--json"])
DROP = ("PYTHONPATH", "COLUMNS", "LINES", "FORCE_COLOR", "PYTHON_COLORS", "NO_COLOR")


def _run_cli(argv: list[str], tmp_path) -> dict:
    """`python -m loopmath` in fresh state, an empty folder, 80 columns."""
    for name in ("work", "home", "lmhome", "cache"):
        (tmp_path / name).mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("LOOPMATH_") and k not in DROP}
    env.update(HOME=str(tmp_path / "home"), LOOPMATH_HOME=str(tmp_path / "lmhome"),
               LOOPMATH_CACHE_DIR=str(tmp_path / "cache"), PYTHONPATH=str(ROOT / "src"), COLUMNS="80",
               LOOPMATH_NO_UPDATE_CHECK="1")  # no daily pypi.org check (loopmath/update.py), as conftest sets
    run = subprocess.run([sys.executable, "-m", "loopmath", *argv], cwd=tmp_path / "work", env=env,
                         capture_output=True, check=False)
    return {"exit": run.returncode, "stdout": run.stdout.decode("utf-8"), "stderr": run.stderr.decode("utf-8")}


def test_cli_runs_write_no_update_json(tmp_path, monkeypatch):
    """The update check stays off in every CLI run here, as release-check checks: no `update.json`. `CI` is
    dropped so only `LOOPMATH_NO_UPDATE_CHECK` guards, and a closed local proxy keeps a failure offline."""
    monkeypatch.delenv("CI", raising=False)
    for name in ("NO_PROXY", "no_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    for i, argv in enumerate(ARGVS):
        (tmp_path / str(i)).mkdir()
        _run_cli(list(argv), tmp_path / str(i))
    assert [p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("update.json")] == []
