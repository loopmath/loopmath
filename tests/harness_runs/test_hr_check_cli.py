"""`loopmath rows check FILE`: the log's rows read and checked, then `harness_runs.check_log` over them."""

from __future__ import annotations

from pathlib import Path

import pytest

from loopmath import harness_runs as HR

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "spec" / "examples" / "harness-runs"
DIGEST_A, DIGEST_B = "sha256:" + "a" * 64, "sha256:" + "b" * 64


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "user-home"))
    monkeypatch.setenv("LOOPMATH_HOME", str(tmp_path / "store"))


def _record(digest: str) -> dict:
    return {"schema": "loopmath.harness/0.1", "digest": digest, "factors": [], "layouts": []}


def _row(task: str, arm: str, n: int, **over) -> dict:
    fields = {"arm": arm, "pair": f"{task}#{n}", "tool": {"name": "runner", "run_id": f"{task}-{arm}-{n}"}, **over}
    return HR.row(task, **fields)
