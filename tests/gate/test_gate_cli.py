"""`loopmath gate`: read runs (a JSON lines file or the store), print the decision."""

from __future__ import annotations

import hashlib
from pathlib import Path


from tests.store.store_helpers import finished_doc

try:
    from loopmath.harness_record import EXT_KEY
except ImportError:  # the harness record module is not merged on this branch yet
    EXT_KEY = "dev.loopmath.harness"

BASE = "sha256:" + "a" * 64
CAND = "sha256:" + "b" * 64


def _iv(mean, p80, p95):
    return {"mean": mean, "median": mean, "lo": p80[0], "hi": p80[1], "bands": {"80": p80, "95": p95}}


def _line(task, digest, score, usd=0.5, arm=None):
    row = {
        "schema": "loopmath.harness-runs/0.1",
        "task_id": task,
        "harness": {"schema": "loopmath.harness/0.1", "digest": digest, "source": "hand", "factors": []},
        "outcome": {"name": "judge", "score": score, "judge": "fake-judge", "scale": "linear"},
        "cost": {"usd": usd, "tokens": {"input": 900, "cache_read": 0, "cache_write": 0, "output": 100}},
    }
    if arm is not None:
        row["arm"] = arm
    return row


def _store_doc(run, task, digest, score, usd):
    doc = finished_doc(run, usd=usd)
    doc["run"]["task"]["id"] = task
    doc["run"]["ext"] = {EXT_KEY: {"schema": "loopmath.harness/0.1", "digest": digest, "source": "hand"}}
    doc["run"]["signals"] = [
        {
            "id": f"sig_{run}",
            "kind": "score",
            "name": "bench_score",
            "value": float(score),
            "better": "higher",
            "observed_at": "2026-09-20T10:05:00-07:00",
            "tier": "verified",
        }
    ]
    return doc


def _tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def test_arm_from_the_pair_object_when_there_is_no_label():
    from loopmath.gate import inputs

    doc = _store_doc("run_p1", "tsk_one", BASE, 50, 0.5)
    doc["run"].setdefault("ext", {})["dev.loopmath.pair"] = {"pair": "t1#1", "arm": "candidate", "experiment": None}
    assert inputs.arm_of(doc) == "candidate"
    doc["run"].setdefault("labels", {})["arm"] = "base"
    assert inputs.arm_of(doc) == "base"


def test_a_partial_cost_is_unknown_not_a_number():
    from loopmath.gate import inputs

    row = _line("t1", BASE, 50, usd=0.5)
    assert inputs.usd_of(row) == 0.5
    row["cost"]["complete"] = False
    assert inputs.usd_of(row) is None
