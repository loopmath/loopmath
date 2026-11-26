"""Locking, atomic writes, the append-only index with reindex, status and report."""

from __future__ import annotations

import json

from store_helpers import finished_doc

from loopmath.store import Store
from loopmath.store.lock import append_line, atomic_write_json, read_jsonl, store_lock


def test_atomic_write_leaves_no_temp_and_replaces(tmp_path):
    path = tmp_path / "d" / "x.json"
    atomic_write_json(path, {"a": 1})
    atomic_write_json(path, {"a": 2})
    assert json.loads(path.read_text()) == {"a": 2}
    assert [p.name for p in path.parent.iterdir()] == ["x.json"]


def test_read_jsonl_skips_a_torn_last_line(tmp_path):
    path = tmp_path / "i.jsonl"
    append_line(path, {"run": "a"})
    with open(path, "a") as fh:
        fh.write('{"run": "b", "sta')
    assert read_jsonl(path) == [{"run": "a"}]


def test_lock_is_reentrant_in_a_thread(tmp_path):
    with store_lock(tmp_path):
        with store_lock(tmp_path, timeout=0.1):
            pass


def _doc(run, started="2026-09-20T10:00:00-07:00"):
    return finished_doc(run, started=started, open_=True)


def _receipt(store, run, p, z, usd, lo, hi):
    store.write_receipt({"id": f"rct_{run[4:]}", "rec": None, "run": run, "fit": "fit_1",
                         "before": {"config": "cfg_aaaaaaaaaaaa", "p_success": {"mean": p, "lo": p, "hi": p, "level": 0.8},
                                    "cost": {"usd": {"mean": (lo + hi) / 2, "lo": lo, "hi": hi, "level": 0.8},
                                             "tokens": {"mean": 1, "lo": 0, "hi": 2, "level": 0.8}}},
                         "after": {"cost": {"usd": usd, "tokens": 1}, "z": z, "q": 0.95, "tier": "reported", "scores": {},
                                   "rounds": 1},
                         "scored": {"cost_in_interval": lo <= usd <= hi, "tokens_in_interval": True,
                                    "log_score_z": -0.1, "cost_log_ratio": 0.0}})


def test_finished_docs_reads_run_files_not_the_index(tmp_path):
    """The fit reads `finished_docs`: a finished file with no index row counts, an open one never does."""
    store = Store(tmp_path / "lm")
    store.import_run(_doc("run_open_orch"), finished=False)
    placed = finished_doc("run_placed")
    placed["run"]["ended_at"] = "2026-09-20T11:00:00-07:00"  # an OCP producer's own end, no store ext, no events
    (store.home / "runs" / "run_placed.ocp.json").write_text(json.dumps(placed))
    ended_but_open = finished_doc("run_orch2")
    ended_but_open["run"]["ended_at"] = "2026-09-20T11:00:00-07:00"
    store.import_run(ended_but_open, finished=False)  # the store's own state decides: still open
    store.import_run(finished_doc("run_done"))
    (store.home / "runs" / "run_torn.ocp.json").write_text('{"ocp": "0.3", "run": {"id": "run_to')
    running = finished_doc("run_running")
    running["run"]["ended_at"] = "2026-09-20T11:00:00-07:00"
    running["run"]["ext"] = {"dev.loopmath": {"state": "running"}}  # the plan's key still says it is not done
    (store.home / "runs" / "run_running.ocp.json").write_text(json.dumps(running))
    assert sorted(d["run"]["id"] for d in store.finished_docs()) == ["run_done", "run_placed"]
    assert "run_placed" not in store.index_rows()
