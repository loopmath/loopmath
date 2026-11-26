"""Recording commands end to end through the CLI: run start, attempt, artifact, outcome, finish, import."""

from __future__ import annotations


import pytest
from store_helpers import fake_settle, finished_doc, install_rec, task, usual_config

from loopmath.store import Store
from loopmath.store import finish as finish_mod
from loopmath.store import fitjob
from loopmath.store import runs as R
from loopmath.store.home import Conflict
from loopmath.types import DEFAULT_RULE

@pytest.fixture
def spawned(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(fitjob, "spawn_fit", lambda home, **kw: calls.append(str(home)) or {"started": True, "pid": 0})
    return calls


@pytest.fixture
def home(tmp_path, monkeypatch, spawned):
    h = tmp_path / "lm"
    install_rec(h)
    monkeypatch.setattr(finish_mod, "default_settle", lambda: fake_settle())
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "0f0e0d0c-1111-2222-3333-444455556666")
    return h


def test_store_import_run_api_marks_finished(tmp_path):
    """Import_run(doc, finished=True) for onboard history."""
    store = Store(tmp_path / "lm")
    doc = finished_doc("run_hist1", source="habit", started="2026-09-01T10:00:00-07:00")
    del doc["run"]["started_at"]
    assert store.import_run(doc) == "run_hist1"
    stored = store.run_doc("run_hist1")
    assert stored["run"]["ended_at"] == "2026-09-01T10:00:00-07:00"
    assert [e["type"] for e in stored["events"]] == ["run_finished"]
    assert "events" not in doc  # the caller's document is not changed
    assert store.index_rows()["run_hist1"]["source"] == "habit"


def test_run_end_covers_events_after_the_last_attempt():
    """An artifact recorded after the last attempt ended moves the run's end, so events stay ascending (W150)."""
    doc = finished_doc("run_w150", started="2026-09-23T10:00:00-07:00")
    doc["events"] = [{"at": "2026-09-23T10:00:00-07:00", "type": "attempt_settled"},
                     {"at": "2026-09-23T10:05:00-07:00", "type": "artifact_written"}]
    finish_mod._close(doc, "2026-09-23T11:00:00-07:00")
    assert doc["run"]["ended_at"] == "2026-09-23T17:05:00Z"  # stored in UTC (0.2.4)
    assert doc["events"][-1] == {"at": "2026-09-23T17:05:00Z", "type": "run_finished"}


def test_a_shared_session_is_split_only_when_its_attempts_carry_allocated_shares():
    """Ingest's split marks the attempts `allocated` with `shared_session`; the fallback keeps them whole."""
    mark = {"session": "S", "attempts": ["a1", "a2"]}

    def doc(basis):
        return {"attempts": [{"id": f"a{i}", "cost": {"input_tokens": 5, "usd": 0.1, "basis": basis,
                                                       "ext": {"dev.loopmath.logmatch": {"tier": "verified", "shared_session": mark}}}}
                             for i in (1, 2)]}

    summary = {"shared": [mark]}
    assert finish_mod._shared_sessions(summary, doc("allocated")) == [{**mark, "split": True}]
    assert finish_mod._shared_sessions(summary, doc("measured")) == [{**mark, "split": False}]


def test_match_counts_reads_the_logmatch_tier_before_the_basis():
    """Ingest's split of a shared verified session has basis `allocated` but tier verified."""
    def att(i, basis, tier=None):
        ext = {"ext": {"dev.loopmath.logmatch": {"tier": tier}}} if tier else {}
        return {"id": f"att_{i}", "cost": {"input_tokens": 10, "usd": 0.1, "basis": basis, **ext}}

    doc = {"attempts": [att(1, "allocated", "verified"), att(2, "allocated", "verified"), att(3, "allocated", "heuristic"),
                        att(4, "allocated"), att(5, "measured"), att(6, "reported")]}
    assert finish_mod.match_counts(doc) == {"verified": 3, "heuristic": 2, "unmatched": [], "reported": 1}


def test_finish_gives_up_after_bounded_retries(tmp_path):
    store = Store(tmp_path / "lm")
    run = store.new_run(task(), usual_config(), source="usual", rec=None, slate=None, rule=DEFAULT_RULE, base_commit=None)
    store.add_attempt(run, {"piece": "implement", "harness": "codex", "model": "m", "cwd": "/tmp"})
    passes = []

    def always_moving(doc):
        passes.append(1)
        store.add_attempt(run, {"piece": "review", "harness": "codex", "model": "m", "cwd": "/tmp"})
        return fake_settle()(doc)

    with pytest.raises(Conflict):
        finish_mod.finish_run(store, run, settle=always_moving, no_fit=True)
    assert len(passes) == finish_mod.FINISH_TRIES
    assert not R.is_finished(store.run_doc(run))
