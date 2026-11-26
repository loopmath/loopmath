"""`loopmath share`: hashes, salt, filters, output modes and errors (spec 03 section 7)."""

from __future__ import annotations

import datetime as _dt
import stat

import pytest
from share_store import PLANTED, planted_docs

from loopmath.belief import outcome as outcome_module
from loopmath.share import export
from loopmath.types import Evidence

NOW = _dt.datetime(2026, 9, 23, 18, 0, tzinfo=_dt.timezone(_dt.timedelta(hours=-7)))


def _ids(obj) -> set[str]:
    return {d["run"]["id"] for d in obj["runs"]}


def test_salt_is_created_once_private_and_hex(tmp_path):
    home = tmp_path / "home"
    salt = export.load_salt(home)
    path = export.salt_path(home)
    assert len(salt) == 32 and export.load_salt(home) == salt
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert [p.name for p in path.parent.iterdir()] == ["salt"]  # no temp files left behind
    path.write_text("not hex")
    with pytest.raises(ValueError):
        export.load_salt(home)


def test_skipped_runs_are_counted_by_reason():
    docs = planted_docs()[:3]
    del docs[0]["run"]["started_at"], docs[0]["run"]["ended_at"]

    def flaky(doc, rule, *, now):
        if doc["run"]["id"] == PLANTED["run id 2"]:
            raise KeyError("signals")
        return outcome_module.outcome_evidence(doc, rule, now=now)

    since = NOW - _dt.timedelta(days=30)
    obj, skipped = export.build_share(docs, salt=b"s" * 32, org=None, evidence_fn=flaky, since=since, now=NOW)
    assert obj["runs"] == []
    assert skipped == {"no start time (--since)": 1, "outcome unreadable": 1, "before --since": 1}


def test_each_run_is_read_under_its_own_rule(tmp_path):
    seen = []

    def spy(doc, rule, *, now):
        seen.append((rule.name, rule.requires, rule.score.name if rule.score else None))
        return Evidence(z=None, q=0.8, tier="heuristic")

    docs = planted_docs()[:3]
    del docs[1]["run"]["acceptance_rule"]
    obj, _ = export.build_share(docs, salt=b"s" * 32, org=None, evidence_fn=spy, since=None, now=NOW)
    assert seen == [(PLANTED["rule name"], ("tests",), None), ("tests", ("tests",), None),
                    ("perf", (), "heldout_perf")]
    assert {d["run"]["ext"]["dev.loopmath.share"]["outcome"]["z"] for d in obj["runs"]} == {None}
