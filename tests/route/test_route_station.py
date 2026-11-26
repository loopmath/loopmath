"""The route station alone: the history of the log as the carried recommend code reads it, open runs, signals and
spend."""

from __future__ import annotations

import pytest

from loopmath.contracts import pipeline
from loopmath.recommend import storeread
from loopmath.route import history, live, spend
from tests.route.route_helpers import REPO, designed_app, designed_docs


@pytest.fixture
def app(tmp_path):
    app = designed_app(tmp_path / "home", {"live_belief": "fake"})
    pipeline.refresh(app)
    return app


def test_the_log_history_has_one_finished_row_per_run_with_its_dollars(app):
    held = history.LogHistory(app.store, app.home)
    rows = held.rows()
    assert sorted(r["run"] for r in rows) == sorted(d["run"]["id"] for d in designed_docs())
    assert {r["state"] for r in rows} == {"finished"}
    solo_low = next(r for r in rows if r["run"] == "run_scenario-t1-sol-low")
    assert solo_low["cost_usd"] == pytest.approx(2.0) and solo_low["attempts_not_costed"] == 0


def test_the_log_history_is_what_storeread_takes(app):
    held = history.LogHistory(app.store, app.home)
    assert storeread.history(held) is held
    assert storeread.run_rows(held) == held.rows()
    doc = held.document("run_scenario-t1-sol-low")
    doc["run"] = None  # a copy: the store keeps its own
    assert held.document("run_scenario-t1-sol-low")["run"]["id"] == "run_scenario-t1-sol-low"
    assert held.document("run_nothing") is None and held.document(None) is None
    recorded, _ = storeread.recorded_configs(held, "feature", REPO)
    assert len(recorded) == 8


def test_a_store_folder_still_reads_as_today(tmp_path):
    held = storeread.history(tmp_path)
    assert isinstance(held, storeread.StoreHistory) and held.rows() == [] and list(held.answers()) == []
    assert storeread.home_of(tmp_path) == tmp_path


def test_pick_answers_are_the_newest_first(app):
    from loopmath import cmd

    for title in ("one", "two"):
        assert cmd.main(["route", "pick", "--type", "feature", "--repo", REPO, "--title", title, "--json"], app) == 0
    pipeline.refresh(app)
    titles = [a["task"]["title"] for a in history.pick_answers(app.store)]
    assert titles == ["two", "one"]
    assert [a["task"]["title"] for a in history.LogHistory(app.store, app.home).answers(1)] == ["two"]


def test_an_open_run_needs_a_home_and_a_run_id(tmp_path):
    with pytest.raises(ValueError):
        live.folder(None)
    with pytest.raises(ValueError):
        live.path_of(tmp_path, "../escape")
    with pytest.raises(live.NotOpen):
        live.load(tmp_path, "run_nothing")
    assert live.open_runs(None) == [] and live.open_runs(tmp_path) == []


def test_signals_refuse_what_is_not_a_verdict_or_a_score():
    at = "2026-11-25T10:00:00-08:00"
    assert live.signal("run_x", "verdict", "tests", "PASS", "verified", at=at)["value"] == "pass"
    for kind, raw in (("verdict", "maybe"), ("score", "high"), ("score", "nan")):
        with pytest.raises(ValueError):
            live.signal("run_x", kind, "s", raw, "verified", at=at)
    with pytest.raises(ValueError):
        live.signal("run_x", "score", " ", "1", "verified", at=at)
    with pytest.raises(ValueError):
        live.pairs(["no-equals"], "--score")


def test_spend_counts_the_runs_of_the_log_and_the_open_ones(app):
    total = sum(a["cost"]["usd"] for d in designed_docs() for a in d["attempts"])
    got = spend.spend(app.store, app.home, "none")
    assert got["runs"] == 16 and got["usd"] == pytest.approx(total) and got["open_runs"] == 0
    state = spend.state(app.store, app.home, 10.0, "none")
    assert state["reached"] is True and state["remaining_usd"] == pytest.approx(10.0 - total)  # as budget_state
    assert spend.state(app.store, app.home, None, "month")["remaining_usd"] is None
