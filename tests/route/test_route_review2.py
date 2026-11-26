"""The findings of review round 2, each as the reviewer reproduced it. Every test here failed on 1a2206b."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from loopmath.contracts import pipeline
from loopmath.route import live
from loopmath.route.history import LogHistory
from loopmath.store import runs as R
from tests.route.route_helpers import Shell
from tests.route.test_route_review1 import SOL, attached, run_lines, start

TARIFF = {"id": "old", "date": "2026-08-31", "source": "loopmath prices.toml"}


@pytest.fixture
def shell(tmp_path, capsys):
    from loopmath.app import build

    return Shell(build({"live_belief": "fake"}, home=tmp_path / "home"), capsys)


def observe(path, node, cost=None, ended=True):
    """A done attempt the orchestrator recorded in the open run, with its cost object as given."""
    doc = json.loads(path.read_text())
    att = R.attempt_record(doc, att_id=f"att_{node}_{len(doc.get('attempts') or [])}", piece=node, harness="codex",
                           model=SOL, effort="high", cwd=None, session=None, round_=1, cause="initial",
                           started_at=doc["run"]["started_at"])
    att.update(status="done", outcome={"result": "done", "evidence": "reported"})
    if ended:
        att["ended_at"] = doc["run"]["started_at"]
    if cost is not None:
        att["cost"] = cost
    doc.setdefault("attempts", []).append(att)
    next(n for n in doc["nodes"] if n["id"] == node)["state"] = "done"
    path.write_text(json.dumps(doc))


# ---------------------------------------------------------------- 1. the end at its full precision
@pytest.mark.parametrize("given", ["2099-01-01T00:00:02.123900Z", "2099-01-01T01:00:02.123900+01:00"])
def test_a_verdict_given_at_finish_stays_after_an_earlier_one(shell, given):
    run, path = start(shell)
    doc = json.loads(path.read_text())
    R.merge_signals(doc, [live.signal(run, "verdict", "tests", "pass", "verified", at="2099-01-01T00:00:02.123100Z")])
    path.write_text(json.dumps(doc))
    done = shell.json("route", "finish", "--verified", "tests=fail", "--ended-at", given)
    held = attached(shell.app, run)
    end = "2099-01-01T00:00:02.123900Z"
    assert held["run"]["ended_at"] == end
    assert {s["value"]: s["observed_at"] for s in held["run"]["signals"]} == {
        "pass": "2099-01-01T00:00:02.123100Z", "fail": end}
    assert [e["at"] for e in held["events"] if e.get("type") in ("run_finished", "signal_observed")] == [end, end]
    assert done["outcome"] == "rejected"  # the rule reads the latest verdict, and that is the failure


# ---------------------------------------------------------------- 2. the known dollars at the active table
@pytest.mark.parametrize("estimate", [1.0, None], ids=["with-an-old-estimate", "tokens-only"])
def test_budget_prices_a_partly_priced_run_on_the_active_table(tmp_path, capsys, estimate):
    from loopmath.app import build
    from loopmath.price import DEFAULT_PRICES

    packaged = Path(DEFAULT_PRICES).read_text("utf-8")
    sol = '["gpt-5.6-sol"]\ninput = 4.00\n'
    assert packaged.count(sol) == 1
    table = tmp_path / "prices.toml"
    table.write_text(packaged.replace(sol, '["gpt-5.6-sol"]\ninput = 1.00\n'), "utf-8")
    shell = Shell(build({"live_belief": "fake"}, home=tmp_path / "home", prices=table), capsys)
    run, path = start(shell, "implement_review")
    cost = {"input_tokens": 1_000_000, "basis": "measured"}
    if estimate is not None:
        cost.update(usd=estimate, tariff=TARIFF)  # worked out at $1 a million, the table of then
    observe(path, "implement", cost)
    observe(path, "review")  # dollars unknown
    shell("route", "finish")
    table.write_text(packaged, "utf-8")  # the input price of the active table goes to $4 a million
    state = shell.json("route", "budget", "--usd", "3", "--period", "none")
    assert state["spent"]["usd"] == pytest.approx(4.0)
    assert state["spent"]["attempts_not_costed"] == 1 and state["reached"] is True
    pipeline.refresh(shell.app)
    [row] = LogHistory(shell.app.store, shell.app.home).rows()
    assert row["cost_usd"] is None  # the run's whole cost stays unknown


# ---------------------------------------------------------------- 3. an attempt end held in its cost
@pytest.mark.parametrize("held, want", [("2099-01-01T00:00:00Z", "2099-01-01T00:00:00Z"),
                                        (None, "2099-01-01T00:01:00Z")], ids=["held", "none-held"])
def test_finish_keeps_the_attempt_end_its_cost_holds(shell, held, want):
    run, path = start(shell)
    cost = {"basis": "measured", "ext": {"dev.loopmath.logmatch": {"ended_at": held}}}
    observe(path, "implement", cost if held else None, ended=False)
    shell("route", "finish", "--ended-at", "2099-01-01T00:01:00Z")
    [att] = attached(shell.app, run)["attempts"]
    assert att["ended_at"] == want


# ---------------------------------------------------------------- 4. a lock timeout is exit 4
def test_a_finish_that_waits_out_the_run_lock_exits_4(shell, monkeypatch):
    from loopmath.output import EXIT_LOCKED

    run, path = start(shell)
    monkeypatch.setattr(live.run_lock.__wrapped__, "__defaults__", (0.2,))  # not 30 s in a test
    with live.run_lock(shell.app.home, run):  # another finish holds the run
        said = shell.json("route", "finish", "--run", run, code=EXIT_LOCKED)
    assert (said["schema"], said["ok"], said["exit"]) == ("loopmath.error/1", False, EXIT_LOCKED)
    assert f"another finish of run {run} is running" in said["error"]
    assert path.exists() and run_lines(shell.app, run) == []  # still open, nothing in the log
