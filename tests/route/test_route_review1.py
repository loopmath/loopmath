"""The findings of review round 1, each as the reviewer reproduced it. Every test here failed on 940f7b5."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from loopmath.contracts import pipeline
from loopmath.route import live
from loopmath.store import runs as R
from loopmath.store.ids import parse_ts
from tests.route.route_helpers import REPO, Shell, designed_docs, lines, put_docs

SOL = "gpt-5.6-sol"
NOW = "2099-01-01T00:00:00Z"  # an end after every start


@pytest.fixture
def shell(tmp_path, capsys):
    from loopmath.app import build

    return Shell(build({"live_belief": "fake"}, home=tmp_path / "home"), capsys)


def start(shell, workflow="solo"):
    sets = [f"{p}=codex:{SOL}:high" for p in (("implement",) if workflow == "solo" else ("implement", "review"))]
    out = shell.json("route", "start", "--type", "feature", "--repo", REPO, "--workflow", workflow,
                     *[x for s in sets for x in ("--set", s)], "--source", "user_edit")
    return out["runs"][0]["run"], Path(out["runs"][0]["path"])


def observe(path, node, status, usd=None):
    """An attempt the orchestrator recorded in the open run, as a later attempt command would."""
    doc = json.loads(path.read_text())
    att = R.attempt_record(doc, att_id=f"att_{node}_{len(doc.get('attempts') or [])}", piece=node, harness="codex",
                           model=SOL, effort="high", cwd=None, session=None, round_=1, cause="initial",
                           started_at=doc["run"]["started_at"])
    att.update(status=status, ended_at=doc["run"]["started_at"], outcome={"result": status, "evidence": "reported"})
    if usd is not None:
        att["cost"] = {"usd": usd, "basis": "measured"}
    doc.setdefault("attempts", []).append(att)
    next(n for n in doc["nodes"] if n["id"] == node)["state"] = status
    path.write_text(json.dumps(doc))


def run_lines(app, run):
    return [x for x in lines(app) if x.get("id") == run and x.get("schema") == "loopmath.harness-runs/0.1"]


def attached(app, run):
    [line] = run_lines(app, run)
    return json.loads(app.log.attached(line["document"]["sha256"]))


# ---------------------------------------------------------------- 1. paid dollars as given
@pytest.mark.parametrize("usd", ["0.0000004", "1.23456789"])
def test_finish_keeps_the_paid_dollars_exactly(shell, usd):
    run, _ = start(shell)
    done = shell.json("route", "finish", "--usd", usd)
    assert done["usd"] == float(usd)
    held = attached(shell.app, run)["run"]["ext"]["dev.loopmath.cost"]
    assert held["usd"] == float(usd) and held["source"] == "paid"
    pipeline.refresh(shell.app)
    assert shell.app.store.run(run)["run"]["ext"]["dev.loopmath.cost"]["usd"] == float(usd)


# ---------------------------------------------------------------- 2. run status is not attempt status
def test_finish_keeps_the_observed_attempts_and_cancels_the_untouched_piece(shell):
    run, path = start(shell, "implement_review")
    observe(path, "implement", "failed")
    shell("route", "finish", "--status", "failed")
    doc = attached(shell.app, run)
    assert [(a["node"], a["status"]) for a in doc["attempts"]] == [("implement", "failed")]
    assert {n["id"]: n["state"] for n in doc["nodes"]} == {"implement": "failed", "review": "canceled"}
    assert run_lines(shell.app, run)[0]["status"] == "failed"


def test_the_reported_run_status_is_the_line_status_and_kept_for_a_retry(shell, monkeypatch):
    run, path = start(shell)
    observe(path, "implement", "done")
    monkeypatch.setattr(shell.app.log, "append", _refusing(shell.app.log.append))
    shell("route", "finish", "--status", "failed", code=1)  # closed and kept, not yet in the log
    monkeypatch.undo()
    assert shell.json("route", "finish")["status"] == "failed"  # the retry gives no --status
    assert run_lines(shell.app, run)[0]["status"] == "failed"
    assert [a["status"] for a in attached(shell.app, run)["attempts"]] == ["done"]


def _refusing(append):
    def refuse(lines_, expect=None):
        raise OSError("the log is away")
    return refuse


# ---------------------------------------------------------------- 3. a pick names the state it read
def test_a_pick_is_made_again_when_the_log_moves_while_it_is_read(tmp_path, capsys):
    from loopmath.app import build
    from loopmath.contracts import fakes

    moved = []

    def belief(app):  # the main belief refreshes the store itself; here a run lands just before it does
        if not moved:
            put_docs(app, designed_docs()[:1])
            moved.append(True)
        pipeline.refresh(app)
        return fakes.FakeLiveBelief()

    shell = Shell(build({"live_belief": belief}, home=tmp_path / "home"), capsys)
    answer = shell.json("route", "pick", "--type", "feature", "--repo", REPO)
    [line] = [x for x in lines(shell.app, "decision") if x["did"] == "pick"]
    assert answer["own_runs"] == 1
    assert answer["as_of"] == line["as_of"]  # the answer's stamp is the one the line was written at
    assert "warning" not in json.dumps(answer)


# ---------------------------------------------------------------- 4. known dollars of a partly priced run
def test_budget_keeps_the_known_dollars_of_a_partly_priced_run(shell):
    run, path = start(shell, "implement_review")
    observe(path, "implement", "done", usd=5.0)
    observe(path, "implement", "done")
    observe(path, "review", "done")
    shell("route", "finish")
    state = shell.json("route", "budget", "--usd", "4", "--period", "none")
    assert state["spent"]["usd"] == pytest.approx(5.0) and state["spent"]["attempts_not_costed"] == 2
    assert state["reached"] is True
    pipeline.refresh(shell.app)
    from loopmath.route.history import LogHistory

    [row] = LogHistory(shell.app.store, shell.app.home).rows()
    assert row["cost_usd"] is None  # the run's whole cost stays unknown


# ---------------------------------------------------------------- 5. an interrupted finish is charged once
def test_an_interrupted_finish_is_charged_once(shell, monkeypatch):
    import os

    run, _ = start(shell)
    real = os.replace
    monkeypatch.setattr(live.os, "replace",
                        lambda a, b: (_ for _ in ()).throw(OSError("gone")) if "/finished/" in str(b) else real(a, b))
    shell("route", "finish", "--usd", "3", code=1)
    monkeypatch.undo()
    assert len(run_lines(shell.app, run)) == 1
    s = shell.json("route", "budget", "--usd", "5", "--period", "none")
    assert (s["spent"]["runs"], s["spent"]["usd"], s["spent"]["open_runs"], s["reached"]) == (1, 3.0, 0, False)


def test_a_closed_run_not_yet_in_the_log_counts_as_open(shell, monkeypatch):
    run, _ = start(shell)
    monkeypatch.setattr(shell.app.log, "append", _refusing(shell.app.log.append))
    shell("route", "finish", "--usd", "3", code=1)
    monkeypatch.undo()
    assert run_lines(shell.app, run) == []
    s = shell.json("route", "budget")["spent"]
    assert (s["runs"], s["usd"], s["open_runs"]) == (0, 0.0, 1)


# ---------------------------------------------------------------- 6. two finishes of one run at once
def test_two_finishes_of_one_run_at_once_archive_what_the_log_took(shell, monkeypatch):
    run, _ = start(shell)
    both = threading.Barrier(2, timeout=2)
    real = live.load

    def load(home, ident):  # both finishes read the run before either writes it, when nothing keeps them apart
        doc = real(home, ident)
        try:
            both.wait()
        except threading.BrokenBarrierError:
            pass
        return doc

    monkeypatch.setattr(live, "load", load)
    got = {}

    def finish(usd):
        try:
            got[usd] = live.finish(shell.app, run, status="done", ended_at=NOW, usd=usd, signals=[])
        except Exception as exc:  # noqa: BLE001, the test reads what each one met
            got[usd] = exc

    threads = [threading.Thread(target=finish, args=(usd,)) for usd in (1.0, 2.0)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    won = [u for u, r in got.items() if isinstance(r, live.Finished)]
    lost = [r for r in got.values() if not isinstance(r, live.Finished)]
    assert len(won) == 1 and len(lost) == 1 and isinstance(lost[0], live.NotOpen), got
    archived = json.loads(live.path_of(shell.app.home, run, live.FINISHED).read_text())
    assert archived == attached(shell.app, run)
    assert attached(shell.app, run)["run"]["ext"]["dev.loopmath.cost"]["usd"] == won[0]


# ---------------------------------------------------------------- 7. live runs are OCP 0.4
def test_live_runs_are_written_and_checked_as_ocp_04(shell):
    run, path = start(shell)
    assert json.loads(path.read_text())["ocp"] == "0.4"
    shell("route", "finish", "--usd", "1")
    assert attached(shell.app, run)["ocp"] == "0.4"
    pipeline.refresh(shell.app)
    assert shell.app.store.run(run)["ocp"] == "0.4"
    assert live.problems(attached(shell.app, run)) == []


# ---------------------------------------------------------------- 8. one end time
def test_the_end_the_signals_and_the_finish_event_share_one_time(shell):
    run, _ = start(shell)
    shell("route", "finish", "--verified", "tests=pass", "--score", "speed=3")
    doc = attached(shell.app, run)
    end = doc["run"]["ended_at"]
    finished = [e["at"] for e in doc["events"] if e.get("type") == "run_finished"]
    seen = [s["observed_at"] for s in doc["run"]["signals"]]
    assert finished == [end] and seen == [end, end]
    assert not any(parse_ts(at) > parse_ts(end) for at in seen)  # the run view marks those late
