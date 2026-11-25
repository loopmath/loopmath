"""The tests that join lanes of stage 3 (plans/03-widen.md section 6.3). The made up customer plays them through
the public commands, once for each mix of fake and real modules, like the integration test of stage 2.

The number in a test's name is the row of the plan's table. A test that the modules of stage 2 do not pass yet is
marked with the lanes that must make it pass, and is expected to fail until stage 3 is done (`tests/stage_done.py`).
A test with no mark passes on every mix today, and must still pass after each merge of stage 3.

Where a lane of stage 3 brings a command for something, the test gives the line to `record add` until the command is
merged, and uses the command from then on. A row that cannot be written without such a command gets its test at
that lane's merge.
"""

from __future__ import annotations

import json

import pytest
from test_loop import describe, named, quality, stop_of

from loopmath.contracts import LOG_SCHEMA
from loopmath.contracts.builders import at_minute
from loopmath.kit.thin import checks
from loopmath.kit.thin.matrix import Scenario
from loopmath.kit.thin.seam import candidate, core, rests_on, spent_on_runs

OTHERS = ("old", "new", "alt1")  # the candidates of the scenario with four that are there from the start
HELD = ("t7", "t8")  # the tasks that are held back where a test holds some back


def without(name: str):
    """An edit of the input file that leaves one candidate out."""
    return lambda given: {**given, "candidates": [c for c in given["candidates"] if c["name"] != name]}


def held_back(given: dict) -> dict:
    """An edit of the input file that holds the last two tasks back."""
    return {**given, "tasks": {**given["tasks"], "held_back": list(HELD)}}


def join_line(c, name: str, minute: int = 5) -> dict:
    return {"schema": LOG_SCHEMA, "kind": "experiment", "event": "candidate", "id": f"x-{name}",
            "experiment": c.experiment, "candidate": {"name": name, "parts": dict(c.frame.truth.arms[name].parts)},
            "at": at_minute(c.frame.plan.start, minute)}


def prior_line(c, name: str, value: float, sd: float = 0.02, ident: str = "p-1", minute: int = 5) -> dict:
    """A stated prior: this candidate's quality is `value` above the base's, give or take `sd`."""
    said = {"about": "quality", "candidate": name, "versus": c.frame.base, "value": value, "sd": sd}
    return {"schema": LOG_SCHEMA, "kind": "experiment", "event": "prior", "id": ident, "experiment": c.experiment,
            "statement": said, "at": at_minute(c.frame.plan.start, minute)}


def study_readings(c, value: float = 0.0) -> list[dict]:
    """One more reading of each scored run of the experiment, made for a judge study and far from the first one."""
    return [{**c.reading(entry, call=5, value=value), "study": "study-1"} for entry in c.entries() if entry["scored"]]


def written(c, *lines: dict) -> None:
    step = c.seam.add(list(lines), "more.jsonl")
    assert step.code == 0, step.said


def runs_of(answer, name: str) -> int:
    return int(rests_on(answer.data, name).get("own_runs") or 0)


def listed(described) -> list[str]:
    return [c["name"] for c in described.data["candidates"]]


def belief(described, name: str) -> tuple[float, float, float]:
    """The quality of one candidate in the answer of `describe`: its mean and the two ends of its range."""
    held = next(c for c in described.data["candidates"] if c["name"] == name)["quality"]
    return held["mean"], held["lo"], held["hi"]


def test_01_a_candidate_that_joins_gets_runs_and_the_rest_ends_close_to_a_loop_that_had_it(shop):
    whole = shop.customer(Scenario(candidates="4"), change=named("whole"))
    late = shop.customer(Scenario(candidates="4"), change=lambda given: without("alt2")(named("late")(given)))
    late.lap(), late.lap()
    before = describe(late)
    assert listed(before) == list(OTHERS) and all(runs_of(before, name) for name in OTHERS)
    written(late, join_line(late, "alt2"))
    joined = describe(late)
    assert listed(joined) == [*OTHERS, "alt2"] and runs_of(joined, "alt2") == 0
    for name in OTHERS:  # the one that joined has no run yet, so it moved no other
        assert belief(joined, name) == pytest.approx(belief(before, name), abs=1e-9)
    ends = [stop_of(c.play()) for c in (whole, late)]
    assert ends[0] == ends[1] and ends[0][1] != "alt2"  # the truth puts it last
    told = [describe(c) for c in (whole, late)]
    assert runs_of(told[1], "alt2") > 0
    for name in OTHERS:  # a run of one key is the same run in both loops, so the two beliefs rest on much the same
        (one, lo_one, hi_one), (two, lo_two, hi_two) = (belief(t, name) for t in told)
        assert lo_two <= one <= hi_two and lo_one <= two <= hi_one


def test_04_a_price_change_in_the_middle_stops_nothing_and_the_answer_says_so(shop):
    plain, moved = (shop.customer(Scenario(dollars="tokens"), change=named(name)) for name in ("plain", "moved"))
    for c in (plain, moved):
        c.lap()
    before = moved.ask()
    moved.seam.raise_prices(2.0)
    after = moved.ask()
    assert before.data["action"] == after.data["action"] == "run"
    assert [run["id"] for run in after.data["runs"]] == [run["id"] for run in before.data["runs"]]
    assert any("price" in json.dumps(warning) for warning in after.data["warnings"])
    ends = [c.play() for c in (plain, moved)]
    assert stop_of(ends[0]) == stop_of(ends[1])  # the dollars of every candidate moved alike: the same verdict
    assert spent_on_runs(ends[1].data)[0] > 1.5 * spent_on_runs(ends[0].data)[0]
    assert any("price" in json.dumps(warning) for warning in ends[1].data["warnings"])
    for name in moved.frame.names:
        assert belief(describe(moved), name) == pytest.approx(belief(describe(plain), name), abs=1e-9)


@pytest.mark.capability(stage=3, station="decide-many, describe-full")
def test_05_the_last_runs_are_on_the_held_back_tasks_and_describe_never_shows_them_per_task(shop):
    answers: list = []
    c = shop.customer(change=held_back, on_answer=answers.append)
    stop = c.play()
    handed = [run for answer in answers if answer.data["action"] == "run" for run in answer.data["runs"]]
    late = [run["task_id"] in HELD for run in handed]
    assert any(late) and late == sorted(late)  # every run on a held back task comes after every other run
    assert {run["purpose"] == "held_back" for run, held in zip(handed, late) if held} == {True}
    assert stop.data["stop"]["verdict"] == "adopt" and "held back" in json.dumps(stop.data["stop"])
    told = describe(c)
    tasks = {task["task"]: task for task in told.data["tasks"]}
    assert set(HELD) <= set(tasks) and all(tasks[t]["held_back"] and tasks[t]["means"] is None for t in HELD)
    assert any(task["means"] for name, task in tasks.items() if name not in HELD)
    assert not any(where.get("where") in HELD for where in told.data["lost_where"])
    text = c.seam.cmd("describe", "--experiment", c.experiment, as_json=False).out
    shown = [line.split(":", 1)[1] for line in text.splitlines() if any(f" {t}:" in line for t in HELD)]
    assert len(shown) == len(HELD)
    assert all("held back" in said and not any(ch.isdigit() for ch in said) for said in shown)


@pytest.mark.capability(stage=3, station="prior, engine-parts")
def test_06_a_stated_prior_moves_the_belief_is_no_run_and_is_in_the_log(shop):
    c = shop.customer()
    c.lap()
    before, asked = quality(c, "new"), c.ask()
    line = prior_line(c, "new", -0.3)  # the truth is 0.3 above the base; this says 0.3 below
    written(c, line)
    after = c.ask()
    assert quality(c, "new") < before - 0.05
    assert rests_on(after.data, "new") == rests_on(asked.data, "new") and after.data["spent"] == asked.data["spent"]
    assert line["id"] in [json.loads(text)["id"] for text in c.seam.lines("experiment")]


def test_06_a_stated_prior_alone_gives_no_verdict(shop):
    c = shop.customer()
    written(c, prior_line(c, "new", 0.4, sd=0.001))
    answer = c.ask()
    assert answer.data["action"] == "run", answer.out
    assert rests_on(answer.data, "new")["prior_only"] and "prior" in json.dumps(answer.data["warnings"])
    stop = c.play()
    assert stop.data["action"] == "stop" and runs_of(stop, "new") > 0


def test_11_a_judge_study_on_the_experiment_s_own_runs_changes_nothing_in_next(shop):
    c = shop.customer()
    c.lap(), c.lap()
    before, told = c.ask(), describe(c)
    lines = study_readings(c)
    assert len(lines) >= 16
    scored = c.seam.cmd("score", "add", c.seam.file("study.jsonl", lines))
    assert scored.code == 0, scored.said
    after = c.ask()
    assert before.data["as_of"] != after.data["as_of"]
    assert {k: v for k, v in core(after.data).items() if k != "warnings"} == \
        {k: v for k, v in core(before.data).items() if k != "warnings"}
    for name in c.frame.names:
        assert candidate(describe(c).data, name) == candidate(told.data, name)


def test_12_after_a_rebuild_priors_study_readings_and_decisions_are_as_before(shop):
    c = shop.customer()
    c.lap(), c.lap()
    written(c, prior_line(c, "new", 0.1, sd=0.2))
    assert c.seam.cmd("score", "add", c.seam.file("study.jsonl", study_readings(c))).code == 0
    stop = c.play()
    acted = c.act(stop)
    assert acted is not None and acted.code == 0, acted and acted.said
    answer, told = c.ask(), describe(c)
    assert c.seam.forget_store() or "self rebuild" in c.seam.unbuilt
    assert c.ask().out == answer.out and describe(c).out == told.out
    assert checks.rebuilt(c, answer) == []
    assert checks.rebuilt(c, told, "describe", "--experiment", c.experiment) == []
