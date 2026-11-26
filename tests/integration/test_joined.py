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

import hashlib
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pytest
from test_loop import describe, named, quality, stop_of

from loopmath.contracts import LOG_SCHEMA, pipeline
from loopmath.contracts import prices as price_tables
from loopmath.contracts.builders import ROW_SCHEMA, Arm, at_minute, experiment_input, with_arm
from loopmath.contracts.state import RunRow
from loopmath.kit.thin import checks
from loopmath.kit.thin.customer import Customer
from loopmath.kit.thin.events import STUDY, study_folder
from loopmath.kit.thin.faults import FAULTS
from loopmath.kit.thin.frame import Frame, frame
from loopmath.kit.thin.matrix import Scenario
from loopmath.kit.thin.runner import made_up
from loopmath.kit.thin.seam import candidate, core, rests_on, spent_on_runs

OTHERS = ("old", "new", "alt1")  # the candidates of the scenario with four that are there from the start
HELD = ("t7", "t8")  # the tasks that are held back where a test holds some back
EDITS = tuple(f"e{i}" for i in range(1, 7))  # the edits that a screen tries, each a part that is `off` or `on`
HELPS = ("e2", "e5")  # the two that help, each by 0.15. The others do nothing
OFF = dict.fromkeys(EDITS, "off")
KEPT = Path(__file__).resolve().parents[1] / "selfcmd" / "data"  # a root folder of 0.4.6 and a flow folder, kept


def without(name: str):
    """An edit of the input file that leaves one candidate out."""
    return lambda given: {**given, "candidates": [c for c in given["candidates"] if c["name"] != name]}


def held_back(given: dict) -> dict:
    """An edit of the input file that holds the last two tasks back."""
    return {**given, "tasks": {**given["tasks"], "held_back": list(HELD)}}


def joins(c, name: str):
    """A candidate joins the experiment, with the parts that its truth has. Gives the answer of `experiment add`."""
    held = {"name": name, "parts": dict(c.frame.truth.arms[name].parts)}
    step = c.seam.cmd("experiment", "add", "--experiment", c.experiment, "--file",
                      c.seam.file(f"candidate-{name}.json", json.dumps(held)))
    assert step.code == 0, step.said
    return step


def states(c, name: str, value: float, sd: float = 0.02) -> str:
    """The customer states that this candidate's quality is `value` above the base's, give or take `sd`. Gives the id
    of the line that `prior state` wrote."""
    step = c.seam.cmd("prior", "state", "--experiment", c.experiment, "--about", "quality", "--candidate", name,
                      "--versus", c.frame.base, f"--value={value!r}", f"--sd={sd!r}")
    assert step.code == 0 and step.data["written"], step.said
    return step.data["statement"]["line"]


def earlier(c, scores: Mapping[str, float], count: int = 12):
    """The customer gives scores from before the experiment: `count` of each candidate, all the same. Gives the answer
    of `prior from-scores`."""
    rows = [{"candidate": name, "value": value} for name, value in scores.items() for _ in range(count)]
    step = c.seam.cmd("prior", "from-scores", "--experiment", c.experiment, "--file",
                      c.seam.file("earlier-scores.jsonl", rows))
    assert step.code == 0 and step.data["written"], step.said
    return step


def study_on(c) -> list[str]:
    """A judge study on the experiment's own runs comes into the log by `score study import`: a person reads each
    scored run once more, far from the first reading. Gives the runs that were read."""
    folder, runs = study_folder(c)
    taken = c.seam.cmd("score", "study", "import", folder, "--study", STUDY)
    assert taken.code == 0, taken.said
    assert taken.data["new"] == {"runs": 0, "scores": len(runs), "pairs": 0}  # the runs are the experiment's own
    return runs


def study_out(c, to: str):
    """The study as `score study export` writes it to a new folder: the answer, and each file's digest."""
    folder = c.seam.scratch / to
    out = c.seam.cmd("score", "study", "export", STUDY, "--out", str(folder))
    assert out.code == 0 and out.data["not_used"] == [], out.said
    return {**out.data, "out": None}, held_in(folder)


def worth(parts: Mapping[str, Any]) -> float:
    """The true quality of a candidate of a screen: a sum over the edits that help and are on."""
    return 0.40 + 0.15 * sum(parts.get(edit) == "on" for edit in HELPS)


def screen_frame(number: int, kept: Mapping[str, str], runs: int = 160) -> Frame:
    """What a lap of a screen plants: an experiment with one candidate, the base, which has the edits kept so far."""
    fr = frame(Scenario())
    truth = replace(fr.truth, arms={"base": Arm(worth(kept), 0.15, dict(kept), base=True)})
    plan = replace(fr.plan, id=f"lap-{number}", budget={"runs": runs})
    return replace(fr, truth=truth, plan=plan, experiment=experiment_input(truth, plan), base="base", winner="base")


def generated(c, how: str, *more: str, add: bool = True) -> list[dict]:
    """The candidates that `generate` gives for the edits. With `add` they join the experiment, and the made up
    runner learns their truth."""
    values = [arg for edit in EDITS for arg in ("--part", edit, "on")]
    step = c.seam.cmd("generate", how, "--experiment", c.experiment, *values, *more, *(["--add"] if add else []))
    assert step.code == 0, step.said
    assert (step.data["added"] is not None) == (add and bool(step.data["candidates"]))
    if add:
        truth = c.frame.truth
        for one in step.data["candidates"]:
            truth = with_arm(truth, one["name"], quality=worth(one["parts"]), usd=0.15, parts=dict(one["parts"]))
        c.frame = replace(c.frame, truth=truth)
        c.runner = made_up(c.frame)
    return step.data["candidates"]


def design_shown(c) -> dict:
    """What `experiment show` says of the design."""
    shown = c.seam.cmd("experiment", "show", c.experiment)
    assert shown.code == 0, shown.said
    return shown.data["design"]


def said(answer, *codes: str) -> list[str]:
    """The warnings of an answer that have one of some codes, each as its JSON text."""
    return [json.dumps(warning) for warning in answer.data["warnings"] if warning["code"] in codes]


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
    assert joins(late, "alt2").data["written"]
    assert not joins(late, "alt2").data["written"]  # the same name with the same parts is there already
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


def test_02_identical_parts_are_pooled_and_the_warning_shows_in_next_and_in_describe(shop):
    c = shop.customer(Scenario(candidates="identical_parts"))
    twins, first = c.frame.twins, c.ask()
    if "designer" in c.seam.fake:  # the fake designer pools nothing
        assert not said(first, "identical_parts")
        return
    for answer in (first, describe(c)):
        assert any(all(name in text for name in twins) for text in said(answer, "identical_parts"))
    stop = c.play()
    assert stop_of(stop) == ("adopt", "new")
    told = describe(c)
    for answer in (stop, told):
        assert any(all(name in text for name in twins) for text in said(answer, "identical_parts"))
    assert belief(told, twins[0]) == belief(told, twins[1])  # one thing, under two names
    assert [rests_on(stop.data, name)["pooled_with"] for name in twins] == [[twins[1]], [twins[0]]]
    assert all(name in json.dumps(design_shown(c)["pooled"]) for name in twins)


def test_03_parts_that_always_change_together_are_fitted_as_one_term_and_the_answers_say_so(shop):
    c = shop.customer(Scenario(candidates="overlapping_parts"))
    first = c.ask()
    if "designer" in c.seam.fake:  # the fake designer has no columns
        assert not said(first, "parts_merged", "parts_split_by_prior")
        return
    stop = c.play()
    for answer in (first, stop, describe(c)):
        assert any("prompt" in text and "retrieval" in text for text in said(answer, "parts_merged"))
        assert not said(answer, "parts_split_by_prior")
    assert stop_of(stop) == ("adopt", "new")
    design = design_shown(c)  # two values of the pair and one of the tools: three columns, none for a part alone
    assert len(design["columns"]) == 3 and len(design["merged"]) == 2
    assert all("prompt" in json.dumps(held) and "retrieval" in json.dumps(held) for held in design["merged"])


def test_03_parts_with_a_known_spread_that_always_change_together_stay_apart_and_the_answers_say_so(shop):
    def two_known(given: dict) -> dict:
        """The planted candidate and the base differ in their model and in their effort, and in nothing else."""
        held = [{**one, "parts": {"model": "m-new" if one["name"] == "new" else "m-old",
                                  "effort": "high" if one["name"] == "new" else "low"}}
                for one in given["candidates"]]
        return {**given, "candidates": held}

    c = shop.customer(Scenario(candidates="2"), change=two_known)
    first = c.ask()
    if "designer" in c.seam.fake:
        assert not said(first, "parts_merged", "parts_split_by_prior")
        return
    stop = c.play()
    for answer in (first, stop, describe(c)):
        assert any("model" in text and "effort" in text for text in said(answer, "parts_split_by_prior"))
        assert not said(answer, "parts_merged")
    assert stop_of(stop) == ("adopt", "new")
    design = design_shown(c)
    assert design["merged"] == [] and len(design["columns"]) == 2
    assert all(part in json.dumps(design["known_spread"]) for part in ("model", "effort"))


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


def test_04_a_candidate_that_names_its_model_has_a_planned_price_that_moves_with_the_prices_and_decides_nothing(shop):
    """Before any run states a cost, the real engine plans a run of a candidate at the price of its model. A new
    price table moves that price and gives no verdict. Once runs state what they cost, the plan follows them."""
    c = shop.customer(Scenario(dollars="model_priced"))
    first = c.ask()
    c.seam.raise_prices(2.0)
    moved = c.ask()
    assert first.data["action"] == moved.data["action"] == "run"
    assert [run["id"] for run in moved.data["runs"]] == [run["id"] for run in first.data["runs"]]
    assert all(rests_on(moved.data, name)["own_runs"] == 0 for name in c.names)
    assert any("price" in json.dumps(warning) for warning in moved.data["warnings"])
    was, now = (answer.data["price_usd"]["usd"] for answer in (first, moved))
    if "engine" in c.seam.fake:  # the fake engine knows no model: it plans no price before a run states one
        assert was is None and now is None
    else:
        assert was > 0 and now == pytest.approx(2.0 * was)
    c.lap(), c.lap()
    answer, told = c.ask(), describe(c)
    if now is not None and answer.data["action"] == "run":
        each = answer.data["price_usd"]["usd"] / len(answer.data["runs"])
        assert each < 0.1 * now / len(moved.data["runs"])  # what the runs cost counts before what the model costs
    assert c.seam.forget_store() or "self rebuild" in c.seam.unbuilt
    assert c.ask().out == answer.out and describe(c).out == told.out  # a warm store and a rebuilt one agree


def later_runs(c, after: str) -> None:
    """One more run of every candidate on every task, made and read after a time. Nobody asked for them."""
    tasks = sorted({entry["row"]["task_id"] for entry in c.entries()})
    runs = [{"id": f"later-{name}-{task}", "experiment": c.experiment, "task_id": task, "arm": name}
            for task in tasks for name in c.frame.names]
    rows, lines = [], []
    for i, entry in enumerate(c.make(runs)):
        rows.append({**entry["row"], "started_at": at_minute(after, 10 + i), "ended_at": at_minute(after, 11 + i)})
        lines += [{**line, "at": at_minute(after, 12 + i)} for line in entry["now"]]
    step = c.seam.add(rows, "later.jsonl")
    assert step.code == 0, step.said
    step = c.seam.cmd("score", "add", c.seam.file("later-scores.jsonl", lines))
    assert step.code == 0, step.said


def test_00_the_report_on_everything_says_of_a_decision_what_the_report_on_the_experiment_says(shop):
    """No row of the plan's table. It joins `describe-full` with the scored states of the overview (the contracts'
    `look_at_all`): both reports read whether a decision held from the same rows. Only today's chance is not in the
    report on everything, which makes no belief."""
    c = shop.customer()
    acted = c.act(c.play())
    assert acted.code == 0, acted.said
    later_runs(c, json.loads(c.seam.lines("decision")[0])["at"])
    here, there = describe(c), c.seam.cmd("describe")
    assert there.code == 0, there.said
    if "describer" in c.seam.fake:  # the fake describer has no such view
        assert not any("was_right" in told.data["numbers"] for told in (here, there))
        return
    one, every = (told.data["numbers"]["was_right"] for told in (here, there))
    assert [(entry["did"], entry["held"]) for entry in one["decisions"]] == [("adopt", True)]
    assert one["decisions"][0]["later"] and one["summary"]["held"] == 1
    assert [{**entry, "now": None} for entry in every["decisions"]] == [{**one["decisions"][0], "now": None}]
    assert every["summary"] == one["summary"]
    text = c.seam.cmd("describe", "--experiment", c.experiment, "--for", "proposer", as_json=False)
    assert text.code == 0 and all(name in text.out for name in c.frame.names), text.said


def test_00_what_another_experiment_says_of_a_shared_part_reaches_the_report_on_everything_alone(shop):
    """No row of the plan's table. It joins `engine-main`'s belief of everything with `experiment-full` and
    `describe-full`: two experiments in one log whose candidates share parts. The report on everything counts for
    each candidate the runs of others that share a part with it, in whichever experiment, and its belief moves with
    them. What an experiment says of itself does not move by the other experiment."""
    one = shop.customer(Scenario(candidates="shared_parts"), change=named("one"))
    one.play()
    alone, was = describe(one), one.seam.cmd("describe")
    two = shop.customer(Scenario(candidates="shared_parts", seed=2), beside=one, change=named("two"))
    two.play()
    now = one.seam.cmd("describe")
    assert was.code == 0 and now.code == 0, (was.said, now.said)
    for name in one.names:
        assert belief(describe(one), name) == pytest.approx(belief(alone, name), abs=1e-9)
    if one.seam.fake & {"everything", "describer", "designer"}:  # a fake of these knows no part, or no belief of all
        return
    parts = {f"{c.experiment}/{name}": dict(c.frame.truth.arms[name].parts) for c in (one, two) for name in c.names}

    def support(told) -> dict[str, int]:
        held = {c["name"]: c for c in told.data["candidates"]}
        runs = {name: c["own_runs"] for name, c in held.items()}
        for name, c in held.items():  # the runs of every other candidate that has a part of this one
            others = [o for o in held if o != name and parts[name].items() & parts[o].items()]
            assert c["support"]["part_runs"] == sum(runs[o] for o in others), (name, c["support"], runs)
            assert c["support"]["own_runs"] == runs[name] > 0
        return {name: c["support"]["part_runs"] for name, c in held.items()}

    before, after = support(was), support(now)
    assert set(before) == {f"one/{name}" for name in one.names} and set(after) == set(parts)
    assert all(after[name] > before[name] for name in before)
    moved = [candidate(now.data, name)["quality"] - candidate(was.data, name)["quality"] for name in before]
    assert any(abs(step) > 1e-6 for step in moved), "the runs of the second experiment tell of the first one's parts"


def test_00_while_runs_are_taken_next_and_describe_show_the_same_dollars_left(shop):
    """No row of the plan's table. It joins `decide-many` with the `budget` that every answer shows (the contracts'
    `goals.left_with_takes`): a run that is taken and not here yet is going to be paid, so what it was planned to cost
    is off the dollars left, in `next` and in `describe` alike, until it is here."""
    usd = 60.0
    c = shop.customer(change=lambda given: {**given, "id": "purse", "budget": {**given["budget"], "usd": usd}})
    c.lap()  # so that runs with dollars are in the log, and a run has a planned price

    def left(told) -> float:
        held = told.data["budget"]
        assert held["usd"] == usd and told.data["spent"]["unknown"] == 0
        return held["usd_left"]

    def paid(told) -> float:
        return told.data["spent"]["runs_usd"] + told.data["spent"]["judging_usd"]

    before = c.ask()
    assert before.data["action"] == "run" and left(before) == pytest.approx(usd - paid(before))
    planned = before.data["price_usd"]["usd"]
    taken = c.seam.cmd("next", "--experiment", c.experiment, "--take", "--by", "runner-a")
    assert taken.code == 0 and taken.data["action"] == "run", taken.said
    asked, told = c.ask(), describe(c)
    assert asked.data["budget"] == told.data["budget"] and paid(asked) == paid(before)
    assert planned is not None and planned > 0
    assert left(asked) == pytest.approx(left(before) - planned)
    c.hand_in(c.launch(taken.data["runs"]))
    asked, told = c.ask(), describe(c)
    assert asked.data["budget"] == told.data["budget"] and paid(asked) > paid(before)
    if asked.data["action"] != "wait":  # every run that was taken is here, with its score
        assert left(asked) == pytest.approx(usd - paid(asked))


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
    line = states(c, "new", -0.3)  # the truth is 0.3 above the base; this says 0.3 below
    after = c.ask()
    assert quality(c, "new") < before - 0.05
    assert rests_on(after.data, "new") == rests_on(asked.data, "new") and after.data["spent"] == asked.data["spent"]
    assert line in [json.loads(text)["id"] for text in c.seam.lines("experiment")]


def test_06_a_stated_prior_alone_gives_no_verdict(shop):
    c = shop.customer()
    states(c, "new", 0.4, sd=0.001)
    answer = c.ask()
    assert answer.data["action"] == "run", answer.out
    assert rests_on(answer.data, "new")["prior_only"] and "prior" in json.dumps(answer.data["warnings"])
    stop = c.play()
    assert stop.data["action"] == "stop" and runs_of(stop, "new") > 0


@pytest.mark.capability(stage=3, station="prior, engine-parts, decide-many")
def test_07_earlier_scores_move_the_first_answers(shop):
    c = shop.customer()
    was = c.ask()
    given = earlier(c, {"old": 0.5, "new": 0.8})
    assert {said["candidate"] for said in given.data["statements"]} == {"old", "new"}
    first = c.ask()
    assert first.data["action"] == "run" and first.data["spent"] == was.data["spent"]
    assert all(rests_on(first.data, name)["own_runs"] == 0 for name in c.names)
    assert quality(c, "new") - quality(c, "old") > 0.1  # with no run, the belief has what the scores said


def test_07_earlier_scores_never_decide_alone(shop):
    c = shop.customer()
    given = earlier(c, {"old": 0.9, "new": 0.1}, count=200)  # the truth is the other way round, and no weight is given
    assert given.data["most_runs"] <= c.frame.experiment.get("min_runs", given.data["most_runs"])
    first = c.ask()
    assert first.data["action"] == "run", first.out  # many scores, and still no verdict before a run
    assert all(rests_on(first.data, name)["own_runs"] == 0 for name in c.names)
    stop = c.play()
    assert stop.data["action"] == "stop" and all(runs_of(stop, name) > 0 for name in ("old", "new"))
    assert stop_of(stop) != ("keep", "old") or runs_of(stop, "new") >= given.data["most_runs"]
    again = c.seam.cmd("prior", "from-scores", "--experiment", c.experiment, "--file",
                       c.seam.file("more.jsonl", [{"candidate": "new", "value": 0.2}]))
    assert again.code != 0 and "prior remove" in again.said  # to count some twice would weigh too much


def test_11_a_judge_study_on_the_experiment_s_own_runs_changes_nothing_in_next(shop):
    plain, c = (shop.customer(change=named(name)) for name in ("plain", "studied"))
    for one in (plain, c):
        one.lap(), one.lap()
    before, told = c.ask(), describe(c)
    runs = study_on(c)
    assert len(runs) >= 16
    after = c.ask()
    assert before.data["as_of"] != after.data["as_of"]
    assert {k: v for k, v in core(after.data).items() if k != "warnings"} == \
        {k: v for k, v in core(before.data).items() if k != "warnings"}
    for name in c.frame.names:
        assert candidate(describe(c).data, name) == candidate(told.data, name)
    assert study_out(c, "study-out")[0]["counts"]["scores"] == len(runs)  # and the study itself is whole
    ends = [one.play() for one in (plain, c)]  # the loop ends as the loop of a customer with no study
    assert stop_of(ends[1]) == stop_of(ends[0]) and len(c.entries()) == len(plain.entries())
    for name in c.frame.names:
        assert belief(describe(c), name) == pytest.approx(belief(describe(plain), name), abs=1e-9)


def test_12_after_a_rebuild_priors_study_readings_and_decisions_are_as_before(shop):
    c = shop.customer()
    c.lap(), c.lap()
    states(c, "new", 0.1, sd=0.2)
    other = shop.customer(change=named("elsewhere"))  # another organization, which shares its runs
    other.lap(), other.lap()
    other.seam.app.home.mkdir(parents=True, exist_ok=True)  # a fake log keeps its lines in its hands: no folder
    shared = str(other.seam.scratch / "shared.json")
    sent = other.seam.cmd("prior", "export", "--out", shared)
    assert sent.code == 0, sent.said
    taken = c.seam.cmd("prior", "import", shared)
    assert taken.code == 0 and taken.data["written"] and taken.data["runs"] > 0, taken.said
    runs = study_on(c)
    stop = c.play()
    acted = c.act(stop)
    assert acted is not None and acted.code == 0, acted and acted.said
    answer, told, priors = c.ask(), describe(c), c.seam.cmd("prior", "show", "--experiment", c.experiment)
    assert priors.code == 0 and [held["runs"] for held in priors.data["shared"]] == [taken.data["runs"]]
    study = study_out(c, "study-before")
    assert study[0]["counts"]["scores"] == len(runs)
    assert c.seam.forget_store() or "self rebuild" in c.seam.unbuilt
    assert c.ask().out == answer.out and describe(c).out == told.out
    assert study_out(c, "study-after") == study
    assert c.seam.cmd("prior", "show", "--experiment", c.experiment).out == priors.out
    assert checks.rebuilt(c, answer) == []
    assert checks.rebuilt(c, told, "describe", "--experiment", c.experiment) == []


def test_08_an_experiment_defined_from_another_is_the_same_but_for_its_id_and_plays_a_loop_of_its_own(shop):
    """The first half of the row. `next --check`, which ends a step of a build pipeline with the verdict's status,
    comes with lane `decide-many`; the second half is the test below."""
    first = shop.customer(change=named("first"))
    first.lap()
    made = first.seam.cmd("experiment", "define", "--from", first.experiment, "--id", "second")
    assert made.code == 0 and made.data["written"] and made.data["from"] == "first", made.said
    again = first.seam.cmd("experiment", "define", "--from", first.experiment, "--id", "second")
    assert again.code == 0 and not again.data["written"], again.said
    shown = [first.seam.cmd("experiment", "show", name).data for name in ("first", "second")]
    same = ("goal", "sure", "min_runs", "scoring", "judges", "tasks", "design", "budget", "planned")
    assert {member: shown[0][member] for member in same} == {member: shown[1][member] for member in same}
    assert [(held["name"], held["parts"], held["base"]) for held in shown[0]["candidates"]] == \
        [(held["name"], held["parts"], held["base"]) for held in shown[1]["candidates"]]
    given = {**first.frame.experiment, "id": "second"}
    second = Customer(first.seam, replace(first.frame, experiment=given, plan=replace(first.frame.plan, id="second")))
    asked = second.ask()
    assert asked.data["action"] == "run" and all(rests_on(asked.data, name)["own_runs"] == 0 for name in second.names)
    was = first.ask()
    assert stop_of(second.play()) == ("adopt", "new")
    now = first.ask()  # the loop of the second moved nothing in the first
    assert core(now.data)["rests_on"] == core(was.data)["rests_on"] and now.data["action"] == was.data["action"]
    assert stop_of(first.play()) == ("adopt", "new")


STATUS = {"adopt": 0, "best": 0, "keep": 10, "undecided": 11}  # what `next --check` ends with after a stop


@pytest.mark.parametrize("truth", ["gain_0.30", "no_gain", "loss_0.10"])
def test_08_a_step_of_a_build_pipeline_ends_with_the_status_of_the_verdict(shop, truth):
    """The second half of the row. `next --check` prints what `next` prints, and its exit code says the answer: 12
    while there are runs to make or to wait for, then the status of the verdict. With `--candidate` it says whether
    that candidate is the one that is adopted."""
    c = shop.customer(Scenario(truth=truth), change=named("gate"))

    def check(*more):
        return c.seam.cmd("next", "--experiment", c.experiment, "--check", *more)

    first, plain = check(), c.ask()
    assert first.code == 12 and first.out == plain.out and plain.data["action"] == "run", first.said
    stop = c.play()
    verdict, name = stop_of(stop)
    last = check()
    assert last.code == STATUS[verdict] and last.out == stop.out, (verdict, last.code, last.said)
    assert (truth, last.code) != ("loss_0.10", 0), "a candidate that is worse than the base is not adopted"
    for other in c.names:
        won = verdict in ("adopt", "best") and other == name
        wanted = 0 if won else 11 if verdict == "undecided" else 10
        assert check("--candidate", other).code == wanted, (verdict, name, other)
    assert check("--candidate", "nobody").code == 2
    assert c.seam.cmd("next", "--experiment", c.experiment, "--candidate", c.names[0]).code == 1
    assert c.ask().out == stop.out  # asking with `--check` changed nothing


def pin():
    """The pin of lane `engine-parts` and its helpers: the runs of a grid of models and efforts, and what the
    frontier before the rewrite says of them (tests/engines/test_engines_pin.py)."""
    folder = str(Path(__file__).resolve().parents[1] / "engines")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import engine_worlds
    import test_engines_pin

    return test_engines_pin, engine_worlds


def test_09_a_frontier_given_as_parts_has_the_posterior_of_the_frontier_before_the_rewrite(shop):
    """Three models at two efforts are six candidates with parts, defined by the command, and the runs of the pin
    come as rows that say pass or fail. Where the designer and the engine are real, three things hold.

    The design has a column for each model and each effort but the base's, and nothing more. On that design and
    the runs as the pin gives them, the engine has the pinned posterior. And through the commands the cost is the
    pin's, and the quality is close to it and wider: a scorer reads a pass or fail from a row as it reads a judge,
    and gives each reading an sd of 0.35, where the frontier before the rewrite took it as it stood. A run is so
    worth two thirds of a run. Nothing else is between the two: a pass reaches the engine as 1 and a fail as 0, and
    the engine alone, handed the pin's runs with the scorer's sd, has the belief of the commands."""
    pinned, worlds = pin()
    settings = [(model, effort) for model in pinned.MODELS for effort in pinned.EFFORTS]
    fr = frame(Scenario(scores="pass_fail"))
    arms = {f"k{i}": Arm(0.5, 1.0, {"model": model, "effort": effort}, base=i == 0)
            for i, (model, effort) in enumerate(settings)}
    truth = replace(fr.truth, arms=arms, tasks={f"t{t}": 0.0 for t in range(pinned.TASKS)})
    plan = replace(fr.plan, id="grid", blocks=1, budget={"runs": 2 * len(pinned.data())})
    c = shop.customer(planted=replace(fr, truth=truth, plan=plan, experiment=experiment_input(truth, plan), base="k0",
                                      winner=f"k{len(settings) - 1}"))
    (c.seam.scratch / "prices").mkdir()
    c.seam.app.prices = worlds.price_table(c.seam.scratch / "prices").path  # the prices the pin was made with
    start = plan.start
    rows = [{"schema": ROW_SCHEMA, "id": run, "experiment": c.experiment, "task_id": f"t{t}", "arm": f"k{s}",
             "started_at": at_minute(start, 2 * i), "ended_at": at_minute(start, 2 * i + 1), "cost": {"usd": usd},
             "outcome": {"accepted": bool(passed), "observed_at": at_minute(start, 2 * i + 1)}}
            for i, (run, s, t, passed, usd) in enumerate(pinned.data())]
    assert c.seam.add(rows, "grid.jsonl").code == 0
    told = describe(c)
    assert sorted(listed(told)) == sorted(arms)
    if {"designer", "engine"} & set(c.seam.fake):
        return
    look = pipeline.look(c.seam.app, c.experiment)
    keys = [look.design.key_of(name) for name in arms]
    assert len(look.design.columns) == len(pinned.MODELS) + len(pinned.EFFORTS) - 2

    engine = c.seam.app.engine(look.experiment, look.design, (), price_tables.load(c.seam.app.prices))
    engine.add([RunRow(run, keys[s], f"t{t}", float(passed), 0.0, usd, f"t{t}#1", True)
                for run, s, t, passed, usd in pinned.data()])
    mean, cov = engine.normal(keys)
    for mine, theirs in ((mean, pinned.Q), (cov[0], pinned.COV_FIRST), (np.diag(cov), pinned.VARIANCES),
                         (engine.c(keys), pinned.COST)):
        assert pinned.close(mine, theirs)

    mean, cov = look.engine.normal(keys)
    wider = np.sqrt(np.diag(cov)) / np.sqrt(pinned.VARIANCES)
    assert pinned.close(look.engine.c(keys), pinned.COST)
    assert np.max(np.abs(mean - np.array(pinned.Q))) < 0.02 and 1.1 < wider.min() and wider.max() < 1.25
    scored = look.scores.quality
    assert {run: value for run, (value, _) in scored.items()} == {run: float(p) for run, _, _, p, _ in pinned.data()}
    engine = c.seam.app.engine(look.experiment, look.design, (), price_tables.load(c.seam.app.prices))
    engine.add([RunRow(run, keys[s], f"t{t}", float(passed), scored[run][1], usd, f"t{t}#1", True)
                for run, s, t, passed, usd in pinned.data()])
    alone = engine.normal(keys)
    assert np.allclose(alone[0], mean, rtol=0, atol=1e-9) and np.allclose(alone[1], cov, rtol=0, atol=1e-9)
    for name, shown in zip(arms, mean):
        assert belief(told, name)[0] == pytest.approx(shown, abs=1e-6)


def test_10_the_candidates_of_a_screen_join_the_loop_and_get_runs(shop):
    c = shop.customer(planted=screen_frame(1, OFF))
    shown = generated(c, "screen", add=False)
    assert listed(describe(c)) == ["base"]  # without `--add` nothing is written
    made = generated(c, "screen")
    assert made == shown and len(made) >= len(EDITS)
    design = [OFF, *(one["parts"] for one in made)]  # the base is a row of the design
    assert all(set(parts) == set(EDITS) for parts in design)
    assert {sum(parts[edit] == "on" for parts in design) for edit in EDITS} == {len(design) // 2}
    names = [one["name"] for one in made]
    assert listed(describe(c)) == ["base", *names]
    assert generated(c, "screen") == []  # every candidate of the design is there now
    stop = c.play()
    assert stop.data["action"] == "stop", stop.out
    told = describe(c)
    assert all(runs_of(told, name) > 0 for name in ["base", *names])


@pytest.mark.capability(stage=3, station="generate, decide-many, engine-parts, describe-full")
def test_10_three_laps_of_a_screen_keep_the_edits_that_help(shop):
    kept, first, effects = dict(OFF), None, {}
    for number in (1, 2, 3):
        c = shop.customer(planted=screen_frame(number, kept), beside=first)
        first = first or c
        if number == 1 and "engine" in c.seam.fake:
            # The fake assumes a run spread of 0.1, while this screen plants 0.15. Give its sign check exact
            # readings on each task so it tests which edits reach the report. The other laps still draw noise.
            truth = c.frame.truth
            readers = {name: replace(reader, noise=0.0) for name, reader in truth.judges.items()}
            c.frame = replace(c.frame, truth=replace(truth, run_sd=0.0, judges=readers))
        generated(c, "screen")
        stop = c.play()
        assert stop.data["action"] == "stop", stop.out
        if number == 1:  # in a screen each edit is on in half of the candidates, so the parts say what each edit does
            effects = {part["part"]: part for part in describe(c).data["parts"] if part["value"] == "on"}
        if stop.data["stop"]["verdict"] == "adopt":
            acted = c.act(stop)
            assert acted is not None and acted.code == 0, acted and acted.said
            kept = dict(c.frame.truth.arms[stop.data["stop"]["candidate"]].parts)
    assert set(effects) == set(EDITS)
    for edit in EDITS:
        assert (effects[edit]["lo"] > 0) == (edit in HELPS), effects[edit]
    assert all(kept[edit] == "on" for edit in HELPS), kept


def held_in(folder: Path) -> dict[str, str]:
    """Every file under a folder, with the hash of its bytes."""
    return {str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(folder.rglob("*")) if path.is_file()}


def own_runs(answer) -> int:
    """How many runs of its experiment an answer rests on."""
    return sum(held["own_runs"] for held in answer.data["rests_on"]["candidates"].values())


def test_13_what_0_4_6_kept_comes_into_the_log_once_is_shown_and_goes_on_with_new_runs(shop):
    """A root folder of loopmath 0.4.6 comes into the log, and the folder stays as it was. `describe` shows its
    experiments and its runs. An experiment of it that was not finished asks for runs, takes them, and counts them
    with those of before. An experiment of today plays beside all that as it plays in a log with nothing of before:
    that holds while each experiment has a belief of its own, and lane `engine-main` changes that part."""
    alone, c = (shop.customer(change=named(name)) for name in ("alone", "beside"))
    old = c.seam.scratch / "old"
    shutil.copytree(KEPT, old)
    was, argv = held_in(old), ("self", "import", "--from", str(old / "home"), "--flow", str(old / "lit-brief"))
    taken, again = c.seam.cmd(*argv), c.seam.cmd(*argv)
    assert taken.code == 0 and again.code == 0, (taken.said, again.said)
    count = taken.data["runs"]["written"]
    assert count > 20 and again.data["runs"] == {**taken.data["runs"], "written": 0, "unchanged": count}
    assert held_in(old) == was
    brought = {held["experiment"]: held["runs"] for held in taken.data["experiments"]}
    shown = c.seam.cmd("describe")
    assert shown.code == 0, shown.said
    listed = {held["id"]: held["runs"] for held in shown.data["numbers"]["experiments"]}
    assert len(brought) >= 5 and brought.items() <= listed.items() and listed[c.experiment] == 0
    assert shown.data["numbers"]["runs"] + sum(brought.values()) == count  # the rest are runs of no experiment
    answers = {ident: c.seam.cmd("next", "--experiment", ident) for ident in brought}
    assert all(answer.code == 0 for answer in answers.values()), [a.said for a in answers.values() if a.code]
    assert {ident: own_runs(answer) for ident, answer in answers.items()} == brought
    ident, asked = next((i, a) for i, a in sorted(answers.items()) if a.data["action"] == "run")
    start = "2026-11-20T00:00:00+00:00"
    keep = ("id", "experiment", "task_id", "arm", "pair", "chosen")
    rows = [{"schema": ROW_SCHEMA, **{key: run[key] for key in keep},
             "started_at": at_minute(start, 2 * i), "ended_at": at_minute(start, 2 * i + 1), "cost": {"usd": 0.2},
             "outcome": {"accepted": i % 2 == 0, "observed_at": at_minute(start, 2 * i + 1)}}
            for i, run in enumerate(asked.data["runs"])]
    assert rows and c.seam.add(rows, "new-runs.jsonl").code == 0
    after = c.seam.cmd("next", "--experiment", ident)
    assert after.code == 0 and own_runs(after) == brought[ident] + len(rows), after.said
    assert spent_on_runs(after.data)[0] == pytest.approx(spent_on_runs(asked.data)[0] + 0.2 * len(rows))
    ends = [stop_of(one.play()) for one in (alone, c)]
    assert ends[0] == ends[1]
    for name in c.frame.names:
        assert belief(describe(c), name) == pytest.approx(belief(describe(alone), name), abs=1e-9)
    checked, told = c.seam.cmd("record", "check"), c.seam.cmd("describe")
    assert checked.code == 0 and checked.data["ok"], checked.said
    assert c.seam.forget_store() or "self rebuild" in c.seam.unbuilt
    assert c.seam.cmd("describe").out == told.out
    assert c.seam.cmd(*argv).data["runs"]["written"] == 0  # and a third import, after all that, adds nothing


PICK = ("route", "pick", "--type", "feature", "--repo", "example/shop", "--target", "heldout_perf>=2400")


def test_14_live_work_is_picked_started_finished_scored_late_and_shown(shop):
    """`route pick`, `start`, `finish`, a late score, then `describe`, in a log that holds an experiment too. The pick
    is a decision line with the whole answer. The run is outside the log until `finish` writes one run line with its
    document. A score that comes later is read as that run's own. The report on everything counts the run, and its
    belief of the run's configuration moves with the score. The experiment says what it said before. A rebuilt store
    says the same."""
    c = shop.customer()
    ended, seam = stop_of(c.play()), c.seam
    was, first = describe(c), seam.cmd("describe")
    pick = seam.cmd(*PICK)
    assert first.code == 0 and pick.code == 0, (first.said, pick.said)
    picks = [line for line in map(json.loads, seam.lines("decision")) if line.get("did") == "pick"]
    assert [line["answer"]["id"] for line in picks] == [pick.data["id"]] and picks[0]["answer"] == pick.data
    started = seam.cmd("route", "start", "--pick", pick.data["id"], "--choice", "goal", "--base-commit", "a" * 40)
    assert started.code == 0 and len(started.data["runs"]) == 1, started.said
    run, config = started.data["runs"][0]["run"], started.data["runs"][0]["config"]

    def rows() -> list[dict]:
        return [line for line in map(json.loads, seam.lines("run")) if line["id"] == run]

    open_yet = seam.cmd("describe").data["numbers"]  # an open run is no run yet
    assert rows() == [] and [open_yet[k] for k in ("runs", "experiments")] == [first.data["numbers"][k] for k in (
        "runs", "experiments")]
    done = seam.cmd("route", "finish", "--run", run, "--usd", "3.5")
    assert done.code == 0 and (done.data["status"], done.data["outcome"], done.data["usd"]) == ("done", "unknown", 3.5)
    assert len(rows()) == 1 and rows()[0]["document"]["sha256"] and "experiment" not in rows()[0]
    counted = seam.cmd("describe")
    assert counted.data["numbers"]["runs"] == first.data["numbers"]["runs"] + 1
    late = {"schema": LOG_SCHEMA, "kind": "score", "id": "s_late", "run": run, "judge": "bench", "by": "model",
            "name": "heldout_perf", "value": 2500, "scale": "linear", "range": [0, 5000], "better": "higher",
            "at": "2026-11-25T12:00:00+00:00"}
    added = seam.cmd("score", "add", seam.file("late.jsonl", [late]))
    assert added.code == 0 and added.data["written"] == 1, added.said
    scored = seam.cmd("describe")
    assert scored.code == 0 and scored.data["numbers"]["runs"] == counted.data["numbers"]["runs"]
    page = seam.cmd("ui", "runs", "--out", str(seam.scratch / "pages" / "all-runs.html"))
    shown = [held for held in page.data["data"]["runs"] if held["id"] == run]
    assert len(shown) == 1 and (shown[0]["usd"], shown[0]["experiment"], shown[0]["counts"]) == (3.5, None, None)
    assert [(r["name"], r["value"], r["judge"]) for r in shown[0]["readings"]] == [("heldout_perf", 2500, "bench")]
    assert stop_of(c.ask()) == ended  # the experiment beside it
    for name in c.frame.names:
        assert belief(describe(c), name) == pytest.approx(belief(was, name), abs=1e-9)
    again = seam.cmd(*PICK)
    assert again.code == 0 and again.data["id"] != pick.data["id"] and len(seam.lines("decision")) > len(picks)
    if not seam.fake & {"everything", "describer"}:  # a fake of these has no belief of a run of no experiment
        told, now = candidate(counted.data, config), candidate(scored.data, config)
        assert told["own_runs"] == now["own_runs"] == 1 and now["cost"] == pytest.approx(told["cost"])
        assert abs(now["quality"] - told["quality"]) > 1e-6, "the late score tells of the configuration of its run"
    told = seam.cmd("describe")
    checked = seam.cmd("record", "check")
    assert checked.code == 0 and checked.data["ok"], checked.said
    assert seam.forget_store() or "self rebuild" in seam.unbuilt
    assert seam.cmd("describe").out == told.out


def test_15_with_plugins_that_are_no_good_every_command_of_the_core_still_works(shop):
    plain, c = (shop.customer(change=named(name)) for name in ("plain", "broken"))
    plain.lap(), c.lap()
    names = c.seam.break_plugins()
    if not names:  # a fake host loads no plugin, so there is none to break
        assert "plugins" in c.seam.fake
        return
    shown = c.seam.cmd("self", "plugins", "list")
    assert shown.code == 0, shown.said
    assert all(name in json.dumps(shown.data["warnings"]) for name in names)
    held = {plugin["name"]: plugin for plugin in shown.data["plugins"]}
    assert set(names) <= set(held)
    assert not any(held[name][kind] for name in names for kind in ("commands", "generators", "adapters"))
    helped = c.seam.cmd("--help", as_json=False)
    assert helped.code == 0 and all(group in helped.out for group in ("experiment", "record", "score", "next"))
    began = len(c.seam.steps)
    ends = [stop_of(one.play()) for one in (plain, c)]
    assert ends[0] == ends[1]
    for name in c.frame.names:
        assert belief(describe(c), name) == pytest.approx(belief(describe(plain), name), abs=1e-9)
    after = c.seam.steps[began:]
    assert {step.group for step in after} >= {"record", "score", "next", "describe"}
    assert all(step.code == 0 for step in after), [(step.argv, step.said) for step in after if step.code]
    for step in after:  # each command says which plugins are no good, for a person, and prints its answer as before
        said = [line for line in step.err.splitlines() if line.startswith("warning:")]
        assert all(any(name in line for line in said) for name in names), step.err


# Row 16: with no plugin on the path a plain row goes through the whole loop, and with a plugin on the path its
# commands work. Lane `cut-plugins` moves loopmath's own plugins out of the core, each into a folder under `plugins/`.

REPO = Path(__file__).resolve().parents[2]
OWN = ("adapters", "harness", "ocp-old", "research")  # loopmath's own plugins (`plugins/README.md`)
# Core readers still use parts of harness, graph, onboard and e0. These old plugin imports must be gone.
LEAVES = ("loopmath.harness.tune", "loopmath.adapters", "loopmath.graph.labeler",
          "loopmath.onboard.commands", "loopmath.e0.estimate")
CUT = pytest.mark.capability(stage=3, station="cut-plugins")

# One loop in a process of its own, which then says what it loaded and what it could still import.
ALONE = """
import importlib.util, json, sys
from pathlib import Path
from loopmath.kit.thin import run
from loopmath.kit.thin.matrix import Scenario
from loopmath.kit.thin.seam import build

played = run.play(Scenario(), lambda scratch: build({}, scratch), Path(sys.argv[1]))
leaves = sys.argv[2:]
core_packages = {".".join(name.split(".")[:2]) for name in leaves}
loaded = set(sys.modules)  # looking up a dotted name can import its parent package

def present(name):
    parent = importlib.util.find_spec(name.rsplit(".", 1)[0])
    return (parent is not None and parent.submodule_search_locations is not None
            and importlib.util.find_spec(name) is not None)

print(json.dumps({
    "verdict": played.verdict, "skipped": played.skipped, "rows": played.rows,
    "problems": [str(problem) for problem in played.problems],
    "loaded": sorted(m for m in loaded if any(m == name or m.startswith(name + ".") for name in core_packages)),
    "there": [name for name in leaves if present(name)],
    "plugins": sorted(m for m in loaded if m.startswith("loopmath_"))}))
"""


@pytest.fixture(scope="module")
def alone(tmp_path_factory):
    """What a loop on the real modules says, in a process that has the core on its path and nothing else of ours."""
    import os
    import subprocess

    env = {**os.environ, "PYTHONPATH": str(REPO / "src"), "LOOPMATH_NO_UPDATE_CHECK": "1"}
    done = subprocess.run([sys.executable, "-c", ALONE, str(tmp_path_factory.mktemp("alone")), *LEAVES], env=env,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.splitlines()[-1])


def test_16_with_no_plugin_on_the_path_a_plain_row_goes_through_the_whole_loop(alone):
    assert alone["skipped"] is None and alone["problems"] == []
    assert alone["verdict"] == "adopt" and alone["rows"] > 0
    assert alone["plugins"] == []  # no package of a plugin was there to load
    assert alone["loaded"] == []  # and the loop loaded nothing of what leaves the core


@CUT
def test_16_what_the_plugins_took_is_gone_from_the_core(alone):
    assert alone["there"] == []
    assert all((REPO / "plugins" / name / "pyproject.toml").is_file() for name in OWN)


def points_of(folder: Path) -> list[Any]:
    """The entry points that a plugin's project file names, as its installed package would give them."""
    import tomllib
    from importlib.metadata import EntryPoint

    project = tomllib.loads((folder / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    return [EntryPoint(name, value, "loopmath.plugins")
            for name, value in project["entry-points"]["loopmath.plugins"].items()]


@pytest.mark.parametrize("name", ["sample", *[pytest.param(name, marks=CUT) for name in OWN]])
def test_16_with_a_plugin_on_the_path_what_it_adds_is_there_and_the_loop_is_as_before(shop, monkeypatch, name):
    folder = REPO / "plugins" / name
    assert (folder / "pyproject.toml").is_file(), f"plugins/{name} is not there"
    monkeypatch.syspath_prepend(str(folder / "src"))
    plain, c = (shop.customer(change=named(which)) for which in ("plain", "with-it"))
    names = c.seam.with_plugins(points_of(folder))
    if not names:  # a fake host loads no plugin
        assert "plugins" in c.seam.fake
        return
    shown = c.seam.cmd("self", "plugins", "list")
    assert shown.code == 0 and not shown.data.get("warnings"), shown.said
    held = {plugin["name"]: plugin for plugin in shown.data["plugins"]}
    assert set(names) <= set(held)
    added = {kind: [one for which in names for one in held[which][kind]]
             for kind in ("commands", "generators", "adapters")}
    assert any(added.values()), held
    for command in added["commands"]:  # each command it adds is in the command line, with its help
        helped = c.seam.cmd(*command.split(), "--help", as_json=False)
        assert helped.code == 0 and "usage:" in helped.out, (command, helped.said)
    if name == "sample":
        counted = c.seam.cmd("record", "count")
        assert counted.code == 0 and counted.data["counts"]["experiment"] == 1
    assert stop_of(plain.play()) == stop_of(c.play())  # the loop of the core is what it is without the plugin
    for one in c.frame.names:
        assert belief(describe(c), one) == pytest.approx(belief(describe(plain), one), abs=1e-9)
