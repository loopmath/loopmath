"""The integration test: a made up customer plays the loop through the public commands only, and the 21
assertions of plans/02-thin-path.md section 6.2 hold. The number of each assertion is in its test's name.

Two things are read past the commands, because a command cannot say them of itself: the bytes of the log's
files, for what was really written, and a copy of the log with nothing beside it, for what the log alone gives.

Where an assertion needs a command that comes with a lane that is not merged yet, that part is left out until
the command is there; `conftest.py` fails the test when it is missing after its lane is merged.
"""

from __future__ import annotations

import json
import sys

import pytest

from loopmath.contracts import LOG_SCHEMA
from loopmath.contracts.builders import at_minute
from loopmath.kit.thin import checks
from loopmath.kit.thin.customer import Killed
from loopmath.kit.thin.faults import FAULTS
from loopmath.kit.thin.frame import TASKS
from loopmath.kit.thin.matrix import Scenario
from loopmath.kit.thin.seam import (candidate, core, counted, decision_shown, line_reports, not_asked, rests_on,
                                    spent_on_runs, verdict_in_text)


def named(name: str):
    """An edit of the input file that gives the experiment this id."""
    return lambda given: {**given, "id": name}


def stop_of(step) -> tuple[str, str]:
    return step.data["stop"]["verdict"], step.data["stop"]["candidate"]


def first_batch(c) -> list[dict]:
    """Ask once, make the runs, record their rows with no score. Returns the result files."""
    answer = c.ask()
    assert answer.data["action"] == "run", answer.out
    return [c.record(entry, scores=False) for entry in c.launch(answer.data["runs"])]


def rows_until_it_waits(c) -> tuple[list[dict], dict]:
    """Record rows with no score for as long as `next` hands out runs. Returns the result files and the answer
    that no longer does. One policy waits after each batch, another when every planned run is made."""
    made: list[dict] = []
    for _ in range(100):
        answer = c.ask()
        if answer.data["action"] != "run":
            return made, answer.data
        made += [c.record(entry, scores=False) for entry in c.launch(answer.data["runs"])]
    raise AssertionError("`next` handed out runs 100 times in a row")


def add_scores(c, lines: list[dict]):
    return c.seam.cmd("score", "add", c.seam.file("scores.jsonl", lines))


def statuses(step) -> set[str]:
    return {line["status"] for line in line_reports(step)}


def describe(c):
    described = c.seam.cmd("describe", "--experiment", c.experiment)
    assert described.code == 0, described.said
    return described


def quality(c, name: str) -> float | None:
    return candidate(describe(c).data, name)["quality"]


def test_01_record_check_finds_no_problem_in_a_clean_loop(shop):
    c = shop.customer()
    assert stop_of(c.play()) == ("adopt", "new")
    check = c.seam.cmd("record", "check")
    assert check.unbuilt or check.code == 0, check.said


def test_02_the_adapter_run_twice_adds_nothing(shop):
    c = shop.customer()
    c.play()
    lines, files, answer = c.seam.lines("run"), c.seam.files_text(), c.ask()
    again = c.seam.add([entry["row"] for entry in c.entries()])
    assert again.code == 0, again.said
    assert statuses(again) == {"unchanged"}
    assert [line["id"] for line in line_reports(again)] == [entry["row"]["id"] for entry in c.entries()]
    assert c.seam.lines("run") == lines
    assert c.seam.files_text() == files  # not one byte more in the log's files
    assert c.ask().out == answer.out


def test_03_a_run_killed_and_started_again_adds_no_second_line(shop):
    c = shop.customer(kill_after_rows=3)
    with pytest.raises(Killed):
        c.play()
    c = shop.again(c)
    assert c.play().data["action"] == "stop"
    ids = [json.loads(line)["id"] for line in c.seam.lines("run")]
    assert len(ids) == len(set(ids)) == len(c.entries())
    assert checks.one_line_each(c) == []  # and so it is in the files: each row once, as it was sent


def test_04_a_lost_cost_is_unknown_never_0_and_does_not_move_a_goal_with_no_cost(shop):
    paid = shop.customer(Scenario(), change=named("lost-cost"))
    lost = shop.customer(Scenario(dollars="missing_all"), change=named("lost-cost"))
    with_dollars, without = paid.play(), lost.play()
    assert stop_of(with_dollars) == stop_of(without) == ("adopt", "new")
    assert spent_on_runs(without.data)[1] == len(lost.entries())
    usd, unknown = spent_on_runs(with_dollars.data)
    assert usd > 0 and unknown == 0
    assert [rests_on(without.data, name)["priced_runs"] for name in ("old", "new")] == [0, 0]
    described = lost.seam.cmd("describe", "--experiment", "lost-cost")
    assert [candidate(described.data, name)["cost"] for name in ("old", "new")] == [None, None]


def test_05_a_planted_gain_is_adopted_a_planted_null_and_a_planted_loss_are_not(shop):
    def stops(truth: str) -> list[tuple[str, str]]:
        return [stop_of(shop.customer(Scenario(truth=truth, seed=seed)).play()) for seed in (1, 2, 3)]

    assert stops("gain_0.30") == [("adopt", "new")] * 3
    assert "adopt" not in [verdict for verdict, _ in stops("loss_0.10")]
    assert [verdict for verdict, _ in stops("no_gain")].count("adopt") <= 1


def test_06_a_candidate_whose_build_changed_under_the_same_name_is_reported(shop):
    def with_parts(given: dict) -> dict:
        for held, prompt in zip(given["candidates"], ("v2", "v3")):
            held["parts"] = {"prompt": prompt}
        return given

    c = shop.customer(change=with_parts)
    c.lap()
    before = c.ask()
    changed = {"schema": LOG_SCHEMA, "kind": "experiment", "event": "candidate", "experiment": c.experiment,
               "id": "e-changed", "candidate": {"name": "new", "parts": {"prompt": "v4"}},
               "at": at_minute(c.frame.plan.start, 5000)}
    step = c.seam.add([changed])
    assert step.code == 1, step.said
    assert [(line["id"], line["status"]) for line in line_reports(step)] == [("e-changed", "refused")]
    assert "new" in json.dumps(step.data)  # the report names the candidate
    assert c.ask().out == before.out


def test_06_two_harnesses_under_one_candidate_are_kept_in_the_rows_and_reported_by_record_check(shop):
    c = shop.customer()
    builds: dict[str, str] = {}
    for _ in range(20):
        answer = c.ask()
        assert answer.data["action"] == "run", answer.out
        for entry in c.launch(answer.data["runs"]):
            if entry["row"]["arm"] == "new" and len(builds) < 2:
                entry["row"]["harness"] = builds[entry["row"]["id"]] = f"build-{len(builds) + 1}"
            c.record(entry)
        if len(builds) == 2:
            break
    assert sorted(builds.values()) == ["build-1", "build-2"]
    shown = {row["id"]: row.get("harness") for row in map(json.loads, c.seam.lines("run"))}
    written = {line["id"]: line.get("harness") for _, line in c.seam.written() if line.get("id") in builds}
    assert {i: shown[i] for i in builds} == written == builds  # the log keeps what tells the two builds apart
    assert c.ask().code == 0
    check = c.seam.cmd("record", "check")
    if not check.unbuilt:
        said = json.dumps(check.data["problems"])
        assert "harness" in said and "new" in said, check.said


def test_07_with_no_score_next_waits_and_names_the_runs_and_a_late_score_moves_it(shop):
    c = shop.customer()
    made, waiting = rows_until_it_waits(c)
    assert waiting["action"] == "wait"
    assert sorted(waiting["wait"]["blocking"]) == sorted(entry["row"]["id"] for entry in made)
    c.score_unscored()
    assert c.ask().data["action"] != "wait"


def test_08_task_ids_are_the_same_over_two_batches(shop):
    c, twin = shop.customer(change=named("batches")), shop.customer(change=named("batches"))
    first, second = c.lap(), c.lap()
    assert {run["task_id"] for run in first.data["runs"] + second.data["runs"]} <= set(TASKS)
    assert not {run["id"] for run in first.data["runs"]} & {run["id"] for run in second.data["runs"]}
    assert twin.lap().data["runs"] == first.data["runs"]
    assert twin.lap().data["runs"] == second.data["runs"]


def test_09_after_next_act_a_late_score_leaves_the_decision_line_untouched(shop):
    c = shop.customer()
    stop = c.play()
    act = c.act(stop)
    assert act.code == 0, act.said
    lines = c.seam.lines("decision")
    assert len(lines) == 1
    line = json.loads(lines[0])
    assert (line["did"], line["candidate"], line["answer"]) == ("adopt", "new", stop.data)
    assert add_scores(c, [c.reading(c.entries()[0], call=7, days=3)]).code == 0
    after = c.ask()
    assert c.seam.lines("decision") == lines
    assert after.data["action"] == "stop" and decision_shown(after.data) == line["id"]


def test_10_the_log_split_over_two_files_gives_the_same_answers_apart_from_as_of(shop):
    one = shop.customer(Scenario(), change=named("split"))
    two = shop.customer(Scenario(machines="two"), change=named("split"))
    a, b = one.play(), two.play()
    assert {"runner-a.jsonl", "runner-b.jsonl"} <= set(two.seam.file_names())
    assert core(a.data) == core(b.data)
    assert core(describe(one).data) == core(describe(two).data)


def test_11_delete_the_store_ask_again_on_the_same_files_same_bytes(shop):
    c = shop.customer()
    c.lap(), c.lap()
    for ask in (c.ask, c.play):  # in the middle of the loop, and at its end
        answer = ask()
        assert c.seam.forget_store() or "self rebuild" in c.seam.unbuilt
        assert c.ask().out == answer.out
        # the same with the cached answer changed first, and on a copy of the log with no store beside it
        assert checks.rebuilt(c, answer) == []
        assert checks.rebuilt(c, describe(c), "describe", "--experiment", c.experiment) == []


@pytest.mark.parametrize("truth", ["gain_0.30", "loss_0.10"])
def test_12_the_verdict_in_the_text_equals_the_verdict_in_the_json(shop, truth):
    c = shop.customer(Scenario(truth=truth))
    stop = c.play()
    assert verdict_in_text(c.ask(as_json=False).out) == stop.data["stop"]["verdict"]


def test_13_a_run_nobody_asked_for_is_used_and_counted_also_in_a_run_answer(shop):
    c = shop.customer()
    c.lap()
    fault = FAULTS["unasked_run"]
    did = fault.inject(c)
    assert did.after.data["action"] == "run" and not_asked(did.after.data) == 1
    assert fault.expect(c, did, c.play()) == []


def test_13_a_run_of_a_candidate_that_is_not_listed_is_counted_and_cannot_win(shop):
    c = shop.customer()
    c.lap()
    fault = FAULTS["unlisted_candidate"]
    did = fault.inject(c)
    assert counted(did.after.data, "undeclared") == 1
    stop = c.play()
    assert fault.expect(c, did, stop) == []
    assert stop_of(stop) == ("adopt", "new")


def test_14_no_command_tries_the_network_or_writes_outside_its_folder(shop):
    c = shop.customer(Scenario(dollars="tokens"))  # tokens, so that the price table is read
    c.act(c.play())
    for argv in (("describe", "--experiment", c.experiment), ("record", "check"), ("describe",)):
        step = c.seam.cmd(*argv)
        assert step.unbuilt or step.code == 0, step.said
    # the `shop` fixture fails this test on any write outside its folder and any try at the network


def test_15_the_second_judges_late_reading_changes_a_scored_runs_quality_once(shop):
    c = shop.customer(Scenario(scores="two_judges"))
    made = first_batch(c)
    lines = [line for entry in made for line in entry["now"]]
    assert add_scores(c, [line for line in lines if line["judge"] == "j1"]).code == 0
    before = quality(c, "new")
    new_runs = {entry["row"]["id"] for entry in made if entry["row"]["arm"] == "new"}
    late = next(line for line in lines if line["judge"] == "j2" and line["run"] in new_runs)
    assert add_scores(c, [late]).code == 0
    after = quality(c, "new")
    assert after != before
    assert statuses(add_scores(c, [late])) == {"unchanged"}
    assert quality(c, "new") == after


def test_16_a_correction_changes_the_quality_once_and_the_replaced_reading_is_listed(shop):
    c = shop.customer()
    made = first_batch(c)
    c.score_unscored()
    before = quality(c, "new")
    entry = next(e for e in made if e["row"]["arm"] == "new")
    first = entry["now"][0]
    fixed = c.reading(entry, first["judge"], value=0.02, replaces=first["id"])
    assert add_scores(c, [fixed]).code == 0
    after = quality(c, "new")
    assert after < before
    assert statuses(add_scores(c, [fixed])) == {"unchanged"}
    assert quality(c, "new") == after
    shown = c.seam.cmd("score", "show", "--experiment", c.experiment)
    if not shown.unbuilt:
        assert shown.code == 0, shown.said
        assert first["id"] in json.dumps(shown.data.get("skipped"))


def test_17_a_new_price_table_moves_worked_out_dollars_and_not_paid_ones(shop):
    priced, paid = shop.customer(Scenario(dollars="tokens")), shop.customer(Scenario(dollars="paid"))
    for c in (priced, paid):
        c.lap(), c.lap()
    before = [c.ask() for c in (priced, paid)]
    for c in (priced, paid):
        c.seam.raise_prices(2.0)
    after = [c.ask() for c in (priced, paid)]
    assert spent_on_runs(after[0].data)[0] == pytest.approx(2 * spent_on_runs(before[0].data)[0], rel=1e-6)
    assert spent_on_runs(after[1].data) == spent_on_runs(before[1].data)
    for c, old, new in zip((priced, paid), before, after):
        was, now = old.data["as_of"], new.data["as_of"]
        assert was["prices"] != now["prices"] and was["log"] == now["log"]
        assert any("price" in json.dumps(warning) for warning in new.data["warnings"])
        assert not any("price" in json.dumps(warning) for warning in old.data["warnings"])
        assert c.seam.forget_store() or "self rebuild" in c.seam.unbuilt
        assert c.ask().out == new.out  # a warm store and a rebuilt one agree


def test_18_next_act_with_an_answer_older_than_the_log_writes_that_answer_with_both_stamps(shop):
    c = shop.customer()
    stop = c.play()
    assert add_scores(c, [c.reading(c.entries()[0], call=7, days=3)]).code == 0
    now = c.ask().data["as_of"]
    assert now["log"] != stop.data["as_of"]["log"]
    act = c.act(stop)
    assert act.code == 0, act.said
    line = json.loads(c.seam.lines("decision")[0])
    assert line["answer"] == stop.data
    assert line["as_of"]["log"] == now["log"]
    assert act.data["moved"] is True


@pytest.mark.parametrize("goal", ["cost_cap", "margin", "per_accepted"])
def test_19_a_goal_with_cost_in_it_and_no_dollars_gets_no_adopt_and_names_cost(shop, goal):
    stop = shop.customer(Scenario(goal=goal, dollars="missing_all")).play().data["stop"]
    assert stop["verdict"] == "undecided"  # `best` would be a verdict on cost too
    assert "cost" in json.dumps(stop["not_checked"])


def test_20_two_experiments_in_one_log_never_get_each_others_answer(shop):
    a = shop.customer(Scenario(), change=named("exp-a"))
    b = shop.customer(Scenario(truth="loss_0.10", seed=2), beside=a, change=named("exp-b"))
    ends: dict[str, tuple[str, str]] = {}
    for _ in range(400):
        for c in (a, b):
            if c.experiment in ends:
                continue
            asked = c.ask(keep=False)
            step = c.lap()
            assert core(step.data) == core(asked.data)  # the other one's question came in between and changed nothing
            assert step.data["experiment"] == c.experiment
            assert {run["experiment"] for run in step.data.get("runs") or []} <= {c.experiment}
            if step.data["action"] == "stop":
                ends[c.experiment] = stop_of(step)
        if len(ends) == 2:
            break
    assert ends["exp-a"] == ("adopt", "new")
    assert ends["exp-b"][0] != "adopt"
    assert sum(rests_on(a.ask().data, name)["own_runs"] for name in ("old", "new")) == len(a.entries())


def test_21_with_the_harness_record_package_blocked_a_plain_row_is_recorded_folded_and_used(shop, monkeypatch):
    for name in [m for m in sys.modules if m == "loopmath.harness_record" or m.startswith("loopmath.harness_record.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.delattr(sys.modules["loopmath"], "harness_record", raising=False)
    monkeypatch.setitem(sys.modules, "loopmath.harness_record", None)  # any import of it now fails
    with pytest.raises(ImportError):
        from loopmath import harness_record  # noqa: F401
    c = shop.customer()
    c.lap()
    answer = c.ask()
    assert answer.code == 0, answer.said
    assert sum(rests_on(answer.data, name)["own_runs"] for name in ("old", "new")) == len(c.entries()) > 0


def test_the_scorer_and_the_engine_put_a_quality_on_the_end_at_one_place():
    """The scorer puts a quality that is this close to 0 or 1 on the end, and the engine reads one that close as pass
    or fail. Were the two numbers not one, a quality between them would be a score in between for one of the two."""
    from loopmath.contracts import state
    from loopmath.engines import frontier
    from loopmath.score import scorer

    assert scorer.ROUNDING is state.ON_THE_END and frontier.ROUNDING is state.ON_THE_END
    assert 0 < state.ON_THE_END < 1e-6
