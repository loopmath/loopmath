"""Was loopmath right: the numbers in the answer of each decision, beside what later runs showed."""

import copy

import pytest

from loopmath.app import INTERFACES, build
from loopmath.contracts import answers, builders, fakes, goals, pipeline, state as st, testing
from loopmath.contracts.builders import Plan
from loopmath.describe import FullDescriber
from loopmath.describe.text import more

BEFORE, WHEN, AFTER = (f"2027-0{m}-01T00:00:00+00:00" for m in (1, 2, 3))
PLAN = Plan(budget={"runs": 120})


def an_app(**use):
    return build({**dict.fromkeys(INTERFACES, "fake"), "describer": FullDescriber, **use})


def played(truth=None, plan=PLAN, **use):
    """An application whose log holds a whole experiment, and the answer it ended with."""
    app = an_app(**use)
    answer = testing.play(app, truth or testing.a_truth(), plan, 1)
    assert answer["action"] == "stop"
    return app, answer


def decide(app, did, answer, at=WHEN, **more_args):
    line = answers.act_line(did, answer, by="ana", at=at, now=answer["as_of"], **more_args)
    assert app.log.append([line]).ok
    return line


def run(ident, arm, value=None, task="t1", usd=None, at=AFTER, **more_args):
    """A run nobody asked for, with a reading when a value is given."""
    cost = {} if usd is None else {"cost": {"usd": usd}}
    row = testing.a_row(ident, experiment="exp-1", arm=arm, task_id=task, **({"ended_at": at} if at else {}), **cost,
                        **more_args)
    return [row] if value is None else [row, testing.a_score(f"s-{ident}", ident, value=value, at=at or AFTER)]


def put(app, *several):
    report = app.log.append([line for lines in several for line in lines])
    assert report.ok, report.to_dict()


def view(app, experiment="exp-1"):
    report = pipeline.describe_answer(app, experiment)
    assert not answers.describe_problems(report)
    return report["numbers"]["was_right"]


def entry(app, line, experiment="exp-1"):
    return next(e for e in view(app, experiment)["decisions"] if e["decision"] == line["id"])


BETTER = (run("a1", "new", 0.9, usd=1.0), run("a2", "new", 0.8, "t2", usd=2.0), run("b1", "old", 0.5, usd=3.0),
          run("b2", "old", 0.4, "t2", usd=3.0))
WORSE = (run("a1", "new", 0.3), run("b1", "old", 0.6))


# A verdict.


def test_an_adopt_that_held():
    app, answer = played(builders.with_arm(testing.a_truth(), "new", quality=0.65))
    assert answer["stop"]["verdict"] == "adopt" and answer["stop"]["sure"] < 1
    line = decide(app, "adopt", answer)
    put(app, *BETTER)
    seen, one = pipeline.look(app, "exp-1"), entry(app, line)
    assert one["said"] == {"verdict": "adopt", "candidate": "new", "sure": answer["stop"]["sure"],
                           "line": answer["stop"]["line"], "held_back": False, "against": False}
    assert one["now"] == goals.sure(seen.engine, seen.experiment, "new") and one["now"] != one["said"]["sure"]
    later, = one["later"]
    assert later.pop("gain") == pytest.approx(0.4)
    assert later == {"candidate": "new", "versus": "old", "tasks": 2, "runs": 2, "versus_runs": 2, "not_asked_runs": 4,
                     "quality": pytest.approx(0.85), "versus_quality": pytest.approx(0.45), "cost_usd": 1.5,
                     "versus_cost_usd": 3.0, "meets": True}
    assert (one["held"], one["why"]) == (True, None)


def test_an_adopt_that_did_not_hold():
    app, answer = played()
    line = decide(app, "adopt", answer)
    put(app, *WORSE)
    one = entry(app, line)
    assert one["held"] is False and one["later"][0]["gain"] == pytest.approx(-0.3)
    assert view(app)["summary"]["did_not_hold"] == 1 and "held      no, by the later runs alone" in more(
        pipeline.describe_answer(app, "exp-1"))


def test_with_no_later_run_of_both_on_one_task_nothing_is_said():
    app, answer = played()
    line = decide(app, "adopt", answer)
    for lines in ((), (run("a1", "new", 0.9),), (run("b2", "old", 0.1, "t2"),), (run("b1", "old", status="failed"),),
                  (run("b3", "old"),)):  # with no reading
        put(app, *lines)
        one = entry(app, line)
        assert (one["later"], one["held"]) == ([], None) and "no later run" in one["why"]
    put(app, run("b4", "old", 0.1))
    assert entry(app, line)["held"] is True and entry(app, line)["later"][0]["tasks"] == 1


def test_only_runs_after_the_line_are_later():
    app, answer = played()
    line = decide(app, "adopt", answer)
    put(app, run("a1", "new", 0.1, at=BEFORE), run("b1", "old", 0.9, at=BEFORE), run("a2", "new", 0.1, at=None),
        run("b2", "old", 0.9, at=None), run("a3", "new", 0.1, at=WHEN), run("b3", "old", 0.9, at=WHEN))
    assert entry(app, line)["later"] == []
    put(app, run("a4", "new", 0.9, at="2027-02-01T02:00:00+01:00"), run("b4", "old", 0.1, at=AFTER))
    assert [c["runs"] for c in entry(app, line)["later"]] == [1] and entry(app, line)["held"] is True


def test_the_weights_of_the_tasks_hold():
    app, answer = played(plan=Plan(budget={"runs": 120}, more={"task_weights": {"t1": 3.0, "t2": 1.0}}))
    line = decide(app, "adopt", answer)
    put(app, *BETTER)
    assert entry(app, line)["later"][0]["quality"] == pytest.approx((3 * 0.9 + 0.8) / 4)


def test_a_candidate_is_compared_on_the_tasks_both_ran():
    app, answer = played()
    line = decide(app, "adopt", answer)
    put(app, run("a1", "new", 0.9), run("a2", "new", 0.1, "t2"), run("b1", "old", 0.5), run("b3", "old", 0.0, "t3"),
        run("a4", "new", 0.7))
    later, = entry(app, line)["later"]
    assert (later["tasks"], later["runs"], later["versus_runs"]) == (1, 2, 1)
    assert later["quality"] == pytest.approx(0.8) and later["versus_quality"] == pytest.approx(0.5)


def test_a_later_score_changes_no_number_that_was_said():
    app, answer = played()
    line = decide(app, "adopt", answer)
    said = copy.deepcopy(entry(app, line)["said"])
    put(app, *WORSE)
    assert entry(app, line)["said"] == said
    put(app, [testing.a_score("again", "a1", value=1.0, at="2027-04-01T00:00:00+00:00")])
    one = entry(app, line)
    assert one["said"] == said and one["held"] is True


def test_a_keep_holds_when_no_other_candidate_meets_the_goal():
    truth = builders.with_arm(testing.a_truth(), "new", quality=0.2)
    truth = builders.with_arm(truth, "third", quality=0.2, parts={"prompt": "v3"})
    app, answer = played(truth, Plan(budget={"runs": 200}))
    assert answer["stop"]["verdict"] == "keep"
    line = decide(app, "keep", answer)
    put(app, run("b1", "old", 0.5), run("a1", "new", 0.4))
    seen, one = pipeline.look(app, "exp-1"), entry(app, line)
    assert one["now"] == goals.sure_none(seen.engine, seen.experiment)
    assert (one["held"], [c["candidate"] for c in one["later"]], one["said"]["candidate"]) == (True, ["new"], "old")
    put(app, run("c1", "third", 0.9))
    one = entry(app, line)
    assert one["held"] is False and [c["meets"] for c in one["later"]] == [False, True]


def test_an_undecided_answer_claimed_nothing():
    app, answer = played(builders.with_arm(testing.a_truth(), "new", quality=0.5), Plan(budget={"runs": 6}))
    assert answer["stop"]["verdict"] == "undecided"
    line = decide(app, "keep", answer)
    put(app, *BETTER)
    one = entry(app, line)
    assert (one["held"], one["said"]["verdict"], one["later"][0]["meets"]) == (None, "undecided", True)
    assert "claimed nothing" in one["why"] and view(app)["summary"]["not_known"] == 1


def test_an_answer_to_run_claimed_nothing():
    app = an_app()
    testing.define(app, testing.a_truth(), PLAN)
    line = decide(app, "keep", pipeline.next_answer(app, "exp-1"))
    one = entry(app, line)
    assert (one["said"], one["later"], one["held"]) == (None, None, None) and "it was to run" in one["why"]


def test_against_the_answer_it_is_still_the_answer_that_is_compared():
    app, answer = played()
    line = decide(app, "keep", answer)
    put(app, *BETTER)
    one = entry(app, line)
    assert one["said"]["against"] and (one["said"]["verdict"], one["said"]["candidate"]) == ("adopt", "new")
    assert one["held"] is True and "the decision went against it" in more(pipeline.describe_answer(app, "exp-1"))


# A goal with cost in it.


def costly(*later):
    app, answer = played(testing.a_truth(), Plan(goal={"kind": "cheapest_within_margin", "margin": 0.05},
                                                 budget={"runs": 120}))
    line = decide(app, "adopt", answer)
    put(app, *later)
    return entry(app, line)


def test_a_goal_with_cost_reads_the_later_dollars():
    assert costly(run("a1", "new", 0.5, usd=1.0), run("b1", "old", 0.5, usd=2.0))["held"] is True
    assert costly(run("a1", "new", 0.5, usd=2.0), run("b1", "old", 0.5, usd=1.0))["held"] is False
    assert costly(run("a1", "new", 0.4, usd=1.0), run("b1", "old", 0.5, usd=2.0))["held"] is False


def test_later_dollars_that_are_not_known_are_not_0():
    one = costly(run("a1", "new", 0.5), run("b1", "old", 0.5, usd=2.0))
    assert one["later"][0]["cost_usd"] is None and one["later"][0]["versus_cost_usd"] == 2.0
    assert (one["later"][0]["meets"], one["held"]) == (None, None) and "no dollars" in one["why"]
    some = costly(run("a1", "new", 0.5, usd=1.0), run("a2", "new", 0.5, "t2"), run("b1", "old", 0.5, usd=2.0),
                  run("b2", "old", 0.5, "t2", usd=2.0))
    assert some["later"][0]["cost_usd"] is None and some["held"] is None


def test_under_cost_per_accepted_a_run_counts_as_accepted_or_not():
    app, answer = played(builders.with_arm(testing.a_truth(), "new", quality=0.95),
                         Plan(goal={"kind": "cost_per_accepted", "accept_at": 0.7}, budget={"runs": 150}))
    line = decide(app, "adopt" if answer["stop"]["verdict"] == "adopt" else "keep", answer)
    put(app, run("a1", "new", 0.71, usd=1.0), run("a2", "new", 0.69, usd=1.0), run("b1", "old", 0.9, usd=4.0))
    later, = entry(app, line)["later"]
    assert (later["quality"], later["versus_quality"], later["meets"]) == (0.5, 1.0, True)


# No base.


def test_with_no_base_the_best_is_compared_with_each_other_candidate():
    truth = builders.with_arm(testing.a_truth(), "old", base=False)
    truth = builders.with_arm(truth, "third", quality=0.2, parts={"prompt": "v3"})
    app, answer = played(truth, Plan(budget={"runs": 200}))
    assert (answer["stop"]["verdict"], answer["stop"]["candidate"]) == ("best", "new")
    line = decide(app, "adopt", answer)
    put(app, run("a1", "new", 0.6), run("b1", "old", 0.5))
    one = entry(app, line)
    assert one["held"] is True and [c["versus"] for c in one["later"]] == ["old"]
    put(app, run("c1", "third", 0.7))
    one = entry(app, line)
    assert one["held"] is False and {c["versus"]: c["meets"] for c in one["later"]} == {"old": True, "third": False}


# Held back tasks.


def test_no_number_of_a_held_back_task_is_shown():
    app, answer = played(testing.a_truth(), Plan(budget={"runs": 200}, held_back=("t3",)))
    assert answer["stop"]["verdict"] == "adopt" and "held back tasks" in answer["stop"]["checked"]
    line = decide(app, "adopt", answer)
    put(app, run("a1", "new", 0.1, "t3"), run("b1", "old", 0.9, "t3"))
    one = entry(app, line)
    assert one["said"]["held_back"] and one["said"]["sure"] is None and one["later"] == []
    assert "read on held back tasks, which show no numbers" in more(pipeline.describe_answer(app, "exp-1"))
    put(app, run("a2", "new", 0.9), run("b2", "old", 0.1))
    later, = entry(app, line)["later"]
    assert (later["tasks"], later["quality"], later["versus_quality"]) == (1, 0.9, 0.1)


# Takes.


def taken(app, *keys, predicted=0.62, at=WHEN, purpose="search"):
    """A take of some keys, with a predicted quality for each."""
    seen = pipeline.look(app, "exp-1")
    runs = [st.hand_out(seen.experiment, seen.state, key, purpose=purpose,
                        chosen={"by": "plan", "p": None, "predicted": predicted}) for key in keys]
    answer = answers.next_answer(seen.experiment, seen.engine, seen.state, action="run", runs=runs)
    assert not answers.next_problems(answer)
    line = answers.take_line(answer, by="runner", at=at, now=answer["as_of"], writer="w")
    assert app.log.append([line]).ok
    return line


def make(line, *values, usd=2.0):
    """The rows of a take's runs, with a reading for each value that is given."""
    out = []
    for held, value in zip(line["runs"], values):
        out.append(run(held["id"], held["arm"], value, held["task_id"], usd, pair=held["pair"], chosen=held["chosen"]))
    return out


KEYS = [("new", "t1", "t1#90"), ("old", "t1", "t1#90")]


def test_a_take_shows_what_it_was_planned_to_cost_and_what_it_cost():
    app, _ = played()
    line = taken(app, *KEYS)
    one = entry(app, line)
    planned = line["answer"]["price_usd"]["usd"]
    assert one["said"] == {"runs": 2, "price_usd": planned, "predicted": pytest.approx(0.62)} and planned > 0
    assert (one["later"]["made"], one["later"]["usd"], one["later"]["compared"]) == (0, None, 0)
    assert "none of its runs" in one["why"]
    put(app, *make(line, 0.7, 0.4))
    one = entry(app, line)
    assert one["later"] == {"made": 2, "scored": 2, "unknown_usd": 0, "usd": 4.0, "compared": 2,
                            "predicted": pytest.approx(0.62), "quality": pytest.approx(0.55)}
    assert (one["held"], one["now"], one["why"]) == (None, None, None)
    held = view(app)["summary"]
    assert (held["takes"], held["planned_usd"], held["usd"], held["runs"]) == (1, planned, 4.0, 2)
    assert (held["predicted"], held["quality"]) == (pytest.approx(0.62), pytest.approx(0.55))
    assert (held["held"], held["did_not_hold"], held["not_known"]) == (0, 0, 0)


def test_a_take_with_a_run_that_is_not_made_or_has_no_dollars_has_no_cost():
    app, _ = played()
    line = taken(app, *KEYS)
    put(app, make(line, 0.7)[0])
    one = entry(app, line)["later"]
    assert (one["made"], one["unknown_usd"], one["usd"], one["compared"]) == (1, 1, None, 1)
    put(app, *make(line, None, 0.4, usd=None)[1:])
    one = entry(app, line)["later"]
    assert (one["made"], one["unknown_usd"], one["usd"], one["compared"]) == (2, 1, None, 2)
    assert view(app)["summary"]["usd"] is None and "cost unknown (1 runs" in more(pipeline.describe_answer(app, "exp-1"))


def test_the_cost_of_a_take_has_the_judging_in_it_as_its_price_has():
    app, _ = played()
    line = taken(app, *KEYS)
    rows = make(line, 0.7, 0.4)
    for lines in rows:
        lines[1]["cost"] = {"usd": 0.25}
    put(app, *rows)
    assert entry(app, line)["later"]["usd"] == pytest.approx(4.5)


def test_a_take_with_no_predicted_quality_shows_none():
    app, _ = played()
    line = taken(app, *KEYS, predicted=None)
    put(app, *make(line, 0.7, 0.4))
    one = entry(app, line)
    assert one["said"]["predicted"] is None
    assert (one["later"]["compared"], one["later"]["predicted"], one["later"]["quality"]) == (0, None, None)
    assert view(app)["summary"]["runs"] == 0


def test_a_take_on_held_back_tasks_shows_no_numbers():
    app, _ = played(testing.a_truth(), Plan(budget={"runs": 200}, held_back=("t3",)))
    line = taken(app, KEYS[0], ("new", "t3", "t3#90"), purpose="held_back")
    put(app, *make(line, 0.7, 0.4))
    one = entry(app, line)
    assert (one["said"], one["later"], one["held"]) == (None, None, None) and "held back" in one["why"]


# What has no numbers.


def test_an_overrule_has_nothing_to_compare_and_what_it_overruled_is_still_shown():
    app, answer = played()
    line = decide(app, "adopt", answer)
    over = answers.act_line("overrule", None, by="bo", at=AFTER, now=answer["as_of"], experiment="exp-1",
                            target=line["id"])
    put(app, [over], *BETTER)
    entries = view(app)["decisions"]
    assert [e["did"] for e in entries] == ["adopt", "overrule"]
    assert (entries[1]["said"], entries[1]["later"], entries[1]["held"]) == (None, None, None) and entries[1]["why"]
    assert entries[0]["held"] is True or entries[0]["later"] == []


def test_over_everything_it_holds_the_decisions_of_every_experiment():
    app, answer = played()
    line = decide(app, "adopt", answer)
    pick = {"schema": "loopmath.log/0.1", "kind": "decision", "id": "p-1", "did": "pick", "experiment": None, "by": "cy",
            "at": BEFORE, "as_of": answers.plain_as_of(answer["as_of"])}
    put(app, [pick], *BETTER)
    held = view(app, None)
    assert [(e["decision"], e["experiment"]) for e in held["decisions"]] == [("p-1", None), (line["id"], "exp-1")]
    one, alone = held["decisions"][1], entry(app, line)
    assert one["now"] is None and {k: v for k, v in one.items() if k != "now"} == \
        {k: v for k, v in alone.items() if k != "now"}
    assert held["decisions"][0]["why"] and held["summary"]["held"] == 1


def test_it_gives_no_word_of_advice():
    app, answer = played()
    decide(app, "adopt", answer)
    put(app, *WORSE)
    one, = view(app)["decisions"]
    assert set(one) == {"decision", "experiment", "did", "said", "now", "later", "held", "why"}
    assert pipeline.next_answer(app, "exp-1")["stop"]["verdict"] == "adopt"  # the decision line stays in force


class Searching(fakes.FakeEngine):
    """An engine that is asked for draws of the search tasks alone."""

    def draws(self, keys, n, rng, tasks=None):
        assert tasks is None
        return super().draws(keys, n, rng, tasks)


def test_what_is_said_of_today_is_of_the_search_tasks():
    app, answer = played(testing.a_truth(), Plan(budget={"runs": 200}, held_back=("t3",)))
    line = decide(app, "adopt", answer)
    other = an_app(engine=Searching)
    other.log.files, other.log.docs = app.log.files, app.log.docs
    assert entry(other, line)["now"] == entry(app, line)["now"] is not None
