"""Was loopmath right: the numbers in the answer of each decision, beside what later runs showed."""

import copy
import json
from dataclasses import replace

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
    assert later == {"candidate": "new", "versus": "old", "on": "search tasks", "tasks": 2, "runs": 2, "versus_runs": 2,
                     "not_asked_runs": 4, "quality": pytest.approx(0.85), "versus_quality": pytest.approx(0.45), "cost_usd": 1.5,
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
    put(app, run("b1", "old", 0.5), run("a1", "new", 0.4), run("c1", "third", 0.1))
    seen, one = pipeline.look(app, "exp-1"), entry(app, line)
    assert one["now"] == goals.sure_none(seen.engine, seen.experiment)
    assert (one["held"], one["said"]["candidate"]) == (True, "old")
    assert [c["candidate"] for c in one["later"]] == ["new", "third"]
    put(app, run("c2", "third", 1.0))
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


def test_a_mean_of_dollars_that_are_not_all_known_is_unknown():
    one = costly(run("a1", "new", 0.5, usd=0.0), run("a2", "new", 0.5), run("b1", "old", 0.5, usd=2.0))
    assert one["later"][0]["cost_usd"] is None and one["later"][0]["versus_cost_usd"] == 2.0
    assert (one["later"][0]["meets"], one["held"]) == (None, None) and "no dollars" in one["why"]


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
    put(app, run("a1", "new", 0.6), run("b1", "old", 0.5), run("c1", "third", 0.4))
    one = entry(app, line)
    assert one["held"] is True and [c["versus"] for c in one["later"]] == ["old", "third"]
    put(app, run("c2", "third", 1.0))
    one = entry(app, line)
    assert one["held"] is False and {c["versus"]: c["meets"] for c in one["later"]} == {"old": None, "third": None}


FOUR = {"old": "v1", "new": "v2", "mid": "v3", "low": "v4"}
NEAR = {"kind": "cheapest_within_margin", "margin": 0.1}
CAP = {"kind": "best_under_cost", "cost_cap_usd": 2.0}


def best(*runs, claimed="mid", goal=NEAR, arms=FOUR, pooled=()):
    """What a verdict `best` on a candidate said, beside later runs. There is no base. `pooled`: names that the answer
    held as one."""
    truth = testing.a_truth(arms={n: builders.Arm(0.5, 1.0, {"prompt": v}) for n, v in arms.items()})
    app = an_app()
    testing.define(app, truth, Plan(goal=goal, budget={"runs": 5}))
    seen = pipeline.look(app, "exp-1")
    stop = goals.Verdict("best", claimed, 0.97, 0.95, "claim", "grounds", (), ())
    answer = answers.next_answer(seen.experiment, seen.engine, seen.state, action="stop", stop=stop)
    for name in pooled:
        answer["rests_on"]["candidates"][name]["pooled_with"] = [n for n in pooled if n != name]
    answer = answers.seal({k: v for k, v in answer.items() if k != "id"})
    line = decide(app, "adopt", answer)
    put(app, *runs)
    return entry(app, line)


RULE = [("new", 0.9, 3.0), ("mid", 0.82, 2.0), ("low", 0.75, 1.0), ("old", 0.5, 5.0)]


def test_with_no_base_the_rule_is_applied_once_to_all_the_candidates():
    """Against each other one alone, the middle one loses to the cheapest; among all three it is the best."""
    one = best(*(run(f"x-{n}", n, q, usd=c) for n, q, c in RULE))
    assert one["held"] is True and [c["versus"] for c in one["later"]] == ["old", "new", "low"]
    assert {c["meets"] for c in one["later"]} == {None}


def test_with_no_base_the_rule_says_no_to_the_one_that_is_not_the_best():
    assert best(*(run(f"x-{n}", n, q, usd=c) for n, q, c in [*RULE[:1], ("mid", 0.75, 2.0), *RULE[2:]]))["held"] is False


def test_with_no_base_an_untested_rival_leaves_it_unknown():
    three = [(n, q, c) for n, q, c in RULE if n != "low"]
    one = best(*(run(f"x-{n}", n, q, usd=c) for n, q, c in three))
    assert one["held"] is None and "no later run" in one["why"] and len(one["later"]) == 2


def test_with_no_base_runs_on_different_tasks_disprove_nothing():
    """Two on two tasks say who is better on those, and the rule is about a task that all of them ran."""
    some = [run("m1", "mid", 0.95, usd=1.0), run("m2", "mid", 0.05, "t2", usd=1.0), run("n1", "new", 0.50, usd=2.0),
            run("n2", "new", 0.98, "t2", usd=2.0), run("l1", "low", 0.4, usd=3.0)]
    one = best(*some)
    assert one["held"] is None and "no later run of every candidate" in one["why"]
    assert best(*some, run("o1", "old", 0.10, usd=3.0))["held"] is True
    worse = [("old", 0.5, 1.0), ("new", 0.9, 3.0), ("mid", 0.7, 3.5)]
    assert best(*(run(f"x-{n}", n, q, usd=c) for n, q, c in worse))["held"] is None


TIE = [("old", 0.5, 5.0), ("new", 0.95, 1.0), ("mid", 0.90, 1.0), ("low", 0.5, 5.0)]


def test_with_no_base_a_tie_goes_by_the_order_of_the_experiment():
    tie = [run(f"x-{n}", n, q, usd=c) for n, q, c in TIE]
    assert best(*tie)["held"] is False and best(*tie, claimed="new")["held"] is True


@pytest.mark.parametrize("claimed, held", [("new", True), ("twin", True), ("mid", False)])
def test_those_that_are_one_have_the_place_of_the_first_of_them(claimed, held):
    tie = [run(f"x-{n}", n, q, usd=c) for n, q, c in TIE if n != "new"]
    one = best(*tie, run("x-twin", "twin", 0.95, usd=1.0), claimed=claimed, arms={**FOUR, "twin": "v5"},
               pooled=("new", "twin"))
    assert one["held"] is held and len(one["later"]) == 3


def test_one_candidate_alone_is_held_to_the_cap():
    arms, pooled = {"new": "v2", "twin": "v2"}, ("new", "twin")
    dear, cheap = ([run("a1", "new", 0.9, usd=c), run("a2", "twin", 0.9, usd=c)] for c in (4.0, 1.5))
    for claimed in pooled:
        assert best(*dear, claimed=claimed, goal=CAP, arms=arms, pooled=pooled)["held"] is False
        assert best(*cheap, claimed=claimed, goal=CAP, arms=arms, pooled=pooled)["held"] is True
    one = best(run("a1", "new", 0.9, usd=4.0), run("a2", "twin", 0.9), claimed="new", goal=CAP, arms=arms, pooled=pooled)
    assert one["held"] is None and "no dollars" in one["why"]
    one = best(claimed="new", goal=CAP, arms=arms, pooled=pooled)
    assert one["held"] is None and "no later run" in one["why"]


def test_one_over_the_cap_is_not_the_best_whatever_is_unknown_of_the_others():
    others = [run("l1", "low", 0.5, usd=1.0), run("o1", "old", 0.4, usd=1.0)]
    one = best(run("m1", "mid", 0.6, usd=4.0), run("n1", "new", 0.9), *others, goal=CAP)
    assert (one["held"], one["why"]) == (False, None)
    rival = next(c for c in one["later"] if c["versus"] == "new")
    assert (rival["cost_usd"], rival["versus_cost_usd"]) == (4.0, None)  # the rival's dollars stay unknown
    assert best(run("m1", "mid", 0.6, usd=4.0), goal=CAP)["held"] is False  # no rival has a later run
    one = best(run("m1", "mid", 0.6, usd=1.5), run("n1", "new", 0.9), *others, goal=CAP)
    assert one["held"] is None and "no dollars" in one["why"]
    one = best(run("m1", "mid", 0.95), run("n1", "new", 0.9, usd=1.0), *others, goal=CAP)
    assert one["held"] is None and "no dollars" in one["why"] and one["later"][0]["cost_usd"] is None
    one = best(run("m1", "mid", 0.6, usd=1.5), goal=CAP)
    assert one["held"] is None and "no later run of every candidate" in one["why"]


@pytest.mark.parametrize("base", [(), (run("b1", "old", 0.1),), (run("b1", "old", 0.1, "t2", usd=1.0),)])
def test_one_over_the_cap_does_not_meet_the_goal_whatever_is_unknown_of_the_base(base):
    app, answer = played(testing.a_truth(), Plan(goal=CAP, budget={"runs": 120}))
    assert answer["stop"]["verdict"] == "adopt"
    line = decide(app, "adopt", answer)
    put(app, run("a1", "new", 0.9, usd=4.0), *base)
    assert (entry(app, line)["held"], entry(app, line)["why"]) == (False, None)


def test_the_cap_does_not_decide_a_kept_base():
    truth = builders.with_arm(testing.a_truth(), "new", quality=0.2)
    app, answer = played(truth, Plan(goal=CAP, budget={"runs": 120}))
    assert answer["stop"]["verdict"] == "keep"
    line = decide(app, "keep", answer)
    put(app, run("b1", "old", 0.6, usd=4.0), run("a1", "new", 0.3, usd=1.0))
    assert entry(app, line)["held"] is True


def test_with_no_base_an_unknown_cost_that_decides_it_leaves_it_unknown():
    some = [run(f"x-{n}", n, q, usd=c) for n, q, c in RULE if n != "mid"]
    one = best(*some, run("x-mid", "mid", 0.82))
    assert one["held"] is None and "no dollars" in one["why"]
    one = best(*(run(f"x-{n}", n, q, usd=c) for n, q, c in RULE if n != "old"), run("x-old", "old", 0.5))
    assert (one["held"], one["why"]) == (True, None)  # one that is far off is not the best at any price


# The candidates of the claim.


def kept(candidates=("old", "new", "third"), **pooling):
    """What a verdict `keep` said when there were only those candidates, and `pooling` was their map, beside later
    runs."""
    truth = builders.with_arm(testing.a_truth(), "third", quality=0.2, parts={"prompt": "v3"})
    app, answer = played(builders.with_arm(truth, "new", quality=0.2), Plan(budget={"runs": 200}))
    assert answer["stop"]["verdict"] == "keep"
    for name in set(answer["rests_on"]["candidates"]) - set(candidates):
        del answer["rests_on"]["candidates"][name]
    for name, names in pooling.items():
        answer["rests_on"]["candidates"][name]["pooled_with"] = names
    answer = answers.seal({k: v for k, v in answer.items() if k != "id"})
    return app, decide(app, "keep", answer)


def test_a_rival_with_no_later_run_leaves_a_keep_unknown():
    app, line = kept()
    put(app, run("b1", "old", 0.6), run("a1", "new", 0.3))
    one = entry(app, line)
    assert one["held"] is None and "no later run" in one["why"] and [c["candidate"] for c in one["later"]] == ["new"]
    put(app, run("c1", "third", 0.3))
    assert entry(app, line)["held"] is True


def test_a_rival_that_meets_the_goal_disproves_a_keep_though_another_has_no_run():
    app, line = kept()
    put(app, run("b1", "old", 0.6), run("a1", "new", 0.9))
    assert entry(app, line)["held"] is False


def test_a_keep_is_about_the_candidates_of_its_answer():
    app, line = kept(("old", "new"))
    put(app, run("b1", "old", 0.6), run("a1", "new", 0.3))
    assert entry(app, line)["held"] is True
    put(app, run("c1", "third", 0.95))  # it was not a candidate when the base was kept
    one = entry(app, line)
    assert one["held"] is True and [c["candidate"] for c in one["later"]] == ["new"]
    seen = pipeline.look(app, "exp-1")
    then = replace(seen.experiment, candidates=seen.experiment.candidates[:2])
    assert then.names == ("old", "new") and one["now"] == goals.sure_none(seen.engine, then)


def test_one_that_joins_later_does_not_change_what_was_kept():
    truth = builders.with_arm(testing.a_truth(), "new", quality=0.2)
    app, answer = played(truth, Plan(budget={"runs": 200}))
    assert answer["stop"]["verdict"] == "keep"
    line = decide(app, "keep", answer)
    put(app, run("b1", "old", 0.5), run("a1", "new", 0.4))
    assert entry(app, line)["held"] is True
    join = {"schema": "loopmath.log/0.1", "kind": "experiment", "event": "candidate", "id": "join-1",
            "experiment": "exp-1", "candidate": {"name": "third", "parts": {"prompt": "v3"}}, "at": AFTER}
    put(app, [join], run("c1", "third", 0.9))
    one = entry(app, line)
    assert one["held"] is True and [c["candidate"] for c in one["later"]] == ["new"]
    put(app, *(run(f"c-{t}-{i}", "third", 0.99, t) for t in ("t1", "t2", "t3") for i in range(4)))
    seen = pipeline.look(app, "exp-1")
    assert goals.sure_none(seen.engine, seen.experiment) < 0.5 < entry(app, line)["now"]


class Pools(fakes.FakeDesigner):
    """A designer that gives `twin` the key of `new`."""

    def design(self, experiment, observed):
        plain = super().design(experiment, observed)
        keys = {n: "new" if n == "twin" else k for n, k in plain.keys.items()}
        return replace(plain, keys=keys, listed=tuple(n for n in plain.listed if n != "twin"))


def pooled(claimed=None, **answer_change):
    truth = builders.with_arm(testing.a_truth(), "twin", quality=0.7, parts={"prompt": "v2"})
    app, answer = played(truth, Plan(budget={"runs": 60}), designer=Pools)
    assert answer["stop"]["verdict"] == "adopt" and answer["stop"]["candidate"] in ("new", "twin")
    assert answer["rests_on"]["candidates"]["new"]["pooled_with"] == ["twin"]
    for name, change in answer_change.items():
        answer["rests_on"]["candidates"][name]["pooled_with"] = change
    answer["stop"]["candidate"] = claimed or answer["stop"]["candidate"]
    answer = answers.seal({k: v for k, v in answer.items() if k != "id"})
    return app, decide(app, "adopt", answer)


def test_names_pooled_in_the_answer_are_one_candidate():
    app, line = pooled()
    put(app, run("a1", "new", 0.70), run("a2", "twin", 0.0), run("b1", "old", 0.50))
    one = entry(app, line)
    later, = one["later"]
    assert (later["quality"], later["runs"], later["tasks"]) == (pytest.approx(0.35), 2, 1)
    assert later["meets"] is False and one["held"] is False


def test_the_candidate_of_the_claim_gives_its_name_to_those_that_are_one_with_it():
    app, line = pooled(claimed="twin")
    put(app, run("a1", "new", 0.70), run("a2", "twin", 0.0), run("b1", "old", 0.50))
    later, = entry(app, line)["later"]
    assert (later["candidate"], later["versus"], later["runs"]) == ("twin", "old", 2)


def test_an_answer_with_no_pooling_map_is_grouped_by_the_parts_of_its_candidates():
    app, line = pooled(new=None, twin=None)
    put(app, run("a1", "new", 0.70), run("a2", "twin", 0.0), run("b1", "old", 0.50))
    one = entry(app, line)
    assert one["held"] is False and one["later"][0]["quality"] == pytest.approx(0.35)


def test_names_that_were_not_pooled_stay_apart():
    app, line = pooled(new=[], twin=[])
    put(app, run("a1", "new", 0.70), run("a2", "twin", 0.0), run("b1", "old", 0.50))
    assert entry(app, line)["later"][0]["quality"] == pytest.approx(0.70)


def test_a_name_that_joins_later_and_is_one_with_a_candidate_is_that_candidate():
    app, answer = played(designer=Pools)
    line = decide(app, "adopt", answer)
    join = {"schema": "loopmath.log/0.1", "kind": "experiment", "event": "candidate", "id": "join-1",
            "experiment": "exp-1", "candidate": {"name": "twin", "parts": {"prompt": "v2"}}, "at": AFTER}
    put(app, [join], run("a1", "new", 0.70), run("a2", "twin", 0.0), run("b1", "old", 0.50))
    later, = entry(app, line)["later"]
    assert (later["candidate"], later["quality"], later["runs"]) == ("new", pytest.approx(0.35), 2)


def test_a_claim_on_one_that_is_one_with_the_base_says_nothing():
    app, line = pooled(claimed="new", old=["new"], new=["old"], twin=[])
    put(app, run("a1", "new", 0.9), run("b1", "old", 0.1), run("a2", "twin", 0.2))
    one = entry(app, line)
    assert (one["later"], one["held"]) == ([], None) and "no later run" in one["why"]


def test_a_twin_of_the_base_is_the_base():
    """It is no other candidate, so it is no rival that meets the goal."""
    app, line = kept(("old", "new", "third"), old=["third"], third=["old"])
    put(app, run("b1", "old", 0.6), run("c1", "third", 0.8), run("a1", "new", 0.3))
    one = entry(app, line)
    later, = one["later"]
    assert (later["candidate"], later["versus"], later["versus_runs"]) == ("new", "old", 2) and one["held"] is True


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


def test_a_search_task_cannot_disprove_a_claim_about_held_back_tasks():
    app, answer = played(testing.a_truth(), Plan(budget={"runs": 200}, held_back=("t3",)))
    assert "held back tasks" in answer["stop"]["checked"]
    line = decide(app, "adopt", answer)
    put(app, run("a1", "new", 0.2), run("b1", "old", 0.8))
    one = entry(app, line)
    later, = one["later"]
    assert later["on"] == "search tasks" and later["quality"] == pytest.approx(0.2) and later["meets"] is False
    assert one["held"] is None and "held back" in one["why"]
    held = view(app)["summary"]
    assert (held["did_not_hold"], held["not_known"]) == (0, 1)
    assert "on 1 of the search tasks" in more(pipeline.describe_answer(app, "exp-1"))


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


def make(line, *values, usd=2.0, at=AFTER, **other):
    """The rows of a take's runs, with a reading for each value that is given. `other`: what a row has in place of what
    was taken, such as its arm."""
    out = []
    for held, value in zip(line["runs"], values):
        row = {"arm": held["arm"], "task": held["task_id"], "pair": held["pair"], **other}
        out.append(run(held["id"], row["arm"], value, row["task"], usd, at, pair=row["pair"],
                       chosen=held.get("chosen")))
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


def test_only_runs_after_the_take_are_made():
    app, _ = played()
    line = taken(app, *KEYS)
    put(app, *make(line, 0.7, 0.4, usd=3.5, at=BEFORE))
    one = entry(app, line)
    assert (one["later"]["made"], one["later"]["usd"], one["later"]["compared"]) == (0, None, 0)
    app, _ = played()
    line = taken(app, *KEYS)
    put(app, make(line, 0.7, at=WHEN)[0], make(line, 0.7, 0.4)[1])
    one = entry(app, line)
    assert (one["later"]["made"], one["later"]["unknown_usd"], one["later"]["compared"]) == (1, 1, 1)
    assert one["later"]["quality"] == pytest.approx(0.4)


@pytest.mark.parametrize("other", [{"arm": "old"}, {"task": "t2"}, {"pair": "t1#91"}, {"pair": None}])
def test_a_row_that_is_not_the_run_that_was_taken_is_not_read(other):
    app, _ = played()
    line = taken(app, KEYS[0])
    if other.get("pair", 0) is None:
        rows = [testing.a_row(line["runs"][0]["id"], experiment="exp-1", arm="new", task_id="t1", ended_at=AFTER,
                              cost={"usd": 5.0})]
    else:
        rows = make(line, 0.9, usd=5.0, **other)[0]
    put(app, rows)
    one = entry(app, line)
    assert (one["later"]["made"], one["later"]["usd"], one["later"]["compared"]) == (0, None, 0)
    assert "none of its runs" in one["why"]


def test_a_row_of_a_held_back_task_with_the_id_of_a_taken_run_shows_no_numbers():
    app, _ = played(testing.a_truth(), Plan(budget={"runs": 200}, held_back=("t3",)))
    line = taken(app, KEYS[0])
    put(app, make(line, 0.9, usd=43.21, task="t3")[0])
    one, text = entry(app, line), more(pipeline.describe_answer(app, "exp-1"))
    assert one["later"]["usd"] is None and "43.21" not in text and "43.21" not in json.dumps(view(app))


def test_the_prediction_is_the_one_in_the_stored_answer():
    """A take line needs no more than which run it is."""
    app, _ = played()
    full = taken(app, *KEYS)
    bare = {**full, "runs": [{m: r[m] for m in ("id", "task_id", "arm", "pair")} for r in full["runs"]],
            "id": "bare-1", "answer": full["answer"]}
    assert app.log.append([bare]).ok
    put(app, *make(bare, 0.7, 0.4))
    one = entry(app, bare)
    assert one["said"]["predicted"] == pytest.approx(0.62) and one["later"]["predicted"] == pytest.approx(0.62)
    assert one["later"]["compared"] == 2


def test_a_take_of_some_runs_of_an_answer_has_no_price_of_its_own():
    app, _ = played()
    full = taken(app, *KEYS)
    some = {**full, "id": "some-1", "runs": full["runs"][:1]}
    other = {**full, "id": "some-2", "runs": [full["runs"][0], {**full["runs"][1], "id": "run_else", "pair": "t1#95"}]}
    put(app, [some], [other])
    assert entry(app, full)["said"]["price_usd"] == full["answer"]["price_usd"]["usd"] is not None
    assert [entry(app, x)["said"]["price_usd"] for x in (some, other)] == [None, None]
    assert entry(app, some)["said"]["predicted"] == pytest.approx(0.62)


# The judges.


class Corrects(fakes.FakeScorer):
    """A scorer that takes 0.2 off the readings of the judge `j2`."""

    def score(self, given):
        shifted = [{**r, "value": r["value"] - (0.2 if r["judge"] == "j2" else 0.0)} for r in given.readings]
        return super().score(replace(given, readings=tuple(shifted)))


TWO = {"j1": builders.Reader(noise=0.05), "j2": builders.Reader(noise=0.05, bias=0.2)}


def judged(*later, judges=TWO):
    app, answer = played(builders.with_arm(testing.a_truth(judges=judges), "new", quality=0.75), scorer=Corrects)
    line = decide(app, "adopt", answer)
    put(app, *later)
    return app, line


def read(ident, arm, value, judge, task="t1"):
    """A run and one reading of it."""
    row = testing.a_row(ident, experiment="exp-1", arm=arm, task_id=task, ended_at=AFTER)
    return [row, testing.a_score(f"s-{ident}", ident, value=value, judge=judge, at=AFTER)]


def test_a_run_has_the_quality_the_scorer_gave_it():
    """The readings alone say the candidate is better. Corrected by the scorer, as the belief has them, they do not."""
    app, line = judged(read("a1", "new", 0.64, "j2"), read("b1", "old", 0.55, "j1"))
    one = entry(app, line)
    later, = one["later"]
    assert (later["quality"], later["versus_quality"]) == (pytest.approx(0.44), pytest.approx(0.55))
    assert (later["meets"], one["held"]) == (False, False)
    rows = {r.run: r.quality for r in pipeline.look(app, "exp-1").state.rows}
    assert (later["quality"], later["versus_quality"]) == (rows["a1"], rows["b1"])


def test_a_run_of_several_judges_has_one_quality():
    app, line = judged([*read("a1", "new", 0.9, "j1"), testing.a_score("s-2", "a1", value=0.9, judge="j2", at=AFTER)],
                       read("b1", "old", 0.5, "j1"))
    assert entry(app, line)["later"][0]["quality"] == pytest.approx(0.8)


def test_a_take_has_the_quality_the_scorer_gave_its_runs():
    app, _ = played(testing.a_truth(judges=TWO), scorer=Corrects)
    line = taken(app, *KEYS)
    rows = make(line, 0.7, 0.4)
    rows[0].append(testing.a_score("again", rows[0][0]["id"], value=0.3, judge="j2", at=AFTER))
    put(app, *rows)
    later = entry(app, line)["later"]
    assert (later["quality"], later["compared"]) == (pytest.approx(0.4), 2)


def test_a_state_that_nothing_scored_shows_no_quality():
    app, answer = played()
    verdict, take = decide(app, "adopt", answer), taken(app, *KEYS)
    put(app, run("a1", "new", 0.9), run("b1", "old", 0.1), *make(take, 0.7, 0.4))
    seen = pipeline.look(app, "exp-1")
    seen.state.rows = None
    report = app.describer.describe(seen.experiment, seen.engine, seen.state)
    entries = {entry["decision"]: entry for entry in report["numbers"]["was_right"]["decisions"]}
    one, two = entries[verdict["id"]], entries[take["id"]]  # both lines are of one instant: their order is by id
    assert (one["held"], one["later"]) == (None, []) and "nothing scored" in one["why"]
    assert (two["later"]["quality"], two["later"]["compared"], two["later"]["usd"]) == (None, 0, 4.0)
    assert "nothing scored" in two["why"] and "nothing scored" in report["numbers"]["second_look"]["why"]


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
    assert one["said"] == alone["said"] and alone["held"] is True and held["decisions"][0]["why"]
    # The pipeline passes the scored rows of each experiment (contracts, 7aa3f95), so the report on everything reads
    # the later runs as the report on the experiment does. Only today's chance is not there: no belief is made.
    assert {**one, "now": None} == {**alone, "now": None} and one["held"] is True
    assert held["summary"]["held"] == 1


def whole(app, rows):
    """The same view in the report on everything. With `rows` the states have the rows that a look at each experiment
    gives, as they will have once the pipeline passes them."""
    looks = {e.id: pipeline.look(app, e.id).state.rows for e in app.store.experiments()}
    seen = st.overview(app.store)
    for ident in looks if rows else ():
        seen.states[ident].rows = looks[ident]
    report = app.describer.describe(None, None, seen)
    assert not answers.describe_problems(report)
    return report["numbers"]["was_right"]


def joined(named):
    """A log with a decision, and later runs under a name that joined then and is one with a candidate."""
    app, answer = played(designer=Pools)
    decide(app, "adopt", answer)
    join = {"schema": "loopmath.log/0.1", "kind": "experiment", "event": "candidate", "id": "join-1",
            "experiment": "exp-1", "candidate": {"name": "twin", "parts": {"prompt": "v2"}}, "at": AFTER}
    put(app, [join], run("b1", "old", 0.50), *(run(f"a-{n}", n, q) for n, q in named))
    return app


def log_of(made, *runs):
    app, line = made
    put(app, *runs)
    return app


def with_takes():
    app, answer = played()
    decide(app, "adopt", answer)
    line = taken(app, *KEYS)
    put(app, *BETTER, *make(line, 0.7, 0.4))
    return app


LOGS = {
    "held": lambda: log_of((lambda a: (a[0], decide(a[0], "adopt", a[1])))(played()), *BETTER),
    "not held": lambda: log_of((lambda a: (a[0], decide(a[0], "adopt", a[1])))(played()), *WORSE),
    "a name that joined": lambda: joined([("new", 0.70), ("twin", 0.0)]),
    "only the name that joined": lambda: joined([("twin", 0.0)]),
    "keep": lambda: log_of(kept(), run("b1", "old", 0.6), run("a1", "new", 0.3), run("c1", "third", 0.2)),
    "pooled": lambda: log_of(pooled(), run("a1", "new", 0.70), run("a2", "twin", 0.0), run("b1", "old", 0.50)),
    "takes": with_takes,
}


HELD = {"held": True, "not held": False, "a name that joined": False, "keep": True, "pooled": False}


@pytest.mark.parametrize("log", LOGS)
def test_the_report_on_everything_never_disagrees(log):
    app = LOGS[log]()
    named = {e["decision"]: e for e in view(app)["decisions"]}
    none, given = (whole(app, rows)["decisions"] for rows in (False, True))
    assert len(none) == len(given) == len(named)
    for one in view(app, None)["decisions"]:  # what the command says: the same, or that it is unknown
        assert one["held"] in (None, named[one["decision"]]["held"]) and (one["held"] is not None or one["why"]
                                                                          or one["did"] == "take")
    for one in none:
        if one["did"] in ("adopt", "keep"):
            assert one["held"] is None and "nothing scored" in one["why"]
    for one in given:
        alone = named[one["decision"]]
        assert {k: v for k, v in one.items() if k != "now"} == {k: v for k, v in alone.items() if k != "now"}
    assert HELD.get(log, named[given[0]["decision"]]["held"]) is named[given[0]["decision"]]["held"]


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
