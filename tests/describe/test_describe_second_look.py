"""The second look at a leader among many: a cross check by today's winner model, and never a verdict."""

import math
import random
from dataclasses import replace

import numpy as np
import pytest

from loopmath.app import INTERFACES, build
from loopmath.contracts import answers, builders, fakes, goals, pipeline, render, testing
from loopmath.contracts.builders import Arm, Plan, Truth
from loopmath.describe import FullDescriber
from loopmath.describe.text import more
from loopmath.gate.winner import search_from_runs
from loopmath.gate.winner_model import Data, fit

TASKS = ("t1", "t2", "t3", "t4")
NOTHING = {"shrunk": None, "belief": None, "raw": None, "candidate": None}


def many(count, extra=0.0):
    """A base and some candidates that are no better than it, but for what the last one gains."""
    arms = {"old": Arm(0.5, 1.0, {"m": "old"}, base=True)}
    arms |= {f"c{i:02}": Arm(0.5 + (extra if i == count - 1 else 0), 1.0, {"m": f"v{i}"}) for i in range(count)}
    return Truth(arms, dict.fromkeys(TASKS, 0.0), run_sd=0.15)


def seen_by(truth, plan, seed=1, extra=(), skip=(), **use):
    """What is known of an experiment, and its report."""
    app = build({**dict.fromkeys(INTERFACES, "fake"), "describer": FullDescriber, **use})
    built = builders.build_log(truth, plan, seed)
    assert built.put(app.log).ok and app.log.append(list(extra)).ok
    report = pipeline.describe_answer(app, plan.id)
    assert not answers.describe_problems(report)
    return pipeline.look(app, plan.id), report


def look_of(truth, plan=Plan(blocks=3), **more_args):
    return seen_by(truth, plan, **more_args)[1]["numbers"]["second_look"]


def rows_of(seen):
    """The runs of a report as the rows today's command reads: one reading each."""
    value = {s["run"]: s["value"] for s in seen.state.used}
    return [{"schema": "loopmath.harness-runs/0.1", "task_id": r.task, "arm": r.arm,
             "outcome": {"scores": {"judge": value[r.id]}}, "cost": {"usd": 1.0}} for r in seen.state.runs.values()]


def test_it_is_the_gain_that_todays_command_gives_on_the_same_runs():
    seen, report = seen_by(many(8), Plan(blocks=3))
    held = report["numbers"]["second_look"]
    search = search_from_runs(rows_of(seen), parent="arm:old", rule="score:judge")
    ids = [c.id for c in search.candidates]
    none, s_p = np.array([]), search.parent.se
    found = fit(Data(y_p=search.parent.score, s_p=s_p, y=np.array([c.score for c in search.candidates]),
                     s=np.array([c.se for c in search.candidates]), w=ids.index(held["candidate"]), bound=none, count=none,
                     s_c=none), scale="fraction", view="sparse")
    lo, hi = found.quantiles([0.05, 0.95])
    assert held["shrunk"]["mean"] == pytest.approx(found.mean, abs=1e-9)
    assert (held["shrunk"]["lo"], held["shrunk"]["hi"]) == (pytest.approx(lo, abs=1e-9), pytest.approx(hi, abs=1e-9))
    lead = next(c.score for c in search.candidates if c.id == held["candidate"]) - search.parent.score
    assert held["raw"] == pytest.approx(lead, abs=1e-12)
    assert (held["base"], held["candidates"], held["few"], held["why"]) == ("old", 8, False, None)


def test_the_belief_beside_it_is_the_one_of_the_report():
    seen, report = seen_by(many(8), Plan(blocks=3))
    held = report["numbers"]["second_look"]
    name, sure = goals.leader(seen.engine, seen.experiment)
    assert held["candidate"] == name
    mean, cov = seen.engine.normal([seen.engine.design.keys[n] for n in ("old", name)])
    sd = math.sqrt(cov[0][0] + cov[1][1] - 2 * cov[0][1])
    assert held["belief"]["mean"] == pytest.approx(mean[1] - mean[0])
    assert held["belief"]["hi"] - held["belief"]["lo"] == pytest.approx(2 * 1.6448536269514722 * sd)


def test_the_lead_of_the_best_of_many_equals_is_shrunk():
    for seed in range(3):
        held = look_of(many(20), seed=seed)
        assert 0 < held["raw"] and held["shrunk"]["mean"] < 0.6 * held["raw"]
        assert held["shrunk"]["lo"] < held["shrunk"]["mean"] < held["shrunk"]["hi"]


def test_a_lead_that_is_real_is_kept():
    held = look_of(many(20, extra=0.4), Plan(blocks=4))
    assert held["candidate"] == "c19" and held["shrunk"]["lo"] > 0.2


def test_it_is_marked_as_a_cross_check_and_moves_no_verdict():
    truth, plan = many(8), Plan(blocks=3)
    seen, report = seen_by(truth, plan)
    held = report["numbers"]["second_look"]
    assert held["cross_check"] is True and held["note"] == "a cross check, never a verdict"
    assert set(held) == {"cross_check", "note", "candidate", "base", "candidates", "few", "raw", "belief", "shrunk", "why"}
    for c in report["candidates"]:
        assert c["sure"] == (None if c["name"] == "old" else goals.sure(seen.engine, seen.experiment, c["name"]))
    assert held["note"] in more(report) and "verdict" not in render(report)


@pytest.mark.parametrize("count,few", [(2, True), (3, True), (4, False)])
def test_with_few_candidates_it_says_what_it_rests_on(count, few):
    _, report = seen_by(many(count), Plan(blocks=3))
    held = report["numbers"]["second_look"]
    assert held["few"] is few and (held["shrunk"] is not None)
    assert ("rests on the model's own prior" in more(report)) is few


def test_one_candidate_was_not_picked_from_many():
    _, report = seen_by(many(1), Plan(blocks=3))
    held = report["numbers"]["second_look"]
    assert NOTHING.items() <= held.items() and held["candidates"] == 1 and "it takes 2 candidates" in held["why"]
    assert "second look" not in more(report)


def test_with_no_base_there_is_nothing_to_gain_on():
    held = look_of(builders.with_arm(many(6), "old", base=False))
    assert NOTHING.items() <= held.items() and "no base" in held["why"]


def test_with_no_runs_it_says_nothing():
    app = build({**dict.fromkeys(INTERFACES, "fake"), "describer": FullDescriber})
    testing.define(app, many(6), Plan())
    held = pipeline.describe_answer(app, "exp-1")["numbers"]["second_look"]
    assert NOTHING.items() <= held.items() and held["candidates"] == 0


def test_with_one_run_of_each_on_a_task_the_spread_is_not_known():
    _, report = seen_by(many(6), Plan(blocks=1))
    held = report["numbers"]["second_look"]
    assert held["shrunk"] is None and held["raw"] is not None and "no candidate has two runs on one task" in held["why"]
    assert "shrunk    unknown: no candidate has two runs on one task" in more(report)


def test_runs_that_do_not_differ_have_no_noise_to_shrink_for():
    truth = many(6, extra=0.1)
    held = look_of(Truth(truth.arms, truth.tasks, {"j1": builders.Reader()}, run_sd=0.0))
    assert held["shrunk"] is None and held["raw"] is not None and "do not differ" in held["why"]


def two_of(arm, task, *values, prefix="x"):
    out = []
    for i, value in enumerate(values):
        ident = f"{prefix}-{arm}-{task}-{i}"
        out += [testing.a_row(ident, experiment="exp-1", arm=arm, task_id=task, cost={"usd": 1.0}),
                testing.a_score(f"s-{ident}", ident, value=value)]
    return out


def hand(*lines, names=6, judges=None, scorer="fake"):
    """The look at an experiment whose runs are given by hand."""
    app = build({**dict.fromkeys(INTERFACES, "fake"), "describer": FullDescriber, "scorer": scorer})
    truth = many(names) if judges is None else replace(many(names), judges=judges)
    testing.define(app, truth, Plan())
    assert app.log.append([x for some in lines for x in some]).ok
    report = pipeline.describe_answer(app, "exp-1")
    assert not answers.describe_problems(report)
    return report["numbers"]["second_look"]


BASE = [two_of("old", t, v, v + 0.1) for t, v in (("t1", 0.2), ("t2", 0.8))]
OTHERS = [two_of(f"c{i:02}", t, v, v + 0.1) for i in range(1, 4) for t, v in (("t1", 0.15), ("t2", 0.75))]


FIRST = [two_of("c00", t, v, v + 0.1) for t, v in (("t1", 0.3), ("t2", 0.9))]


@pytest.mark.parametrize("some", [FIRST[:1], FIRST[1:], [*FIRST, two_of("c04", "t3", 0.1, 0.2)],
                                  [*FIRST, two_of("old", "t3", 0.1, 0.2)]])
def test_candidates_that_ran_different_tasks_have_no_second_look(some):
    """The carried `search_from_runs` refuses such runs, so there is no number to give."""
    held = hand(*BASE, *OTHERS, *some)
    assert NOTHING.items() <= held.items() and "different tasks" in held["why"]


def test_candidates_that_ran_the_same_tasks_are_compared():
    held = hand(*BASE, *OTHERS, *FIRST)
    assert (held["candidate"], held["candidates"], held["why"]) == ("c00", 4, None)
    assert held["raw"] == pytest.approx(0.1) and held["shrunk"]["mean"] < held["raw"]


class Corrects(fakes.FakeScorer):
    """A scorer that takes 0.2 off the readings of the judge `j2`."""

    def score(self, given):
        shifted = [{**r, "value": r["value"] - (0.2 if r["judge"] == "j2" else 0.0)} for r in given.readings]
        return super().score(replace(given, readings=tuple(shifted)))


def test_the_scores_are_the_qualities_the_scorer_gave():
    extra = [testing.a_score("extra", "x-old-t1-0", value=0.2, judge="j2")]
    two = {"j1": builders.Reader(), "j2": builders.Reader()}
    held, plain = (hand(*BASE, *OTHERS, *FIRST, extra, judges=two, scorer=s) for s in (Corrects, "fake"))
    assert held["raw"] - plain["raw"] == pytest.approx(0.2 / 2 / 4)  # one of two readings, of one run in four


def test_when_the_leader_has_no_score_of_its_own_nothing_is_shrunk():
    worse = [two_of(f"c{i:02}", t, 0.0, 0.1) for i in range(1, 4) for t in ("t1", "t2")]
    held = hand(*BASE, *worse)
    assert held["candidate"] in ("c00", "c04", "c05") and held["raw"] is None and "no score of its own" in held["why"]


def test_a_run_of_an_arm_that_is_not_listed_is_not_among_the_many():
    plain, extra = hand(*BASE, *OTHERS), hand(*BASE, *OTHERS, two_of("stray", "t1", 0.9, 1.0))
    assert plain["candidates"] == extra["candidates"] == 3


def test_no_run_on_a_held_back_task_is_read():
    plan, extra = Plan(blocks=3, held_back=("t4",)), two_of("c00", "t4", 1.0, 1.0, prefix="h")
    truth = many(6)
    _, report = seen_by(truth, plan)
    _, again = seen_by(truth, plan, extra=extra)
    one, two = (r["numbers"]["second_look"] for r in (report, again))
    assert (one["raw"], one["shrunk"]) == (two["raw"], two["shrunk"])


def test_under_cost_per_accepted_a_run_counts_as_accepted_or_not():
    plan = Plan(blocks=3, goal={"kind": "cost_per_accepted", "accept_at": 0.5})
    seen, report = seen_by(many(8, extra=0.3), plan)
    held = report["numbers"]["second_look"]
    value = {s["run"]: s["value"] for s in seen.state.used}
    share = {n: np.mean([value[r.id] >= 0.5 for r in seen.state.runs.values() if r.arm == n])
             for n in ("old", held["candidate"])}
    assert held["raw"] == pytest.approx(share[held["candidate"]] - share["old"])


@pytest.mark.parametrize("seed", range(6))
def test_no_log_makes_it_fail(seed):
    """Odd logs: candidates with few runs, equal scores, and scores at the ends of the scale."""
    rng = random.Random(seed)
    lines, n = [], rng.randint(2, 12)
    for i, arm in enumerate(["old", *(f"c{k:02}" for k in range(n))]):
        for task in TASKS:
            for rep in range(rng.choice((0, 1, 1, 2, 3))):
                value = rng.choice((0.0, 1.0, 0.5, rng.random()))
                ident = f"z-{i}-{task}-{rep}"
                lines.append([testing.a_row(ident, experiment="exp-1", arm=arm, task_id=task),
                              testing.a_score(f"s-{ident}", ident, value=value)])
    held = hand(*lines, names=12)
    assert (held["shrunk"] is None) == (held["why"] is not None)
    if held["shrunk"] is not None:
        assert all(math.isfinite(x) for x in held["shrunk"].values())
