"""The frontier view of `describe`: the best candidate under each cost, with today's masks."""

from dataclasses import replace

import numpy as np
import pytest

from loopmath.app import INTERFACES, build
from loopmath.contracts import answers, builders, fakes, goals, pipeline, render, testing
from loopmath.contracts.builders import Arm, Plan, Truth
from loopmath.describe import FullDescriber
from loopmath.describe.text import more
from loopmath.frontier.pareto import frontier_mask, frontier_mask_batch

ARMS = {"old": Arm(0.5, 1.0, {"m": "a"}, base=True), "cheap": Arm(0.35, 0.2, {"m": "b"}),
        "mid": Arm(0.6, 0.6, {"m": "c"}), "best": Arm(0.8, 3.0, {"m": "d"}), "waste": Arm(0.55, 4.0, {"m": "e"}),
        "free": Arm(0.2, 0.0, {"m": "f"}), "unpriced": Arm(0.9, None, {"m": "g"})}
TASKS = {f"t{i}": 0.02 * (i - 3) for i in range(1, 6)}


def seen_by(truth=Truth(ARMS, TASKS), plan=Plan(blocks=3), extra=(), **use):
    app = build({**dict.fromkeys(INTERFACES, "fake"), "describer": FullDescriber, **use})
    assert builders.build_log(truth, plan, 1).put(app.log).ok
    assert app.log.append(list(extra)).ok
    report = pipeline.describe_answer(app, plan.id)
    assert not answers.describe_problems(report)
    return pipeline.look(app, plan.id), report


def view_of(*args, **more_args):
    return seen_by(*args, **more_args)[1]["numbers"]["frontier"]


def test_it_equals_pareto_on_planted_data():
    seen, report = seen_by()
    points = report["numbers"]["frontier"]["points"]
    cost, quality = ([p[m] for p in points] for m in ("cost_usd", "quality"))
    assert cost == sorted(cost) and [p["on_frontier"] for p in points] == frontier_mask(cost, quality).tolist()
    by_hand = [not any(c <= p["cost_usd"] and q >= p["quality"] and (c, q) != (p["cost_usd"], p["quality"])
                       for c, q in zip(cost, quality)) for p in points]
    assert [p["on_frontier"] for p in points] == by_hand
    assert [p["names"] for p in points if p["on_frontier"]] == [["free"], ["cheap"], ["mid"], ["best"]]
    assert {p["names"][0] for p in points if not p["on_frontier"]} == {"old", "waste"}
    keys = [goals.key_of(seen.engine, p["names"][0]) for p in points]
    q, c = seen.engine.draws(keys, goals.DRAWS, np.random.default_rng(goals.SEED))
    assert [p["p_frontier"] for p in points] == frontier_mask_batch(c, q).mean(axis=0).tolist()
    assert all(0 <= p["p_frontier"] <= 1 for p in points) and points[0]["p_frontier"] == 1.0


def test_its_numbers_are_those_of_the_candidates():
    _, report = seen_by()
    held = {c["name"]: c for c in report["candidates"]}
    for point in report["numbers"]["frontier"]["points"]:
        one = held[point["names"][0]]
        assert (point["quality"], point["cost_usd"]) == (one["quality"]["mean"], one["cost_usd"]["mean"])


def test_a_candidate_whose_cost_is_unknown_is_on_no_frontier_and_is_not_0():
    _, report = seen_by()
    view = report["numbers"]["frontier"]
    assert view["no_cost"] == ["unpriced"] and not [p for p in view["points"] if "unpriced" in p["names"]]
    assert [p["names"] for p in view["points"] if p["cost_usd"] == 0] == [["free"]]
    alone = view_of(Truth({k: v for k, v in ARMS.items() if k != "unpriced"}, TASKS))
    assert [(p["names"], p["on_frontier"]) for p in alone["points"]] == \
        [(p["names"], p["on_frontier"]) for p in view["points"]]


def test_a_cost_hint_puts_nobody_on_the_frontier():
    view = view_of(Truth({**ARMS, "unpriced": Arm(0.9, None, {"m": "g"}, cost_hint_usd=0.1)}, TASKS))
    assert view["no_cost"] == ["unpriced"]


def test_with_no_cost_at_all_it_has_no_points():
    truth = Truth({"old": Arm(0.5, None, base=True), "new": Arm(0.7, None, {"m": "x"})}, TASKS)
    assert view_of(truth) == {"points": [], "no_cost": ["old", "new"]}


def test_with_no_runs_it_has_no_points():
    app = build({**dict.fromkeys(INTERFACES, "fake"), "describer": FullDescriber})
    testing.define(app, testing.a_truth(), Plan())
    assert pipeline.describe_answer(app, "exp-1")["numbers"]["frontier"] == {"points": [], "no_cost": ["old", "new"]}


class Pools(fakes.FakeDesigner):
    """A designer that gives `twin` the key of `mid`."""

    def design(self, experiment, observed):
        plain = super().design(experiment, observed)
        return replace(plain, keys={**plain.keys, "twin": "mid"}, listed=tuple(n for n in plain.listed if n != "twin"))


def test_names_that_share_a_key_are_one_point():
    _, report = seen_by(Truth({**ARMS, "twin": Arm(0.6, 0.6, {"m": "c"})}, TASKS), designer=Pools)
    names = [p["names"] for p in report["numbers"]["frontier"]["points"]]
    assert ["mid", "twin"] in names and len(names) == 6
    assert "from " in more(report) and "mid, twin" in more(report)


def test_an_arm_that_is_not_listed_is_not_in_it():
    rows = [testing.a_row("x-1", experiment="exp-1", arm="stray", cost={"usd": 0.01}), testing.a_score("x-s", "x-1", value=1.0)]
    plain, extra = view_of(), view_of(extra=rows)
    assert [p["names"] for p in plain["points"]] == [p["names"] for p in extra["points"]]
    assert "stray" not in extra["no_cost"]


class Searching(fakes.FakeEngine):
    """An engine that is asked about the search tasks alone, when it is asked for means and draws."""

    def q(self, keys, tasks=None):
        assert tasks is None
        return super().q(keys, tasks)

    def draws(self, keys, n, rng, tasks=None):
        assert tasks is None
        return super().draws(keys, n, rng, tasks)


def test_it_reads_no_held_back_task():
    view = view_of(plan=Plan(blocks=3, held_back=("t5",)), engine=Searching)
    assert view["points"]


@pytest.mark.parametrize("goal", [{"kind": "best_under_cost"}, {"kind": "best_under_cost", "cost_cap_usd": 0.7},
                                  {"kind": "cheapest_within_margin", "margin": 0.1}])
def test_it_is_the_same_under_every_goal(goal):
    assert view_of(plan=Plan(blocks=3, goal=goal)) == view_of()


def test_the_text_holds_every_point_and_says_which_are_best():
    _, report = seen_by()
    view, text = report["numbers"]["frontier"], more(report).splitlines()
    for p in view["points"]:
        line, = (x for x in text if x.startswith("frontier ") and f" {p['names'][0]}" in x and "unknown" not in x)
        assert f"{p['cost_usd']:,.4g} USD" in line and f"quality {p['quality']:.3g}" in line
        assert f"in {p['p_frontier']:.3g} of the draws" in line and ("not on it" in line) is not p["on_frontier"]
    assert "frontier    cost unknown: unpriced" in text
    assert "frontier" not in render(report)
