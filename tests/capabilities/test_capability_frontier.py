"""Optimize a frontier: the best of many candidates, for few runs."""

import math

import numpy as np
import pytest
from capability_ways import PATHS, SEEDS, Loop, adopted, at_most, paths, tasks, verdict, worth

from loopmath.contracts import LOG_SCHEMA, builders, goals, pipeline
from loopmath.contracts.builders import Arm, Plan, Truth


def eight(best, seed, n_tasks=60):
    arms = {f"c{i}": Arm(best if i == 5 else 0.5, 1.0, {"prompt": f"v{i}"}, base=i == 0) for i in range(8)}
    return Truth(arms, tasks(n_tasks, seed=seed))


@pytest.mark.capability(stage=3, station="decide-many")
def test_7_the_best_of_eight_leads_after_300_runs(make_app):
    led, regret = 0, []
    for seed in range(SEEDS):
        truth = eight(0.6, seed)
        loop = Loop(make_app(), truth, Plan(budget={"runs": 300}), seed)
        loop.go()
        assert loop.made <= 300
        seen = pipeline.look(loop.app, "exp-1")
        name, _ = goals.leader(seen.engine, seen.experiment)
        led += name == "c5"
        regret.append(0.6 - truth.arms[name].quality)
    assert led >= 0.8 * SEEDS and sum(regret) / SEEDS <= 0.03


@pytest.mark.capability(stage=3, station="errors, for the table of lines")
def test_8_none_of_eight_equals_is_adopted(make_app):
    found = paths(make_app, lambda seed: eight(0.5, seed, 24), lambda _: Plan(budget={"runs": 200}))
    assert adopted(found) <= at_most(0.05, PATHS)


@pytest.mark.capability(stage=3, station="decide-many")
def test_8_none_of_eight_equals_is_adopted_after_the_held_back_tasks(make_app):
    shifts = tasks(30)
    plan = Plan(budget={"runs": 200}, held_back=tuple(shifts)[24:])
    found = paths(make_app, lambda seed: eight(0.5, seed, 30), lambda _: plan)
    assert adopted(found) <= at_most(0.05, PATHS)


@pytest.mark.capability(stage=3, station="engine-parts")
@pytest.mark.parametrize("moved", ["box", "sibling"])
def test_9_a_candidate_with_no_parts_moves_by_its_own_runs_alone(make_app, moved):
    arms = {"old": Arm(0.5, 1.0, {"prompt": "v1"}, base=True), "other": Arm(0.5, 1.0, {"prompt": "v2"}),
            "box": Arm(0.5), "sibling": Arm(0.5)}
    q = []
    for shift in (0.0, -0.3):
        truth = Truth({n: builders.replace(a, quality=a.quality + (shift if n == moved else 0.0))
                       for n, a in arms.items()}, tasks(12, sd=0.05))
        app = make_app()
        assert builders.build_log(truth, Plan(blocks=2), 3).put(app.log).ok
        engine = pipeline.look(app, "exp-1").engine
        q.append(dict(zip(arms, engine.q([goals.key_of(engine, n) for n in arms]))))
    change = {n: q[1][n] - q[0][n] for n in arms}
    assert change[moved] < -0.2
    assert all(abs(d) < 0.03 for n, d in change.items() if n != moved)


def one_task_blocks(seen):
    """Every candidate on one task, for each task."""
    keys = [goals.key_of(seen.engine, n) for n in seen.experiment.names]
    return keys, [[(k, t) for k in keys] for t in seen.experiment.tasks]


@pytest.mark.capability(stage=3, station="decide-many")
def test_10_it_stops_when_the_next_run_is_worth_less_than_it_costs(make_app):
    ended = 0
    for seed in range(10):
        arms = {n: Arm(q, 0.02, {"prompt": n}, base=n == "a", cost_hint_usd=0.02)
                for n, q in (("a", 0.5), ("b", 0.52), ("c", 0.48))}
        loop = Loop(make_app(), Truth(arms, tasks(4), cost_sd=0.0), Plan(more={"usd_per_point": 2.0}), seed)

        def each(answer):
            seen = pipeline.look(loop.app, "exp-1")
            keys, blocks = one_task_blocks(seen)
            price = math.fsum(seen.engine.plan_price(keys))
            values = [worth(seen.engine, b, keys, seen.experiment.usd_per_point) for b in blocks]
            if answer["action"] == "run":
                held = {}
                for run in answer["runs"]:
                    held.setdefault(run["pair"], []).append((goals.key_of(seen.engine, run["arm"]), run["task_id"]))
                paid = [(worth(seen.engine, b, keys, seen.experiment.usd_per_point),
                         math.fsum(seen.engine.plan_price([k for k, _ in b]))) for b in held.values()]
                first = any(seen.engine.support(k)["own_runs"] < seen.experiment.min_runs for k in keys)
                assert first or max(v / p for v, p in paid) >= 0.9
            elif verdict(answer) == "undecided":
                assert max(values) <= 1.1 * price
                assert "worth" in answer["stop"]["grounds"]

        ended += verdict(loop.go(each=each)) == "undecided"
    assert ended  # at least one ended by value and not by a verdict


def join_line(name, arm, at):
    return {"schema": LOG_SCHEMA, "kind": "experiment", "event": "candidate", "id": f"x-{name}", "experiment": "exp-1",
            "candidate": {"name": name, "parts": dict(arm.parts)}, "at": at}


@pytest.mark.capability(stage=3, station="experiment-full, decide-many, engine-parts")
def test_11_a_candidate_that_joins_changes_nothing_for_the_others(make_app):
    near = made = 0
    arms = {n: Arm(q, 1.0, {"prompt": n}, base=n == "a") for n, q in (("a", 0.5), ("b", 0.55), ("c", 0.45))}
    late = Arm(0.6, 1.0, {"prompt": "late"})
    for seed in range(10):
        read = []
        for joins in (False, True):
            shifts = tasks(24, seed=seed)
            start = Truth(arms if joins else {**arms, "late": late}, shifts)
            loop = Loop(make_app(), start, Plan(budget={"runs": 400}, more={"sure": 0.9999}), seed)
            if joins:
                loop.go(runs=100)
                loop.truth = builders.with_arm(start, "late", quality=late.quality, usd=late.usd, parts=late.parts)
                loop.put([join_line("late", late, loop.at())])
            loop.go(runs=300)
            engine = loop.belief()
            keys = [goals.key_of(engine, n) for n in (*arms, "late")]
            read.append(engine.normal(keys))
            made += engine.support(keys[-1])["own_runs"] >= 6
        (one, cov_one), (two, cov_two) = read
        away = np.abs(np.asarray(one) - np.asarray(two)) / np.sqrt(np.diag(cov_one) + np.diag(cov_two))
        near += int((away < 2).sum())
    assert made == 20 and near >= 0.9 * 4 * 10


@pytest.mark.capability(stage=3, station="decide-many")
def test_12_what_a_block_is_worth_is_what_every_outcome_says(make_app):
    checked = 0
    for seed in range(5):
        arms = {n: Arm(q, 0.01, {"prompt": n}, base=n == "a") for n, q in (("a", 0.5), ("b", 0.53), ("c", 0.47))}
        loop = Loop(make_app(), Truth(arms, tasks(4), run_sd=0.15), Plan(budget={"runs": 27}, more={
            "usd_per_point": 100.0, "sure": 0.9999}), seed)
        while (answer := loop.ask())["action"] == "run":
            if len({run["pair"] for run in answer["runs"]}) == 1:
                seen = pipeline.look(loop.app, "exp-1")
                pairs = [(goals.key_of(seen.engine, r["arm"]), r["task_id"]) for r in answer["runs"]]
                keys = [goals.key_of(seen.engine, n) for n in arms]
                by_hand = worth(seen.engine, pairs, keys, seen.experiment.usd_per_point)
                assert answer["value"]["usd"] == pytest.approx(by_hand, rel=0.02)
                checked += 1
            loop.write(answer["runs"])
    assert checked


@pytest.mark.capability(stage=3, station="engine-parts")
@pytest.mark.parametrize("goal", [{"kind": "cheapest_within_margin", "margin": 0.1}, {"kind": "best_under_cost"},
                                  {"kind": "cost_per_accepted", "accept_at": 0.5}])
def test_13_a_free_candidate_is_recorded_and_never_refused(make_app, goal):
    truth = Truth({"old": Arm(0.75, 1.0, {"model": "paid"}, base=True), "free": Arm(0.75, 0.0, {"model": "free"})},
                  tasks(12, sd=0.05))
    loop = Loop(make_app(), truth, Plan(goal=goal, budget={"runs": 96}))
    answer = loop.go()
    engine = loop.belief()
    held = [r for r in loop.app.log.read(["run"]) if r["arm"] == "free"]
    assert held and all(r["cost"]["usd"] == 0 for r in held)
    assert answer["rests_on"]["candidates"]["free"]["priced_runs"] == len(held)
    assert engine.c([goals.key_of(engine, "free")])[0] == 0
    if goal["kind"] != "best_under_cost":
        assert (verdict(answer), answer["stop"]["candidate"]) == ("adopt", "free")
