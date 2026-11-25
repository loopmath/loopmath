"""The search by value: its blocks, its looks, and what it does with runs that fail, are late or are taken."""

import re
from collections import Counter

import numpy as np
import pytest
from decide_ways import Loop, blocks, keys

from loopmath.contracts import LOG_SCHEMA, answers, builders, goals, lines, testing
from loopmath.contracts import state as st
from loopmath.contracts.canon import canonical
from loopmath.contracts.fakes import FakeDesigner
from loopmath.decide import Policy, policy
from loopmath.decide.search import EXPLORE

PLAN = builders.Plan(budget={"runs": 120})


def five(best=0.7, tasks=8, base=True, **more):
    arms = {f"c{i}": builders.Arm(best if i == 3 else 0.5, 1.0, {"prompt": f"v{i}"}, base=base and i == 0)
            for i in range(5)}
    return builders.Truth(arms, builders.task_shifts([f"t{i:02d}" for i in range(tasks)], 0.1, 0), **more)


def two(quality=0.5):
    """Two candidates that are equal."""
    return builders.with_arm(testing.a_truth(), "new", quality=quality)


def loop(truth=None, plan=PLAN, seed=0, **use):
    return Loop(truth or five(), plan, seed, policy=Policy, **use)


def asked(one):
    """The runs that are asked for. There must be some."""
    answer = one.ask()
    assert answer["action"] == "run", answer["stop"] or answer["wait"]
    return answer["runs"]


# The least number of runs, and one block for each answer.


def test_every_candidate_gets_its_least_number_of_runs_first():
    one, had = loop(), Counter()
    for _ in range(one.look().experiment.min_runs):
        answer = one.ask()
        assert [r["arm"] for r in answer["runs"]] == ["c0", "c1", "c2", "c3", "c4"]
        assert len({r["pair"] for r in answer["runs"]}) == 1 and answer["runs"][0]["task_id"] not in had
        had[answer["runs"][0]["task_id"]] += 1
        one.make(answer["runs"])


def test_the_search_is_one_block_for_each_answer_with_the_base_or_alone():
    one = loop()
    for answer in one.play()[:-1]:
        arms, pairs = {r["arm"] for r in answer["runs"]}, {r["pair"] for r in answer["runs"]}
        assert len(answer["runs"]) == len(arms) * len(pairs) and (len(pairs) == 1 or len(arms) == 1)
        assert "c0" in arms or len(arms) == 1
        for run in answer["runs"]:
            assert run["purpose"] == "search" and run["pair"].startswith(run["task_id"] + "#")
            said = run["chosen"]["block"]
            assert set(said["arms"]) == arms and set(said["pairs"]) == pairs
    assert one.look().state.count(st.EXTRA) == one.look().state.count(st.NOT_ASKED) == 0


def test_the_best_of_five_is_found_and_gets_the_runs():
    found, of_best = 0, []
    for seed in range(6):
        one = loop(seed=seed)
        answer = one.play()[-1]
        found += answer["stop"]["verdict"] == "adopt" and answer["stop"]["candidate"] == "c3"
        had = Counter(key[0] for key in one.look().state.filler)
        of_best.append(had["c3"] + had["c0"] - had["c1"] - had["c2"])
    assert found >= 5 and np.mean(of_best) > 0


class Twins(FakeDesigner):
    """c4 and c5 differ in nothing the design knows."""

    def design(self, experiment, observed):
        made = super().design(experiment, observed)
        return builders.replace(made, keys={**made.keys, "c5": "c4"})


def test_twins_are_one_candidate():
    """Two names with one key are not chosen between: a block that is chosen by its value holds one of them."""
    truth = five()
    truth = builders.replace(truth, arms={**truth.arms, "c5": truth.arms["c4"]})
    one = loop(truth, designer=Twins)
    assert one.look().engine.design.key_of("c5") == "c4"
    by_value = [a for a in one.play()[:-1] if len(a["runs"]) != 6]
    assert len(by_value) > 5
    assert all(not {"c4", "c5"} <= {r["arm"] for r in a["runs"]} for a in by_value)


def test_with_no_base_the_search_is_for_the_best():
    found = 0
    for seed in range(5):
        one = loop(five(base=False), builders.Plan(budget={"runs": 120}), seed)
        answers_ = one.play()
        stop = answers_[-1]["stop"]
        assert stop["verdict"] in ("best", "undecided")
        found += stop["verdict"] == "best" and stop["candidate"] == "c3"
    assert found >= 4


@pytest.mark.parametrize("goal", [{"kind": "cheapest_within_margin", "margin": 0.1},
                                  {"kind": "cost_per_accepted", "accept_at": 0.4}])
@pytest.mark.parametrize("base", [True, False])
def test_the_goals_about_cost_find_the_cheap_one(goal, base):
    truth = builders.Truth({n: builders.replace(a, quality=0.6, usd=0.4 if n == "c2" else 1.0)
                            for n, a in five(base=base).arms.items()}, five().tasks)
    one = loop(truth, builders.Plan(goal=goal, budget={"runs": 250}), 1)
    stop = one.play()[-1]["stop"]
    assert (stop["verdict"], stop["candidate"]) == ("adopt" if base else "best", "c2")


# Looks.


class Asked:
    """Writes down every look that the policy makes."""

    def __init__(self, monkeypatch):
        self.looks, real = [], goals.verdict

        def verdict(engine, experiment, state, ended=None, block=None, looks=None):
            self.looks.append((state.made(), ended, looks))
            return real(engine, experiment, state, ended=ended, block=block, looks=looks)

        monkeypatch.setattr(policy.goals, "verdict", verdict)


def test_a_look_comes_after_four_runs_of_each_candidate(monkeypatch):
    plan = builders.Plan(budget={"runs": 100}, more={"sure": 0.9999})
    one, asked, rounds = loop(five(best=0.5), plan), Asked(monkeypatch), []
    while True:
        before = len(asked.looks)
        answer = one.ask()  # asked twice
        if len(asked.looks) > before:
            rounds.append(asked.looks[-1])
            assert asked.looks[-1] == asked.looks[-2]
        if answer["action"] == "stop":
            break
        one.make(answer["runs"])
    made = [m for m, _, _ in rounds]
    assert all(b - a >= 20 for a, b in zip([0, *made], made[:-1])) and made[0] < 40
    assert [look.nth for _, _, look in rounds] == list(range(1, len(rounds) + 1))
    assert all(look is not None and look.planned >= look.nth for _, _, look in rounds)
    assert rounds[0][2].planned == pytest.approx(len(rounds), abs=1) and rounds[-1][2].planned == len(rounds)


def test_the_runs_of_a_round_are_waited_for_before_a_look(monkeypatch):
    """The runs that were taken are waited for when a look is due, and so are scores that are late."""
    one, asked_, n = loop(), Asked(monkeypatch), 0
    while (answer := one.ask())["action"] == "run":
        one.put(answers.take_line(answer, by=f"r{n}", at=f"2026-11-02T00:00:{n:02d}+00:00", now=answer["as_of"],
                                  writer="w"))
        n += 1
    assert answer["action"] == "wait" and not asked_.looks
    runs = [run for line in one.app.log.read(["decision"]) for run in line["runs"]]
    said = one.make(runs, scores=False)
    assert set(one.ask()["wait"]["blocking"]) == {run["id"] for run in runs} and not asked_.looks
    one.put(*said)
    assert one.ask()["action"] == "run" and {made for made, _, _ in asked_.looks} == {len(runs)}


def test_a_search_waits_for_scores_that_are_late():
    one = loop()
    answer = one.ask()
    said = one.make(answer["runs"], scores=False)
    waits = one.ask()
    assert waits["action"] == "wait" and set(waits["wait"]["blocking"]) == {r["id"] for r in answer["runs"]}
    one.put(*said[:-1])
    assert one.ask()["wait"]["blocking"] == [said[-1]["run"]]
    one.put(said[-1])
    assert one.ask()["action"] == "run"


def test_takes_go_on_to_the_look_and_then_wait():
    """Runners that share a loop get blocks of their own, up to the next look. Its runs are planned on."""
    one, taken = loop(), []
    for n in range(50):
        answer = one.ask()
        if answer["action"] != "run":
            break
        assert not set(keys(answer["runs"])) & set(taken)
        taken += keys(answer["runs"])
        one.put(answers.take_line(answer, by=f"r{n}", at=f"2026-11-02T00:00:{n:02d}+00:00", now=answer["as_of"],
                                  writer="w"))
    assert answer["action"] == "wait" and len(taken) == 20 and n == 4
    assert len(answer["wait"]["blocking"]) == 20
    line = next(d for d in one.app.log.read(["decision"]) if d["by"] == "r0")
    one.make(line["runs"])
    assert one.ask()["action"] == "wait"
    for d in one.app.log.read(["decision"])[1:]:
        one.make(d["runs"])
    assert one.ask()["action"] == "run"


# A loop that is stopped in the middle.


def test_a_stopped_loop_is_asked_for_the_rest_of_its_block():
    """Whatever was recorded of a block, the rest comes next, as it was chosen, and the loop ends as if not stopped."""
    whole = loop(seed=2).play()
    one = loop(seed=2)
    for n, answer in enumerate(whole[:-1]):
        runs = one.ask()["runs"]
        assert runs == answer["runs"]
        for i, run in enumerate(runs[:-1]):
            one.make([run])
            rest = one.ask()["runs"]
            assert keys(rest) == keys(runs[i + 1:])
            for now, then in zip(rest, runs[i + 1:]):  # what is predicted for a drawn run is what is known by now
                assert {**now["chosen"], "predicted": None} == {**then["chosen"], "predicted": None}
        one.make(runs[-1:])
    assert one.ask()["stop"] == whole[-1]["stop"]


def test_a_run_that_failed_comes_after_those_that_were_not_tried():
    one = loop()
    runs = asked(one)
    one.fail(runs[0])
    again = asked(one)
    assert keys(again) == keys([*runs[1:], runs[0]]) and [r["replaces"] for r in again] == [None] * 4 + [runs[0]["id"]]


def test_a_failed_run_is_tried_again_three_times():
    one, tried = loop(), []
    for _ in range(8):
        answer = one.ask()
        for run in answer["runs"]:
            if run["arm"] == "c2" and (not tried or run["pair"] == tried[0]):
                tried.append(run["pair"])
                one.fail(run)
            else:
                one.make([run])
    assert len(tried) == st.TRIES and len(set(tried)) == 1
    key = ("c2", tried[0].partition("#")[0], tried[0])
    assert one.look().state.status(key) == "failed"
    assert one.look().engine.support(one.look().engine.design.key_of("c2"))["own_runs"] >= 4  # by other runs


def test_a_candidate_that_always_fails_does_not_hold_the_loop():
    one = loop(plan=builders.Plan(budget={"runs": 100}))
    for _ in range(200):
        answer = one.ask()
        if answer["action"] == "stop":
            break
        for run in answer["runs"]:
            one.fail(run) if run["arm"] == "c1" else one.make([run])
    assert answer["action"] == "stop" and answer["stop"]["candidate"] != "c1"
    assert one.look().state.made() <= 100


# The task of a run that was drawn.


def test_a_share_of_the_blocks_has_a_drawn_task():
    drawn = wide = 0
    for seed in range(12):
        one = loop(five(best=0.5, tasks=6), builders.Plan(budget={"runs": 70}), seed)
        for answer in one.play()[:-1]:
            if len({r["pair"] for r in answer["runs"]}) > 1:
                continue
            wide += 1
            chosen = [r["chosen"] for r in answer["runs"]]
            assert len({(c["by"], c["p"]) for c in chosen}) == 1 and {c["by"] for c in chosen} <= {"plan", "draw"}
            if chosen[0]["by"] == "plan":
                assert all(c["p"] is None and c["predicted"] is None for c in chosen)
                continue
            drawn += 1
            assert any(chosen[0]["p"] == pytest.approx(p) for p in (EXPLORE / 6, 1 - EXPLORE + EXPLORE / 6))
            assert not lines.chosen_problems(chosen[0]) and all(0.0 <= c["predicted"] <= 1.0 for c in chosen)
    assert wide > 100 and abs(drawn / wide - EXPLORE) < 4 * np.sqrt(EXPLORE * (1 - EXPLORE) / wide)


def test_the_prediction_of_a_drawn_run_is_that_of_the_engine_before_it():
    for seed in range(40):
        one = loop(five(best=0.5, tasks=6), seed=seed)
        answer = one.ask()
        if answer["runs"][0]["chosen"]["by"] == "draw":
            break
    engine = one.look().engine
    for run in answer["runs"]:
        assert run["chosen"]["predicted"] == engine.by_task([engine.design.key_of(run["arm"])], [run["task_id"]])[0][0][0]
    one.make(answer["runs"][:2])
    assert [r["chosen"]["by"] for r in one.ask()["runs"]] == ["draw"] * 3
    rows = one.look().state
    assert all(rows.runs[r["id"]].chosen["p"] == answer["runs"][0]["chosen"]["p"] for r in answer["runs"][:2])


# The budget.


@pytest.mark.parametrize("budget", [{"runs": 33}, {"usd": 30.0}, {"runs": 90, "usd": 41.5}])
def test_the_search_keeps_to_its_budget(budget):
    for seed in range(4):
        one = loop(five(best=0.5, cost_sd=0.0), builders.Plan(budget=budget, more={"sure": 0.9999}), seed)
        answer = one.play()[-1]
        state = one.look().state
        assert state.made() <= budget.get("runs", 10 ** 6)
        assert state.spent.usd <= budget.get("usd", 1e9) + 1e-9
        assert answer["stop"]["verdict"] == "undecided" and "budget" in answer["stop"]["grounds"]
        left = goals.left(one.look().experiment, state)
        assert left["runs_left"] == 0 or left["usd_left"] < 1.1  # not one run more


def test_no_price_at_all_means_the_gain_alone():
    truth = five()
    truth = builders.replace(truth, arms={n: builders.replace(a, usd=None) for n, a in truth.arms.items()})
    one = loop(truth)
    for answer in one.play()[:-1]:
        assert answer["price_usd"]["usd"] is None and answer["price_usd"]["why"]
    assert one.ask()["stop"]["verdict"] == "adopt"


def test_a_candidate_with_no_cost_evidence_is_in_the_search():
    truth = builders.with_arm(five(), "c3", usd=None)
    one = loop(truth, builders.Plan(goal={"kind": "best_under_cost", "cost_cap_usd": 0.8}, budget={"runs": 100}))
    had = Counter(r["arm"] for a in one.play()[:-1] for r in a["runs"])
    assert had["c3"] == max(had.values())  # the others are over the cap


# Dollars for a point of quality.


def dollars(usd, runs=200, **more):
    return builders.Plan(budget={"runs": runs}, more={"usd_per_point": usd, "sure": 0.9999, **more})


@pytest.mark.parametrize("truth", [five(best=0.5), two()])
def test_with_dollars_for_a_point_the_search_ends_when_no_block_is_worth_its_price(truth):
    plan = dollars(2e4, 100000)
    for seed in range(3):
        one = loop(truth, plan, seed)
        answers_ = one.play()
        for answer in answers_[:-1]:
            assert answer["value"]["usd"] > 0 and answer["value"]["why"] is None
        stop = answers_[-1]["stop"]
        assert stop["verdict"] == "undecided" and "no block of runs is worth more than its price" in stop["grounds"]
        worth, price = re.search(r"worth (\S+) USD and is planned to cost (\S+) USD", stop["grounds"]).groups()
        assert float(worth) <= float(price) and one.look().state.made() < 1000


def test_the_more_a_point_is_worth_the_longer_the_search():
    made = []
    for usd in (2e2, 2e4, 2e6):
        one = loop(five(best=0.53), dollars(usd, 400), 1)
        one.play()
        made.append(one.look().state.made())
    assert made[0] < made[1] < made[2]


@pytest.mark.parametrize("truth", [five(0.9), two(0.9)])
@pytest.mark.parametrize("usd", [2e2, 2e6])
def test_a_candidate_that_is_sure_gets_the_runs_that_its_verdict_lacks(truth, usd):
    """After a few runs nothing is worth more runs: they tell nothing new. But a verdict needs its least number of
    runs, and the adoption brings more than they cost."""
    one = loop(truth, dollars(usd, sure=0.95), 3)
    stop, seen = one.play()[-1]["stop"], one.look()
    assert stop["verdict"] == "adopt" and stop["candidate"] in ("c3", "new")
    own = {n: goals.own_runs(seen.engine, n) for n in seen.experiment.names}
    need = seen.experiment.min_runs
    assert own[seen.experiment.base] >= need and own[stop["candidate"]] >= need
    if len(own) == 5:
        assert max(own["c1"], own["c2"], own["c4"]) < need <= own["c3"] <= need + 1


def test_a_verdict_that_brings_less_than_its_runs_cost_is_not_waited_for():
    """The same, where a point is worth too little for that: five more runs of two candidates cost about ten dollars,
    and 0.4 of a point brings eight."""
    for usd, word in ((20.0, "undecided"), (40.0, "adopt")):
        one = loop(five(0.9, cost_sd=0.0), dollars(usd, sure=0.95), 3)
        assert one.play()[-1]["stop"]["verdict"] == word
        assert one.look().state.made() == (5 if word == "undecided" else 15)


def test_a_point_that_is_worth_nothing_much_ends_it_at_once():
    for truth in (five(), testing.a_truth()):
        one = loop(builders.replace(truth, cost_sd=0.0), dollars(1e-6))
        first = one.ask()
        assert first["action"] == "run" and first["price_usd"]["usd"] is None  # no price is known yet: nothing to weigh
        one.make(first["runs"])
        assert one.ask()["stop"]["verdict"] == "undecided" and "worth" in one.ask()["stop"]["grounds"]


def test_dollars_for_a_point_say_nothing_for_a_goal_about_cost():
    for goal in ({"kind": "cheapest_within_margin", "margin": 0.1}, {"kind": "cost_per_accepted", "accept_at": 0.5}):
        one = loop(five(), builders.Plan(goal=goal, budget={"runs": 60}, more={"usd_per_point": 5.0}))
        for answer in one.play()[:-1]:
            assert answer["value"]["usd"] is None and answer["value"]["why"]


def test_with_dollars_and_two_candidates_the_batches_are_those_of_the_thin_policy():
    one = loop(two(0.52), dollars(1e9))
    other = Loop(two(0.52), builders.Plan(budget={"runs": 200}, more={"sure": 0.9999}))
    for _ in range(3):
        runs = one.ask()["runs"]
        assert keys(runs) == keys(other.ask()["runs"]) and len(blocks(runs)) == 4
        one.make(runs)
        other.make(other.ask()["runs"])


# A candidate that joins.


def join(one, name, arm):
    one.truth = builders.with_arm(one.truth, name, quality=arm.quality, usd=arm.usd, parts=arm.parts)
    one.put({"schema": LOG_SCHEMA, "kind": "experiment", "event": "candidate", "id": f"x-{name}", "experiment": "exp-1",
             "candidate": {"name": name, "parts": dict(arm.parts)}, "at": "2026-11-02T00:00:00+00:00"})


@pytest.mark.parametrize("truth", [five(best=0.5), two()])
def test_a_candidate_that_joins_gets_its_least_number_of_runs_alone(truth):
    one = loop(truth, builders.Plan(budget={"runs": 160}, more={"sure": 0.9999}))
    while one.look().state.made() < 40:
        one.make(asked(one))
    join(one, "late", builders.Arm(0.75, 1.0, {"prompt": "late"}))
    need, tasks = one.look().experiment.min_runs, []
    answer = one.ask()
    while answer["action"] == "run" and answer["runs"][0]["chosen"]["block"]["arms"] != ["late"]:
        one.make(answer["runs"])  # the rest of a block that was begun
        answer = one.ask()
    while {r["arm"] for r in answer["runs"]} == {"late"} and len(tasks) < need:
        tasks += [r["task_id"] for r in answer["runs"]]
        one.make(answer["runs"])
        answer = one.ask()
    assert len(tasks) == need and len(set(tasks)) == min(need, len(truth.tasks))
    one.play()
    key = one.look().engine.design.key_of("late")
    assert one.look().engine.support(key)["own_runs"] >= need
    assert goals.leader(one.look().engine, one.look().experiment)[0] == "late"


def test_the_tasks_of_a_candidate_that_joins_are_those_of_tasks_pick():
    from loopmath.tasks.data import read_log, split
    from loopmath.tasks.fit import fit_bank
    from loopmath.tasks.posterior import CandidatePosterior
    from loopmath.tasks.select import next_tasks

    one = loop(five(best=0.5, tasks=12), builders.Plan(budget={"runs": 300}, more={"sure": 0.9999}))
    while one.look().state.made() < 100:
        one.make(asked(one))
    join(one, "late", builders.Arm(0.6, 1.0, {"prompt": "late"}))
    seen = one.look()
    values = {}
    for item in seen.state.used:
        values.setdefault(item["run"], []).append(item["value"])
    runs = read_log(one.app.store.runs("exp-1"), {k: sum(v) / len(v) for k, v in values.items()})
    assert len(runs) == len(seen.state.runs) and {r.arm for r in runs} == {f"c{i}" for i in range(5)}
    bank = split(runs, [False] * len(runs)).bank
    fit = fit_bank(bank, model="rasch", slope_sd=0.3, sigma_u=0.5).for_suite(list(seen.experiment.tasks))
    picked = [t["task"] for t in next_tasks(CandidatePosterior(fit, {}), "loss", 6, seen.experiment.seed, "late")]
    answer = one.ask()
    assert [r["task_id"] for r in answer["runs"]] == picked and len(picked) == 6


def test_two_joined_to_one_base_are_run_too():
    """With one listed candidate from the start, there is no history to pick tasks by: the least run ones come first."""
    truth = builders.Truth({"a": builders.Arm(0.5, 1.0, {"v": 0}, base=True)}, five().tasks)
    one = loop(truth, builders.Plan(budget={"runs": 80}))
    one.make(one.ask()["runs"])
    for n in (1, 2):
        join(one, f"late{n}", builders.Arm(0.5 + 0.2 * (n == 2), 1.0, {"v": n}))
    stop = one.play()[-1]["stop"]
    assert (stop["verdict"], stop["candidate"]) == ("adopt", "late2")


# The same answers from the same lines.


def test_an_answer_does_not_depend_on_what_was_asked_before():
    one, other = loop(seed=4), loop(seed=4)
    for answer in one.play()[:-1]:
        other.make(answer["runs"])  # never asked
    assert canonical(other.ask()) == canonical(one.ask())
