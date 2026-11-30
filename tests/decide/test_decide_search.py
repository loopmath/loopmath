"""The search by value: its blocks, its looks, and what it does with runs that fail, are late or are taken."""

import re
from collections import Counter

import numpy as np
import pytest
from decide_ways import Loop, blocks, join, keys

from loopmath.contracts import answers, builders, goals, lines, testing
from loopmath.contracts import state as st
from loopmath.contracts.canon import canonical
from loopmath.contracts.fakes import FakeDesigner, FakeScorer
from loopmath.decide import Policy, joined, policy
from loopmath.decide.search import EXPLORE
from loopmath.decide.strategy import Seen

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


def test_an_affordable_candidate_is_found_wherever_it_stands():
    """Nine of ten equal candidates cost more than what is left. The tenth is run alone."""
    arms = {f"c{i}": builders.Arm(0.5, 1.0 if i == 9 else 10.0, {"v": i}, cost_hint_usd=1.0 if i == 9 else 10.0)
            for i in range(10)}
    one = loop(builders.Truth(arms, five().tasks), builders.Plan(budget={"runs": 50, "usd": 2.0}))
    answer = one.ask()
    assert answer["action"] == "run" and {r["arm"] for r in answer["runs"]} == {"c9"}


# What was taken, and the dollars left.


def take(one, answer, by="ana", n=0):
    line = answers.take_line(answer, by=by, at=f"2026-11-02T00:00:{n:02d}+00:00", now=answer["as_of"], writer="w")
    one.put(line)
    return line


def hinted(*names, usd=10.0):
    arms = {n: builders.Arm(0.5, usd, {"v": n}, base=n == "a", cost_hint_usd=usd) for n in names}
    return builders.Truth(arms, five().tasks, cost_sd=0.0)


@pytest.mark.parametrize("names", ["abc", "ab"])
def test_a_take_keeps_what_its_runs_were_planned_to_cost(names):
    """A run of a that is much cheaper than its hint changes the price of a, and not what was taken."""
    one = loop(hinted(*names), builders.Plan(budget={"runs": 100, "usd": 10.0 * len(names) + 0.5}), seed=1)
    answer = one.ask()
    runs = answer["runs"]
    assert len(runs) == len(names) and answer["price_usd"]["usd"] == 10.0 * len(names)
    line = take(one, answer)
    assert one.ask()["budget"]["usd_left"] == pytest.approx(0.5)
    one.put(*one.draw({**runs[0], "id": "another", "pair": f"{runs[0]['task_id']}#9"}, cost={"usd": 0.5}).lines)
    seen, after = one.look(), one.ask()
    assert seen.state.spent.usd == pytest.approx(0.5)
    assert after["action"] == "wait" and after["budget"]["usd_left"] == 0.0
    one.make(line["runs"][1:])  # these are paid now, and the first is still taken
    paid = one.look().state.spent.usd
    assert one.ask()["budget"]["usd_left"] == pytest.approx(max(0.0, 10.0 * len(names) + 0.5 - paid - 10.0))


@pytest.mark.parametrize("names", ["abc", "ab"])
def test_what_is_planned_and_what_is_printed_is_one_number(names):
    """Three runners take, and make their runs two by two. At every step what was spent and what is taken, at the price it
    was taken at, is within the budget, and the rest is what is printed."""
    for seed in range(3):
        truth = builders.replace(hinted(*names, usd=1.0), cost_sd=0.3)
        one = loop(truth, builders.Plan(budget={"runs": 400, "usd": 21.0}), seed)
        price, open_, n = {}, [], 0
        for step in range(400):
            answer, state = one.ask(), one.look().state
            held = sum(price[k] for k in state.outstanding())
            assert answer["budget"]["usd_left"] == pytest.approx(max(0.0, 21.0 - state.spent.usd - held))
            if answer["action"] == "stop":
                break
            if answer["action"] == "run" and len(open_) < 3:
                line, said = take(one, answer, f"r{n}", n % 60), answer["numbers"]["planned_usd"]
                assert answer["price_usd"]["usd"] == pytest.approx(sum(said[r["arm"]] for r in answer["runs"]))
                assert answer["price_usd"]["usd"] <= answer["budget"]["usd_left"] + 1e-9
                price.update({k: said[k[0]] for k in keys(line["runs"])})
                open_.append(list(line["runs"]))
                n += 1
            else:
                one.make(open_[0][:2])
                open_ = [runs for runs in (open_[0][2:], *open_[1:]) if runs]
        assert answer["action"] == "stop" and n >= 3


def cheap(one, run, usd=0.5, **more):
    """Record a run that costs much less than its hint."""
    one.put(*one.draw({**run, **more}, cost={"usd": usd}).lines)


def test_only_the_run_of_the_take_that_holds_gives_its_dollars_back():
    """Two writers take the same three runs, and their logs are joined. What the later one runs does not free what the
    earlier one is going to pay."""
    one = loop(hinted("a", "b", "c"), builders.Plan(budget={"runs": 100, "usd": 30.5}), seed=1)
    answer = one.ask()
    first, second = take(one, answer, "ana", 0), take(one, answer, "bo", 1)
    assert first["id"] != second["id"] and one.ask()["budget"]["usd_left"] == pytest.approx(0.5)
    cheap(one, second["runs"][0])
    state, after = one.look().state, one.ask()
    assert len(state.takes.twice) == 3 and all(r["id"] not in state.runs for r in first["runs"])
    assert after["action"] == "wait" and after["budget"]["usd_left"] == 0.0
    cheap(one, first["runs"][0])
    assert one.ask()["budget"]["usd_left"] == pytest.approx(30.5 - 1.0 - 20.0)
    one.act("overrule", None, target=first["id"])  # now the later one holds, and one of its runs is here
    assert one.ask()["budget"]["usd_left"] == pytest.approx(30.5 - 1.0 - 20.0)
    one.act("overrule", None, target=second["id"])
    assert one.ask()["budget"]["usd_left"] == pytest.approx(29.5)


@pytest.mark.parametrize("arrived,left", [(0, 0.0), (1, 9.5), (2, 19.0)])
def test_a_take_that_prices_no_run_keeps_its_quote(arrived, left):
    """The whole of it while all of its runs are out, and an equal share for each run after that."""
    one = loop(hinted("a", "b", "c"), builders.Plan(budget={"runs": 100, "usd": 30.5}), seed=1)
    answer = one.ask()
    assert answer["price_usd"]["usd"] == 30.0
    line = take(one, answers.seal({**answer, "numbers": {}}))
    cheap(one, answer["runs"][0], id="another", pair=f"{answer['runs'][0]['task_id']}#9")
    for run in line["runs"][:arrived]:
        cheap(one, run)
    after = one.ask()
    assert after["budget"]["usd_left"] == pytest.approx(left) and after["action"] in ("wait", "run")
    assert after["action"] == "wait" or after["price_usd"]["usd"] <= left
    assert arrived or after["action"] == "wait"


def test_a_take_that_says_no_price_at_all_is_planned_at_the_price_of_now():
    one = loop(hinted("a", "b", "c"), builders.Plan(budget={"runs": 100, "usd": 60.0}), seed=1)
    answer = one.ask()
    none = {"usd": None, "why": "no price can be planned for a run"}
    take(one, answers.seal({**answer, "numbers": {}, "price_usd": none}))
    assert one.ask()["budget"]["usd_left"] == pytest.approx(30.0)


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


@pytest.mark.parametrize("truth", [five(0.9, cost_sd=0.0), two(0.9)])
def test_the_search_finishes_the_affordable_pair_before_it_ends_by_value(truth):
    """The switch pays for the runs that the leader and the base still need, at 40 dollars a point."""
    one = loop(truth, dollars(40.0, sure=0.95), 3)
    got = one.play()
    stop, seen = got[-1]["stop"], one.look()
    name = "c3" if len(truth.arms) == 5 else "new"
    pair = {seen.experiment.base, name}
    assert all({r["arm"] for r in a["runs"]} == pair for a in got[1:-1])
    assert all(goals.own_runs(seen.engine, n) == seen.experiment.min_runs for n in pair)
    assert seen.state.made() == (15 if name == "c3" else 12)
    assert (stop["verdict"], stop["candidate"]) == ("adopt", name)


def test_a_batch_of_two_that_is_not_worth_its_price_gives_way_to_a_block_that_is():
    """Eight runs are worth 2.50 dollars and cost 8. One run of a is worth 1.44 and costs 1."""
    one = loop(hinted("a", "b", usd=1.0), dollars(15.0), 0)
    answer = one.ask()
    assert answer["action"] == "run" and len(answer["runs"]) < 8
    assert answer["value"]["usd"] > answer["price_usd"]["usd"]
    got = one.play()
    assert all(a["value"]["usd"] > a["price_usd"]["usd"] for a in got[:-1])
    assert got[-1]["stop"]["grounds"].startswith("no block of runs is worth more than its price")
    many = loop(hinted("a", "b", usd=1.0), dollars(2e4), 0)
    assert len(many.ask()["runs"]) == 8 and many.ask()["value"]["usd"] > 8.0  # one that is worth it is handed out


@pytest.mark.parametrize("truth", [hinted("a", "b", usd=1.0), builders.replace(two(), cost_sd=0.0)])
def test_with_dollars_nothing_is_handed_out_for_two_that_is_not_worth_its_price(truth):
    for usd in (15.0, 60.0, 300.0):
        for seed in range(3):
            one = loop(truth, dollars(usd, 60), seed)
            for answer in one.play()[:-1]:
                if answer["price_usd"]["usd"] is not None:
                    assert answer["value"]["usd"] > answer["price_usd"]["usd"], (usd, seed)


@pytest.mark.parametrize("usd", [2e2, 2e4])
def test_with_dollars_and_a_lower_least_number_of_runs_the_winner_is_adopted(usd):
    stop = loop(five(0.9), dollars(usd, sure=0.95, min_runs=1), 3).play()[-1]["stop"]
    assert (stop["verdict"], stop["candidate"]) == ("adopt", "c3")


def test_with_dollars_every_block_that_is_handed_out_is_worth_more_than_its_price():
    """Also one that gives a candidate its least number of runs. No price is known before the first one."""
    for seed in range(4):
        one = loop(five(best=0.53, cost_sd=0.0), dollars(2e3, 400), seed)
        for answer in one.play()[1:-1]:
            assert answer["value"]["usd"] > answer["price_usd"]["usd"]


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


@pytest.mark.parametrize("seed", [3, 4])
def test_a_candidate_that_joins_gets_its_runs_before_another_is_adopted(seed):
    one = loop(two(0.9), seed=seed)
    for _ in range(2):
        one.make(asked(one))
    assert one.look().state.made() == 16
    assert one.ask()["stop"]["verdict"] == "adopt"  # and before anybody acts on it
    join(one, "late", builders.Arm(0.95, 1.0, {"prompt": "late"}))
    while (own := goals.own_runs(one.look().engine, "late")) < one.look().experiment.min_runs:
        runs = asked(one)
        assert {r["arm"] for r in runs} == {"late"}
        one.make(runs[:1 if own == 0 else None])  # also when somebody stops in the middle of a block
    assert own == one.look().experiment.min_runs == 6
    assert one.play()[-1]["stop"]["verdict"] == "adopt"


@pytest.mark.parametrize("dear", ["late1", "late2"])
def test_every_candidate_that_joined_and_fits_comes_before_a_look(dear):
    """Six runs of the one cost eighteen dollars and do not fit in what is left, and six of the other cost 1.50."""
    one = loop(two(0.9), builders.Plan(budget={"runs": 120, "usd": 25.0}), 3)
    for _ in range(2):
        one.make(asked(one))
    cheap = {"late1": "late2", "late2": "late1"}[dear]
    for name, usd in {dear: 3.0, cheap: 0.25}.items():
        join(one, name, builders.Arm(0.5, usd, {"prompt": name}, cost_hint_usd=usd))
    assert one.ask()["budget"]["usd_left"] == pytest.approx(12.866468)
    while (own := goals.own_runs(one.look().engine, cheap)) < 6:
        runs = asked(one)
        assert {r["arm"] for r in runs} == {cheap}
        one.make(runs)
    assert own == 6 and one.play()[-1]["stop"]["verdict"] == "adopt"


@pytest.mark.parametrize("dear", ["late1", "late2"])
def test_with_dollars_every_candidate_that_joined_and_is_worth_it_comes_before_a_look(dear):
    """At 200 dollars for a point the first runs of the one are worth their price of 0.75, and those of the other are not
    worth theirs of six dollars. All of them fit."""
    budget = {"runs": 120, "usd": 25.0}
    one = loop(two(0.9), builders.Plan(budget=budget, more={"usd_per_point": 200.0}), 3)
    made = loop(two(0.9), builders.Plan(budget=budget), 3)
    for _ in range(2):  # more than the dollars would have bought
        runs = asked(made)
        made.make(runs)
        one.make(runs)
    assert one.ask()["stop"]["verdict"] == "adopt"
    cheap = {"late1": "late2", "late2": "late1"}[dear]
    for name, usd in {dear: 2.0, cheap: 0.25}.items():
        join(one, name, builders.Arm(0.5, usd, {"prompt": name}, cost_hint_usd=usd))
    assert {r["arm"] for r in asked(one)} == {cheap}


def test_two_that_joined_and_fit_both_come_before_a_look():
    one = loop(two(0.9), seed=3)
    for _ in range(2):
        one.make(asked(one))
    for name in ("late1", "late2"):
        join(one, name, builders.Arm(0.5, 1.0, {"prompt": name}))
    while any(goals.own_runs(one.look().engine, n) < 6 for n in ("late1", "late2")):
        runs = asked(one)
        assert {r["arm"] for r in runs} < {"late1", "late2"}
        one.make(runs)
    assert one.play()[-1]["stop"]["verdict"] == "adopt"


def test_a_candidate_that_joins_when_its_runs_do_not_fit_is_not_waited_for():
    """Four runs are left, and it needs six."""
    one = loop(two(0.9), builders.Plan(budget={"runs": 20}), 3)
    for _ in range(2):
        one.make(asked(one))
    join(one, "late", builders.Arm(0.95, 1.0, {"prompt": "late"}))
    assert one.ask()["stop"]["verdict"] == "adopt" and one.ask()["budget"]["runs_left"] == 4


class OnePreciseJudge(FakeScorer):
    """The quality of a run is what the judge `good` says."""

    def score(self, given):
        return super().score(builders.replace(given, readings=tuple(r for r in given.readings if r["judge"] == "good")))


def test_the_tasks_of_a_candidate_that_joins_are_those_of_tasks_pick():
    """By the qualities that the engine took. The scorer trusts one of two judges, and the mean of both readings of a run
    would pick other tasks."""
    from loopmath.tasks.data import read_log, split
    from loopmath.tasks.fit import fit_bank
    from loopmath.tasks.posterior import CandidatePosterior
    from loopmath.tasks.select import next_tasks

    truth = builders.replace(five(best=0.5, tasks=12), judges={"good": builders.Reader(noise=0.02),
                                                               "bad": builders.Reader(noise=0.5)})
    one = Loop(truth, builders.Plan(budget={"runs": 300}, more={"sure": 0.9999}), 0, Policy, scorer=OnePreciseJudge)
    while one.look().state.made() < 60:
        one.make(asked(one))
    join(one, "late", builders.Arm(0.6, 1.0, {"prompt": "late"}))
    seen = one.look()

    def picked(values):
        runs = read_log((seen.state.documents[run] for run in values), values)
        assert len(runs) == one.look().state.made() and {r.arm for r in runs} == {f"c{i}" for i in range(5)}
        bank = split(runs, [False] * len(runs)).bank
        fit = fit_bank(bank, model="rasch", slope_sd=0.3, sigma_u=0.5).for_suite(list(seen.experiment.tasks))
        return [t["task"] for t in next_tasks(CandidatePosterior(fit, {}), "loss", 6, seen.experiment.seed, "late")]

    both = {}
    for item in seen.state.used:
        both.setdefault(item["run"], []).append(item["value"])
    answer = [r["task_id"] for r in one.ask()["runs"]]
    assert answer == picked({row.run: row.quality for row in seen.state.rows})
    assert answer != picked({run: sum(said) / len(said) for run, said in both.items()})


@pytest.mark.parametrize("twin", ["c5", "late"])
def test_names_with_the_same_parts_are_one_in_the_pick_of_tasks(twin):
    """c4 and its twin are one candidate: one arm of the history, or when the twin joins the candidate itself."""
    from loopmath.tasks.data import Run, split
    from loopmath.tasks.fit import fit_bank
    from loopmath.tasks.posterior import CandidatePosterior
    from loopmath.tasks.select import next_tasks

    class Same(FakeDesigner):
        def design(self, experiment, observed):
            made = super().design(experiment, observed)
            return builders.replace(made, keys={**made.keys, **({twin: "c4"} if twin in made.keys else {})})

    truth = five(best=0.5, tasks=12)
    if twin == "c5":
        truth = builders.replace(truth, arms={**truth.arms, "c5": truth.arms["c4"]})
    one = loop(truth, builders.Plan(budget={"runs": 300}, more={"sure": 0.9999, "min_runs": 20 if twin == "late" else 6}),
               0, designer=Same)
    while one.look().state.made() < 60:
        one.make(asked(one))
    join(one, "late", builders.Arm(0.6, 1.0, {"prompt": "late"} if twin == "c5" else dict(truth.arms["c4"].parts)))
    seen = one.look()
    key = seen.engine.design.key_of("late")
    runs = [Run(task=row.task, value=row.quality, name=row.run, arm=row.key) for row in seen.state.rows]
    found = split(runs, [row.key == key for row in seen.state.rows])
    assert found.bank.arms == [f"arm=c{i}" for i in range(5 if twin == "c5" else 4)]
    assert bool(found.results) == (twin == "late")
    fit = fit_bank(found.bank, model="rasch", slope_sd=0.3, sigma_u=0.5).for_suite(list(seen.experiment.tasks))
    picked = [t["task"] for t in next_tasks(CandidatePosterior(fit, found.results), "loss", 12, seen.experiment.seed,
                                            "late")]
    had = {row.task for row in seen.state.rows if row.key == key}
    want = [t for t in picked if t not in had]
    got = joined.tasks(Seen(seen.experiment, seen.engine, seen.state), "late", 6)
    assert got[:len(want)] == want[:6] and (want or twin == "late")
    if twin == "c5":
        assert [r["task_id"] for r in asked(one)] == want[:6]


def test_a_candidate_that_joins_where_nothing_was_scored_gets_its_least_run_tasks():
    one = loop(five(best=0.5), builders.Plan(budget={"runs": 100}))
    one.make(asked(one))
    join(one, "late", builders.Arm(0.6, 1.0, {"prompt": "late"}))
    seen = one.look()
    for rows in ([], None):
        seen.state.rows = rows
        now = Seen(seen.experiment, seen.engine, seen.state)
        assert joined.tasks(now, "late", 6) == now.least(["late"])[:6]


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


@pytest.mark.parametrize("sure, new_price, base_price, runs_left, buys", [
    (0.96, 1.0, 1.0, 2, True), (0.94, 1.0, 1.0, 2, False), (0.96, 40.0, 40.0, 2, False),
    (0.96, 41.0, 41.0, 2, False), (0.96, None, 1.0, 2, False), (0.96, 1.0, 1.0, 1, False)])
def test_finishing_a_winning_pair_must_pay_for_the_missing_runs(monkeypatch, sure, new_price, base_price, runs_left, buys):
    from loopmath.decide.search import Search, Worth

    one = loop(two(), dollars(200.0, sure=0.95))
    look = one.look()
    seen = Seen(look.experiment, look.engine, look.state)
    seen.purse.left["runs_left"] = runs_left
    monkeypatch.setattr(goals, "own_runs", lambda engine, name: 5)
    monkeypatch.setattr(goals, "leader", lambda engine, experiment: ("new", sure))
    monkeypatch.setattr(Worth, "gain", lambda *args: 0.0)
    def beliefs(keys, tasks=None):
        return np.array([0.1 if k == "old" else 0.5 for k in keys]), np.eye(len(keys))

    monkeypatch.setattr(seen.engine, "normal", beliefs)
    def quote(names, *, fallback=True):
        return [new_price if n == "new" else base_price for n in names]

    monkeypatch.setattr(seen.engine, "plan_price", quote)
    offer = Search().offer(seen)
    if buys:
        assert {r["arm"] for r in offer.runs} == {"old", "new"} and len(offer.runs) == 2
        assert offer.value["usd"] == pytest.approx(80.0)
    else:
        assert not offer.runs


@pytest.mark.parametrize("gain", [0.0, 0.1])
def test_unpriced_ordinary_search_and_batch_continue_regardless_of_gain(monkeypatch, gain):
    from loopmath.decide.search import Search, Worth, of_batch

    look = loop(two(), dollars(200.0)).look()
    seen = Seen(look.experiment, look.engine, look.state)
    monkeypatch.setattr(seen.engine, "plan_price", lambda names: [None] * len(names))
    monkeypatch.setattr(Worth, "gain", lambda *args: gain)
    keys = [(name, seen.row[0], seen.pair(seen.row[0], seen.names)) for name in seen.names]
    ordinary = Search().offer(seen)
    value, replacement = of_batch(seen, keys)
    assert (bool(ordinary.runs), ordinary.ended is None, replacement is None) == (True, True, True)
    assert value["usd"] == pytest.approx(200 * gain)
