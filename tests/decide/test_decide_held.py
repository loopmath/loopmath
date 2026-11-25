"""The last runs on the held back tasks (D18): when they come, what they are, and what the verdict then says."""

from collections import Counter

import pytest
from decide_ways import Loop, keys

from loopmath.contracts import answers, builders, goals, testing
from loopmath.decide import Policy, policy

HELD = ("h1", "h2", "h3")
TASKS = {f"t{i}": 0.02 * i for i in range(6)}


def four(best=0.75, base=True, names="abcd", **more):
    arms = {n: builders.Arm(best if n == "c" else 0.5, 1.0, {"prompt": n}, base=base and n == "a") for n in names}
    return builders.Truth(arms, {**TASKS, "h1": -0.05, "h2": 0.0, "h3": 0.05}, **more)


def plan(budget=None, **more):
    return builders.Plan(budget=budget or {"runs": 100}, held_back=HELD, more=more)


def loop(truth=None, given=None, seed=0):
    return Loop(truth or four(), given or plan(), seed, policy=Policy)


def purposes(answers_):
    """The purpose of each answer that hands runs out: every run of an answer has the same."""
    out = []
    for answer in answers_[:-1]:
        said = {r["purpose"] for r in answer["runs"]}
        assert len(said) == 1
        out += said
        assert all((r["task_id"] in HELD) == (r["purpose"] == "held_back") for r in answer["runs"])
    return out


def spy(monkeypatch):
    """Writes down every look at the verdict."""
    looks, real = [], goals.verdict

    def verdict(engine, experiment, state, ended=None, block=None, looks_=None, **more):
        looks.append((state.made(), ended, more.get("looks")))
        return real(engine, experiment, state, ended=ended, block=block, **more)

    monkeypatch.setattr(policy.goals, "verdict", verdict)
    return looks


@pytest.mark.parametrize("names", ["abcd", "ac"])
def test_a_candidate_that_would_be_adopted_first_runs_on_the_held_back_tasks(names):
    one = loop(four(names=names))
    got = one.play()
    said = purposes(got)
    assert said == sorted(said, reverse=True) and said.count("held_back") == 1  # the search, and then the last runs
    last = got[-2]["runs"]
    assert {r["arm"] for r in last} == {"a", "c"} and {r["task_id"] for r in last} == set(HELD)
    assert all(v == 1 for v in Counter(keys(last)).values())
    repeats = Counter((r["arm"], r["task_id"]) for r in last)
    assert len(set(repeats.values())) == 1 and repeats["a", "h1"] > 1  # each is run as often as the budget kept for it
    stop, seen = got[-1]["stop"], one.look()
    assert (stop["verdict"], stop["candidate"]) == ("adopt", "c") and "held back" in stop["claim"]
    assert stop["sure"] == goals.sure(seen.engine, seen.experiment, "c", tasks=list(HELD)) >= stop["line"]


def test_the_search_leaves_the_budget_for_the_last_runs():
    for budget in ({"runs": 60}, {"runs": 150}, {"usd": 70.0}):
        one = loop(four(cost_sd=0.0), plan(budget))
        got = one.play()
        last, state = got[-2]["runs"], one.look().state
        assert last[0]["purpose"] == "held_back" and got[-1]["stop"]["verdict"] == "adopt"
        assert state.made() <= budget.get("runs", 1000) and state.spent.usd <= budget.get("usd", 1e9)
        assert 0.3 <= len(last) / state.made() <= 0.6


def test_there_is_one_look_at_the_search_and_one_at_the_last_runs(monkeypatch):
    looks = spy(monkeypatch)
    one = loop()
    got = one.play()
    made = sum(len(a["runs"]) for a in got[:-2])
    assert {look for _, _, look in looks} == {goals.Looks(1, 1)}
    assert {m for m, _, _ in looks} == {made + len(got[-2]["runs"])}
    assert {ended for _, ended, _ in looks} == {policy.MADE}


def test_when_none_qualifies_there_are_no_last_runs():
    kept = 0
    for seed, best in ((0, 0.5), (1, 0.5), (2, 0.5), (3, 0.5)):
        one = loop(four(best=best), seed=seed)
        got = one.play()
        stop = got[-1]["stop"]
        if set(purposes(got)) == {"search"}:
            kept += 1
            assert stop["verdict"] in ("undecided", "keep") and "held back task" not in stop["claim"]
            if stop["verdict"] == "undecided":
                assert stop["grounds"].startswith(policy.KEPT)
        else:  # it passed the search by luck, and is then read on the held back tasks alone
            assert stop["verdict"] in ("adopt", "undecided", "keep")
    assert kept >= 3


def test_a_worse_one_is_never_adopted_and_the_base_is_kept():
    truth = four(names="abd")
    truth = builders.replace(truth, arms={n: builders.replace(a, quality=0.8 if n == "a" else 0.4)
                                          for n, a in truth.arms.items()})
    got = loop(truth).play()
    assert got[-1]["stop"]["verdict"] == "keep" and set(purposes(got)) == {"search"}


def test_a_gain_that_is_not_there_on_the_held_back_tasks_is_not_adopted():
    """A candidate that is better on the search tasks alone."""
    truth = four()
    arms = {**truth.arms, "c": builders.replace(truth.arms["c"], tasks=dict.fromkeys(HELD, -0.35))}
    one = loop(builders.replace(truth, arms=arms))
    got = one.play()
    assert "held_back" in purposes(got)
    seen = one.look()
    assert got[-1]["stop"]["verdict"] != "adopt" or got[-1]["stop"]["candidate"] != "c"
    assert goals.sure(seen.engine, seen.experiment, "c", tasks=list(HELD)) < 0.95


def test_the_next_one_that_qualifies_is_tried_when_the_first_does_not_pass():
    truth = four(best=0.8)
    arms = {**truth.arms, "c": builders.replace(truth.arms["c"], tasks=dict.fromkeys(HELD, -0.6)),
            "d": builders.replace(truth.arms["d"], quality=0.78)}
    tried = []
    for seed in range(3):
        one = loop(builders.replace(truth, arms=arms), plan({"runs": 200}), seed)
        got = one.play()
        tried.append([tuple(dict.fromkeys(r["arm"] for r in a["runs"])) for a in got if a["runs"] and
                      a["runs"][0]["purpose"] == "held_back"])
        assert (got[-1]["stop"]["candidate"] != "c") or got[-1]["stop"]["verdict"] != "adopt"
    assert any(("d", ) in t or ("a", "d") in t for t in tried)


def test_with_no_base_the_best_and_the_next_one_run_and_the_claim_names_both():
    one = loop(four(base=False))
    got = one.play()
    last, stop, seen = got[-2]["runs"], got[-1]["stop"], one.look()
    assert last[0]["purpose"] == "held_back" and "c" in {r["arm"] for r in last}
    arms = sorted({r["arm"] for r in last})
    assert len(arms) == 2 and len(last) == 2 * len({r["pair"] for r in last})
    assert (stop["verdict"], stop["candidate"]) == ("best", "c")
    assert stop["claim"].endswith(f", where {arms[0]} and {arms[1]} ran") and "held back" in stop["claim"]
    rank = goals.order(seen.experiment.goal)
    assert set(arms) >= {min(one.truth.arms, key=lambda n: rank(seen.engine, n))}


def test_a_budget_that_does_not_hold_the_last_runs_says_so():
    one = loop(given=plan({"runs": 5}, min_runs=1, sure=0.6))
    got = one.play()
    stop = got[-1]["stop"]
    assert set(purposes(got)) == {"search"} and stop["verdict"] == "undecided"
    assert stop["grounds"].startswith((policy.NOT_HELD, policy.SPENT)) and one.look().state.made() <= 5


def test_a_stopped_loop_is_asked_for_the_rest_of_the_last_runs():
    whole = loop().play()
    one = loop()
    for answer in whole[:-2]:
        one.make(one.ask()["runs"])
    runs = one.ask()["runs"]
    assert runs == whole[-2]["runs"]
    for i in range(0, len(runs) - 1, 4):
        one.make(runs[i:i + 4])
        rest = one.ask()
        assert rest["action"] == ("run" if i + 4 < len(runs) else "stop") and keys(rest["runs"]) == keys(runs[i + 4:])
    one.make(runs[i + 4:])
    assert one.ask()["stop"] == whole[-1]["stop"]


def test_the_last_runs_are_waited_for_and_taken_as_others_are():
    one = loop()
    while (answer := one.ask())["runs"][0]["purpose"] == "search":
        one.make(answer["runs"])
    line = answers.take_line(answer, by="ana", at=testing.AT, now=answer["as_of"], writer="w")
    one.put(line)
    assert one.ask()["action"] == "wait"
    said = one.make(line["runs"], scores=False)
    waits = one.ask()
    assert waits["action"] == "wait" and set(waits["wait"]["blocking"]) == {r["id"] for r in line["runs"]}
    one.put(*said)
    assert one.ask()["stop"]["verdict"] == "adopt"


@pytest.mark.parametrize("given", [plan({"runs": 400}, usd_per_point=2e4), plan()])
def test_a_held_back_run_that_fails_is_tried_again_where_the_budget_holds_it(given):
    one = loop(given=given)
    while (answer := one.ask())["runs"][0]["purpose"] == "search":
        one.make(answer["runs"])
    one.fail(answer["runs"][0])
    one.make(answer["runs"][1:])
    again = one.ask()
    if again["action"] == "run":
        assert [r["replaces"] for r in again["runs"]] == [answer["runs"][0]["id"]]
        assert again["runs"][0]["purpose"] == "held_back"
        one.make(again["runs"])
    else:
        assert again["budget"]["runs_left"] == 0 and given.budget == {"runs": 100}
    assert one.ask()["stop"]["verdict"] == "adopt"


def test_with_held_back_use_none_the_held_back_tasks_are_never_run():
    one = loop(given=plan(held_back_use="none"))
    got = one.play()
    assert set(purposes(got)) == {"search"} and got[-1]["stop"]["verdict"] == "adopt"
    assert "search task" in got[-1]["stop"]["claim"]


def test_held_back_tasks_and_dollars_for_a_point_end_the_search_and_then_come_the_last_runs():
    one = loop(given=plan({"runs": 400}, usd_per_point=2e4))
    got = one.play()
    assert purposes(got)[-1] == "held_back" and got[-1]["stop"]["verdict"] == "adopt"
    assert one.look().state.made() < 300  # it did not use the budget up
    assert got[-2]["value"] == {"usd": None, "why": policy.CHECK}


def test_a_verdict_that_was_acted_on_stands():
    one = loop()
    got = one.play()
    one.act("adopt", got[-1])
    assert one.ask()["stop"]["verdict"] == "adopt" and one.ask()["numbers"]["decision"]
