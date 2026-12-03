"""The last runs on the held back tasks (D18): when they come, what they are, and what the verdict then says."""

import inspect
from collections import Counter

import pytest
from decide_ways import Loop, join, keys

from loopmath.contracts import answers, builders, goals, testing
from loopmath.decide import Policy, held, policy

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


def test_what_is_kept_and_the_look_at_the_end_read_one_line(monkeypatch):
    """Which candidate qualifies is asked while the search goes on, for what to keep, and at its end, for the last
    runs. Both ask with the looks of the one look at the verdict, so both read the line that the verdict reads."""
    asked, real = [], goals.wants_held_back

    def wants(engine, experiment, state, looks=None):
        asked.append((inspect.currentframe().f_back.f_code.co_name, looks))
        return real(engine, experiment, state, looks=looks)

    monkeypatch.setattr(goals, "wants_held_back", wants)
    got = loop().play()
    assert {who for who, _ in asked} == {"kept", "_end"}
    assert {looks for _, looks in asked} == {answers.looks_of(got[-1]["stop"])}
    assert answers.looks_of(got[-1]["stop"]) == held.LOOKS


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
    truth = four(best=0.8, run_sd=0.0, cost_sd=0.0, judges={"j1": builders.Reader()})
    arms = {**truth.arms, "c": builders.replace(truth.arms["c"], tasks=dict.fromkeys(HELD, -0.6)),
            "d": builders.replace(truth.arms["d"], quality=0.78)}
    # Both candidates qualify on the same measured search tasks. Buying more search evidence is worth less
    # than its price, so the remaining budget can test both of them on held-back tasks.
    one = loop(builders.replace(truth, arms=arms), plan({"runs": 200}, usd_per_point=0.01))
    one.make([{"id": f"r-{arm}-{task}-{rep}", "arm": arm, "task_id": task, "pair": f"{task}#{rep}"}
              for rep in (1, 2) for task in TASKS for arm in arms])
    got = one.play()
    assert purposes(got) == ["held_back", "held_back"]
    assert [{r["arm"] for r in a["runs"]} for a in got[:-1]] == [{"a", "c"}, {"d"}]
    assert (got[-1]["stop"]["verdict"], got[-1]["stop"]["candidate"]) == ("adopt", "d")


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


def to_the_last_runs(one):
    """Play the search. Returns the first answer that hands out last runs."""
    while (answer := one.ask())["runs"][0]["purpose"] == "search":
        one.make(answer["runs"])
    return answer


@pytest.mark.parametrize("scored", [(), ("h1",), HELD])
def test_with_no_base_the_verdict_is_read_where_both_have_a_score(scored):
    """The one that c runs beside fails on every other held back task, as often as it is tried."""
    one = loop(four(base=False), plan({"runs": 400}))
    answer = to_the_last_runs(one)
    (other,) = {r["arm"] for r in answer["runs"]} - {"c"}
    while answer["action"] == "run":
        for run in answer["runs"]:
            assert run["purpose"] == "held_back"
            one.make([run]) if run["arm"] == "c" or run["task_id"] in scored else one.fail(run)
        answer = one.ask()
    stop, seen = answer["stop"], one.look()
    if not scored:
        assert stop["verdict"] == "undecided" and stop["grounds"].startswith(policy.MADE)
        assert "held back" not in stop["claim"] and "ran" not in stop["claim"]
        return
    sure = goals.sure(seen.engine, seen.experiment, "c", tasks=list(scored))
    assert (stop["verdict"] == "best") == (sure >= stop["line"])
    if stop["verdict"] == "best":
        some = "" if scored == HELD else "1 of "
        assert stop["sure"] == sure and stop["candidate"] == "c"
        assert stop["claim"] == f"{some}the 3 held back tasks of the experiment, where {min('c', other)} and " \
                                f"{max('c', other)} ran"


def test_with_no_base_the_pair_is_the_one_that_was_taken_also_when_its_runs_are_here():
    """A runner records a run with its id, and the marks that a person writes. The take still says which two ran."""
    one = loop(four(base=False))
    answer = to_the_last_runs(one)
    assert len(answer["runs"]) == 48
    line = answers.take_line(answer, by="ana", at=testing.AT, now=answer["as_of"], writer="w")
    one.put(line)
    one.make([{**run, "chosen": {"by": "plan", "p": None, "predicted": None}} for run in line["runs"]])
    pair = {r["arm"] for r in line["runs"]}
    stop, seen = one.ask()["stop"], one.look()
    sure = goals.sure(seen.engine, seen.experiment, "c", tasks=list(HELD))
    assert (stop["verdict"], stop["candidate"]) == ("best", "c") and stop["sure"] == sure >= stop["line"]
    assert stop["claim"].endswith(f", where {min(pair)} and {max(pair)} ran") and len(pair) == 2
    one.act("overrule", None, target=line["id"])  # then nothing says it
    answer = one.ask()
    assert answer["action"] == "run" or answer["stop"]["verdict"] != "best"


def test_with_no_base_a_score_of_its_own_is_no_last_run():
    """Somebody ran c on the held back tasks before it was asked for. The one that it must run beside runs there first."""
    asked = to_the_last_runs(loop(four(base=False)))["runs"]
    (other,) = {r["arm"] for r in asked} - {"c"}
    one = loop(four(base=False))
    for run in asked:
        if run["arm"] == "c":
            one.make([{**run, "chosen": {"by": "person", "p": None, "predicted": None}}])
    answer = to_the_last_runs(one)
    assert {r["arm"] for r in answer["runs"]} == {other}
    one.make(answer["runs"])
    stop = one.play()[-1]["stop"]
    assert (stop["verdict"], stop["candidate"]) == ("best", "c")
    assert stop["claim"] == f"the 3 held back tasks of the experiment, where {min('c', other)} and {max('c', other)} ran"


CHEAP = {"a": (0.5, 1.0), "b": (0.9, 1.0), "c": (0.5, 100.0)}


def three(prices=CHEAP, **more):
    arms = {n: builders.Arm(q, usd, {"prompt": n}, base=n == "a", cost_hint_usd=usd) for n, (q, usd) in prices.items()}
    return builders.Truth(arms, {**TASKS, "h1": -0.05, "h2": 0.0, "h3": 0.05}, cost_sd=0.0, **more)


def test_what_is_kept_for_the_last_runs_leaves_the_search_its_least_number_of_runs():
    """Six pairs of the search and three of the last runs cost 18 dollars, and one run of the dearest candidate 100."""
    one = loop(three(), plan({"runs": 400, "usd": 20.0}))
    got = one.play()
    made = Counter(r["purpose"] for a in got[:-1] for r in a["runs"])
    assert made["search"] == 12 and made["held_back"] >= 6 and one.look().state.spent.usd <= 20.0
    assert (got[-1]["stop"]["verdict"], got[-1]["stop"]["candidate"]) == ("adopt", "b")


LATER = {"a": (0.5, 1.0), "b": (0.3, 1.0), "c": (0.95, 1.0), "d": (0.5, 100.0)}


@pytest.mark.parametrize("prices,usd", [(LATER, 26.0), ({**LATER, "b": (0.55, 1.0)}, 26.0)])
def test_what_is_kept_is_for_a_pair_that_can_still_get_a_verdict(prices, usd):
    """Six runs of a and of b, then six of c and six last runs cost 24 dollars. No run of d fits."""
    one = loop(three(prices), plan({"runs": 400, "usd": usd}))
    got = one.play()
    seen, made = one.look(), Counter(r["purpose"] for a in got[:-1] for r in a["runs"])
    assert {n: goals.own_runs(seen.engine, n) >= 6 for n in prices} == {"a": True, "b": True, "c": True, "d": False}
    assert made["held_back"] >= 6 and seen.state.spent.usd <= usd
    assert (got[-1]["stop"]["verdict"], got[-1]["stop"]["candidate"]) == ("adopt", "c")


@pytest.mark.parametrize("best,made", [(0.95, (30, 30)), (0.2, (48, 12))])
def test_half_is_kept_for_one_that_qualifies_and_before_that_the_others_get_their_least_runs(best, made):
    """Three runs of each of the eight, and then the other three of a and of b. When b qualifies, its last runs are not
    given up for a try of the others. When it does not, they get three more runs each, and the rest is for last runs."""
    arms = {n: (best if n == "b" else 0.2, 1.0) for n in "abcdefgh"}
    one = loop(three(arms), plan({"runs": 60}))
    got = one.play()
    seen, had = one.look(), Counter(r["purpose"] for a in got[:-1] for r in a["runs"])
    assert had["search"] == made[0] and had["held_back"] in (0, made[1])
    assert {min(6, goals.own_runs(seen.engine, n)) for n in "cdefgh"} == {3 if best > 0.2 else 6}
    assert best == 0.2 or (got[-1]["stop"]["verdict"], had["held_back"]) == ("adopt", 30)


@pytest.mark.parametrize("budget", [{"runs": 14}, {"runs": 400, "usd": 14.0}])
def test_a_budget_that_does_not_hold_a_verdict_is_searched_to_its_end(budget):
    """Two candidates need twelve runs of the search and six last runs. With fewer, nothing is kept."""
    one = loop(three({n: CHEAP[n] for n in "ab"}), plan(budget))
    got = one.play()
    assert one.look().state.made() >= 12 and set(purposes(got)) == {"search"}
    assert got[-1]["stop"]["verdict"] == "undecided"


DOLLARS = plan({"runs": 400}, usd_per_point=2e4, min_runs=3)  # the search ends by value and leaves a lot of runs


@pytest.mark.parametrize("given,made", [(DOLLARS, False), (DOLLARS, True), (plan(), False)])
def test_a_candidate_that_joins_when_the_search_is_over_gets_its_least_number_of_runs(given, made):
    """Before the last runs of another, and also after them, as long as the budget holds its runs."""
    one = loop(given=given)
    answer = to_the_last_runs(one)
    if made:
        one.make(answer["runs"])
        assert one.ask()["stop"]["verdict"] == "adopt"
    join(one, "late", builders.Arm(0.95, 1.0, {"prompt": "late"}))
    least = one.look().experiment.min_runs
    while (own := goals.own_runs(one.look().engine, "late")) < least:
        runs = one.ask()["runs"]
        assert {r["arm"] for r in runs} == {"late"} and {r["purpose"] for r in runs} == {"search"}
        one.make(runs)
    assert own == least
    stop = one.play()[-1]["stop"]
    assert stop["verdict"] == "adopt" and stop["candidate"] in ("c", "late")
    assert "held back" in stop["claim"]


@pytest.mark.parametrize("dear", ["late1", "late2"])
def test_one_that_joined_and_fits_gets_its_least_runs_beside_one_that_does_not(dear):
    """What is kept for c, which qualifies, leaves the six runs of the one and not those of the other."""
    one = loop(four(cost_sd=0.0), plan({"runs": 400, "usd": 100.0}))
    to_the_last_runs(one)
    cheap = {"late1": "late2", "late2": "late1"}[dear]
    for name, usd in {dear: 30.0, cheap: 1.0}.items():
        join(one, name, builders.Arm(0.5, usd, {"prompt": name}, cost_hint_usd=usd))
    while goals.own_runs(one.look().engine, cheap) < 6:
        runs = one.ask()["runs"]
        assert {r["arm"] for r in runs} == {cheap}
        one.make(runs)
    stop = one.play()[-1]["stop"]
    assert (stop["verdict"], stop["candidate"]) == ("adopt", "c") and "held back" in stop["claim"]


def test_a_candidate_that_joins_when_the_budget_is_used_up_is_not_waited_for():
    one = loop(given=plan({"runs": 400}))
    one.make(to_the_last_runs(one)["runs"])
    join(one, "late", builders.Arm(0.95, 1.0, {"prompt": "late"}))
    answer = one.ask()
    assert (answer["stop"]["verdict"], answer["stop"]["candidate"]) == ("adopt", "c")
    assert answer["budget"]["runs_left"] < one.look().experiment.min_runs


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


@pytest.mark.parametrize("given", [DOLLARS, plan()])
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
    one = loop(given=DOLLARS)
    got = one.play()
    assert purposes(got)[-1] == "held_back" and got[-1]["stop"]["verdict"] == "adopt"
    assert one.look().state.made() < 300  # it did not use the budget up
    assert got[-2]["value"] == {"usd": None, "why": policy.CHECK}


def test_a_verdict_that_was_acted_on_stands():
    one = loop()
    got = one.play()
    one.act("adopt", got[-1])
    assert one.ask()["stop"]["verdict"] == "adopt" and one.ask()["numbers"]["decision"]
