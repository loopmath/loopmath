"""What a goal means and when there is a verdict, on beliefs written by hand."""

import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest

from loopmath.contracts import error_rates, goals
from loopmath.contracts import state as st
from loopmath.contracts.testing import an_experiment


class Hand:
    """A belief that is a list of draws. `q` and `c`: candidate name -> values, repeated as often as they are asked for.
    `held`: the same for the held back tasks."""

    name, fit_kind = "hand", "normal"

    def __init__(self, q, c=None, held=None, runs=20, priced=None, price=1.0, keys=None):
        self.of = {"search": (q, c or {n: [1.0] for n in q}), "held": held or (q, c or {n: [1.0] for n in q})}
        self.runs_of = runs if isinstance(runs, dict) else dict.fromkeys(q, runs)
        self.priced = priced if isinstance(priced, dict) else (self.runs_of if priced is None else
                                                               dict.fromkeys(q, priced))
        self.price, self.fits = price, None
        self.design = SimpleNamespace(key_of=lambda n: (keys or {}).get(n, n), keys=tuple(q))

    def draws(self, keys, n, rng, tasks=None):
        q, c = self.of["held" if tasks is not None else "search"]
        wide = lambda of: np.column_stack([np.resize(np.asarray(of[k], float), n) for k in keys])  # noqa: E731
        return wide(q), wide(c)

    def q(self, keys, tasks=None):
        return np.array([np.mean(self.of["search"][0][k]) for k in keys])

    def c(self, keys, tasks=None):
        return np.array([np.mean(self.of["search"][1][k]) for k in keys])

    def support(self, key):
        return {"runs": self.runs_of[key], "own_runs": self.runs_of[key], "own_priced_runs": self.priced[key],
                "prior_only": not self.runs_of[key]}

    def plan_price(self, keys):
        return [self.price for _ in keys]

    def misfit(self, key):
        return self.fits


def test_the_words_of_a_goal_hold_every_digit_the_right_direction_and_a_number_as_written():
    """Asked for by lane `experiment`: a cap of 1234567.89 read 1.23457e+06, and with a score for which lower is better
    the goal read "a higher errors than old"."""
    capped = goals.describe_goal(names("old", "new", cost_cap_usd=1234567.89))
    assert capped.endswith("no more than 1234567.89 USD a run")
    errors = [{"name": "errors", "scale": "linear", "range": [0, 10], "better": "lower"}]
    judge = [{"id": "j1", "by": "model", "score": "errors"}]
    for goal, words in (({"kind": "best_under_cost"}, "a higher quality in errors than old"),
                        ({"kind": "cheapest_within_margin", "margin": 1},
                         "a lower cost than old, with quality in errors at most 0.1 lower (on 0 to 1)")):
        found = an_experiment(goal={"score": "errors", **goal}, scoring=errors, judges=judge)
        assert goals.describe_goal(found) == words
    margin = names("old", "new", kind="cheapest_within_margin", margin=0.1)
    assert goals.describe_goal(margin, {"margin": "0.10"}) == \
        "a lower cost than old, with quality at most 0.10 lower (on 0 to 1)"
    assert goals.describe_goal(margin, {}) == goals.describe_goal(margin)


def names(*given, base="old", **goal):
    return an_experiment(candidates=[{"name": n, "base": n == base} for n in given],
                         goal={"kind": "best_under_cost", "score": "quality", **goal})


def empty(experiment, spent=0.0, runs=0):
    state = st.LoopState(experiment.id, {})
    state.spent.runs_usd = spent
    for i in range(runs):
        state.counted[f"r-{i}"] = st.Counted(True, (st.OWN,))
    return state


def says(experiment, engine, **more):
    found = goals.verdict(engine, experiment, empty(experiment), **more)
    return None if found is None else (found.verdict, found.candidate)


UP, DOWN, EVEN = [0.9], [0.1], [0.5]


def test_adopt_the_one_that_is_better():
    exp = names("old", "new")
    assert says(exp, Hand({"old": EVEN, "new": UP})) == ("adopt", "new")
    assert says(exp, Hand({"old": EVEN, "new": DOWN})) == ("keep", "old")
    assert says(exp, Hand({"old": EVEN, "new": UP + DOWN})) is None


ONE = goals.Looks(1, 1)  # the only look of an experiment: the lowest line of the table


def test_the_line():
    exp = names("old", "new")
    almost = Hand({"old": EVEN, "new": UP * 94 + DOWN * 6})
    assert says(exp, almost, looks=ONE) is None and goals.sure(almost, exp, "new") == pytest.approx(0.94, abs=0.005)
    assert says(exp, Hand({"old": EVEN, "new": UP * 96 + DOWN * 4}), looks=ONE) == ("adopt", "new")
    lower = an_experiment(sure=0.9)
    assert goals.line_for(lower) == goals.line_for(lower, ONE) == 0.9 and goals.line_for(exp, ONE) == 0.95


def test_25_candidates_that_each_win_alone_in_one_draw_of_25():
    others = [f"c{i}" for i in range(24)]
    draws = {"old": EVEN} | {n: [0.9 if j == i else 0.1 for j in range(24)] for i, n in enumerate(others)}
    exp, engine = names("old", *others), Hand(draws)
    assert all(goals.sure(engine, exp, n) < 0.05 for n in others)
    assert goals.sure_none(engine, exp) == 0.0 and says(exp, engine) is None
    null = Hand({"old": EVEN} | dict.fromkeys(others, DOWN))
    assert goals.sure_none(null, exp) == 1.0 and says(exp, null) == ("keep", "old")


def test_keep_needs_the_runs_of_the_base_and_of_every_candidate():
    exp = names("old", "new", "newer")
    q = {"old": EVEN, "new": DOWN, "newer": DOWN}
    assert says(exp, Hand(q, runs={"old": 6, "new": 6, "newer": 6})) == ("keep", "old")
    for short in q:
        assert says(exp, Hand(q, runs={"old": 6, "new": 6, "newer": 6, short: 5})) is None


def test_adopt_needs_the_runs_of_the_base_and_of_that_candidate_alone():
    exp = names("old", "new", "newer")
    q = {"old": EVEN, "new": UP, "newer": DOWN}
    assert says(exp, Hand(q, runs={"old": 6, "new": 6, "newer": 0})) == ("adopt", "new")
    assert says(exp, Hand(q, runs={"old": 5, "new": 6, "newer": 6})) is None
    assert says(exp, Hand(q, runs={"old": 6, "new": 5, "newer": 6})) is None


def test_of_several_the_order_picks():
    q = {"old": EVEN, "new": [0.8], "newer": [0.9]}
    c = {"old": [1.0], "new": [0.4], "newer": [0.7]}
    assert says(names("old", "new", "newer"), Hand(q, c)) == ("adopt", "newer")
    assert says(names("old", "new", "newer", kind="cheapest_within_margin", margin=0.1), Hand(q, c)) == ("adopt", "new")
    accepted = names("old", "new", "newer", kind="cost_per_accepted", accept_at=1)
    assert says(accepted, Hand(q, c)) == ("adopt", "new")


@pytest.mark.parametrize("kind, q, c, meets", [
    ({"kind": "best_under_cost"}, 0.6, 9.0, True), ({"kind": "best_under_cost"}, 0.5, 0.1, False),
    ({"kind": "best_under_cost"}, 0.6, math.nan, True),
    ({"kind": "best_under_cost", "cost_cap_usd": 1.0}, 0.6, 1.0, True),
    ({"kind": "best_under_cost", "cost_cap_usd": 1.0}, 0.6, 1.1, False),
    ({"kind": "best_under_cost", "cost_cap_usd": 1.0}, 0.6, math.nan, False),
    ({"kind": "cheapest_within_margin", "margin": 0.1}, 0.4, 0.9, True),
    ({"kind": "cheapest_within_margin", "margin": 0.1}, 0.3, 0.9, False),
    ({"kind": "cheapest_within_margin", "margin": 0.1}, 0.9, 1.0, False),
    ({"kind": "cheapest_within_margin", "margin": 0.1}, 0.9, math.nan, False),
    ({"kind": "cost_per_accepted", "accept_at": 1}, 0.6, 1.1, True),
    ({"kind": "cost_per_accepted", "accept_at": 1}, 0.4, 0.9, False),
    ({"kind": "cost_per_accepted", "accept_at": 1}, 0.0, 0.0, False),
    ({"kind": "cost_per_accepted", "accept_at": 1}, 0.9, math.nan, False),
])
def test_what_a_goal_means(kind, q, c, meets):
    goal = names("old", "new", **kind).goal
    assert bool(goals.meets(goal, q, c, 0.5, 1.0)) is meets


def test_with_no_base_the_verdict_is_best():
    exp = names("one", "two", base=None)
    assert says(exp, Hand({"one": EVEN, "two": UP})) == ("best", "two")
    assert says(exp, Hand({"one": UP + DOWN, "two": DOWN + UP})) is None
    assert goals.sure_none(Hand({"one": EVEN, "two": UP}), exp) is None, "nothing is kept"
    cheap = names("one", "two", base=None, kind="cheapest_within_margin", margin=0.1)
    assert says(cheap, Hand({"one": [0.85], "two": UP}, {"one": [1.0], "two": [2.0]})) == ("best", "one")
    assert says(cheap, Hand({"one": [0.75], "two": UP}, {"one": [1.0], "two": [2.0]})) == ("best", "two")


@pytest.mark.parametrize("goal", [{"cost_cap_usd": 2.0}, {"kind": "cheapest_within_margin", "margin": 0.1},
                                  {"kind": "cost_per_accepted", "accept_at": 1}])
def test_a_cost_that_is_not_known_gives_no_verdict_under_a_goal_that_reads_it(goal):
    exp = names("old", "new", **goal)
    q, c = {"old": EVEN, "new": UP}, {"old": [1.0], "new": [0.5]}
    assert says(exp, Hand(q, c)) == ("adopt", "new")
    for without in ({"old": 20, "new": 0}, {"old": 0, "new": 20}, {"old": 0, "new": 0}):
        engine = Hand(q, c, priced=without)
        assert goals.sure(engine, exp, "new") is None and goals.sure_none(engine, exp) is None
        assert says(exp, engine) is None
        found = goals.verdict(engine, exp, empty(exp), ended="the policy ends it")
        assert found.verdict == "undecided" and found.sure is None
        assert any(text.startswith("cost") for text in found.not_checked) and "cost" not in found.checked


@pytest.mark.parametrize("goal", [{"cost_cap_usd": 10.0}, {"kind": "cheapest_within_margin", "margin": 0.1},
                                  {"kind": "cost_per_accepted", "accept_at": 1}])
def test_with_no_base_none_is_best_while_one_of_unknown_cost_could_be(goal):
    exp = names("one", "two", base=None, **goal)
    c = {"one": [0.01], "two": [math.nan]}
    open_ = Hand({"one": [0.10], "two": [0.99]}, c, priced={"one": 20, "two": 0})
    assert says(exp, open_) is None
    found = goals.verdict(open_, exp, empty(exp), ended="no more")
    assert found.verdict == "undecided" and not found.sure and "cost" in " ".join(found.not_checked)
    with_it = Hand({"one": [0.10], "two": [0.99]}, {"one": [0.01], "two": [0.02]})
    assert says(exp, with_it)[0] == "best"


def test_with_no_base_one_of_unknown_cost_that_cannot_win_stops_nothing():
    exp = names("one", "two", base=None, cost_cap_usd=10.0)
    worse = Hand({"one": [0.99], "two": [0.10]}, {"one": [0.01], "two": [math.nan]}, priced={"one": 20, "two": 0})
    assert says(exp, worse) == ("best", "one")


def test_a_hint_or_the_price_of_another_is_no_evidence():
    exp = names("old", "new", "newer", cost_cap_usd=2.0)
    engine = Hand({"old": EVEN, "new": DOWN, "newer": UP}, priced={"old": 20, "new": 20, "newer": 0}, price=1.0)
    assert says(exp, engine) is None


def test_under_a_goal_with_no_cost_in_it_dollars_change_nothing():
    exp = names("old", "new")
    q = {"old": EVEN, "new": UP * 97 + DOWN * 3}
    with_usd, without = Hand(q), Hand(q, {"old": [math.nan], "new": [math.nan]}, priced=0, price=None)
    one, two = (goals.verdict(e, exp, empty(exp), looks=ONE) for e in (with_usd, without))
    assert (one.verdict, one.candidate, one.sure, one.claim) == (two.verdict, two.candidate, two.sure, two.claim)
    assert two.verdict == "adopt" and any("cost" in t for t in two.not_checked)


def test_twins_share_their_draws():
    exp = names("one", "two", "three", base=None)
    engine = Hand({"k": UP, "three": DOWN}, keys={"one": "k", "two": "k"})
    assert goals.sure(engine, exp, "one") == goals.sure(engine, exp, "two") == 1.0


def test_the_same_belief_gives_the_same_numbers():
    exp = names("old", "new")
    engine = Hand({"old": EVEN, "new": UP * 90 + DOWN * 10})
    assert goals.sure(engine, exp, "new") == goals.sure(engine, exp, "new")


# When it cannot go on.


def test_what_is_left_of_the_budget():
    exp = an_experiment(budget={"runs": 10, "usd": 5})
    for runs, usd, word in ((8, 0, None), (9, 0, "undecided"), (0, 3.0, None), (0, 3.5, "undecided")):
        found = goals.verdict(Hand({"old": EVEN, "new": UP + DOWN}), exp, empty(exp, usd, runs))
        assert (found and found.verdict) == word
        if found:
            assert found.candidate == "new" and found.sure == pytest.approx(0.5, abs=0.01) and "budget" in found.grounds
    nothing = goals.verdict(Hand({"old": EVEN, "new": UP + DOWN}, price=None), exp, empty(exp, 4.99))
    assert nothing is None, "a price that cannot be planned does not end it"


def test_what_an_answer_shows_as_left_takes_off_what_a_taken_run_was_planned_to_cost():
    exp = an_experiment(budget={"runs": 10, "usd": 5})
    engine = Hand({"old": EVEN, "new": UP + DOWN}, price=0.4)

    def take(ident, runs, numbers=None, usd=None):
        return {"id": ident, "did": "take", "runs": [{"id": run, "arm": arm} for run, arm in runs],
                "answer": {"numbers": numbers or {}, "price_usd": {"usd": usd}}}

    state = empty(exp, spent=1.0)
    state.decisions = [take("d-1", [("r-1", "old"), ("r-2", "new")], {"planned_usd": {"old": 0.5, "new": 0.75}}),
                       take("d-2", [("r-3", "old"), ("r-4", "new")], usd=1.0),  # says only what both cost together
                       take("d-3", [("r-5", "new")]),  # says no price: as of now, 0.4
                       take("d-4", [("r-6", "old")], usd=2.0),  # was overruled, so it holds nothing
                       {"id": "d-5", "did": "adopt", "candidate": "new"}]
    state.takes = st.Takes(held={("k", run, None): [run] for run in ("r-1", "r-2", "r-3", "r-4", "r-5")})
    assert goals.left(exp, state)["usd_left"] == 4.0
    assert goals.taken_usd(exp, engine, state) == pytest.approx(0.5 + 0.75 + 0.5 + 0.5 + 0.4)
    assert goals.taken_usd(exp, None, state) == pytest.approx(0.5 + 0.75 + 0.5 + 0.5)
    shown = goals.left_with_takes(exp, engine, state)
    assert shown == {**goals.left(exp, state), "usd_left": pytest.approx(4.0 - 2.65)}
    state.runs["r-2"] = object()  # the run is here: what it cost is among what was spent
    assert goals.left_with_takes(exp, engine, state)["usd_left"] == pytest.approx(4.0 - 1.9)
    state.spent.runs_usd = 4.5
    assert goals.left_with_takes(exp, engine, state)["usd_left"] == 0.0, "never below nothing"
    free = an_experiment(budget={"runs": 10})
    assert goals.left_with_takes(free, engine, state) == goals.left(free, state)
    assert goals.left(free, state)["usd_left"] is None
    nothing_taken = empty(exp, spent=1.0)
    assert goals.left_with_takes(exp, engine, nothing_taken) == goals.left(exp, nothing_taken)


def test_a_verdict_comes_before_the_budget_and_before_an_ending():
    exp = an_experiment(budget={"runs": 10, "usd": 5})
    engine = Hand({"old": EVEN, "new": UP})
    assert goals.verdict(engine, exp, empty(exp, 99, 99), ended="no more").verdict == "adopt"


def test_an_ending_is_in_the_grounds():
    exp = names("old", "new")
    found = goals.verdict(Hand({"old": EVEN, "new": UP + DOWN}), exp, empty(exp), ended="nothing is worth its price")
    assert found.verdict == "undecided" and "nothing is worth its price" in found.grounds


# Held back tasks.


def held(**more):
    return an_experiment(tasks={"ids": ["t1", "t2", "t3"], "held_back": ["t3"]}, **more)


def ran(exp, *arms):
    state = empty(exp)
    for arm in arms:
        ident = f"r-{arm}"
        state.runs[ident] = st.Run(ident, arm, "t3", "t3#1")
        state.filler[(arm, "t3", "t3#1")] = ident
        state.scored |= {ident}
    return state


def test_the_held_back_tasks_come_last():
    exp = held()
    good = Hand({"old": EVEN, "new": UP})
    assert goals.wants_held_back(good, exp, empty(exp)) == "new" and goals.verdict(good, exp, empty(exp)) is None
    assert goals.verdict(good, exp, ran(exp, "new")) is None
    found = goals.verdict(good, exp, ran(exp, "old", "new"))
    assert found.verdict == "adopt" and "held back tasks" in found.checked and "held back" in found.claim
    assert goals.wants_held_back(good, exp, ran(exp, "old", "new")) is None


def test_held_back_runs_with_no_score_are_no_check():
    exp, good = held(), Hand({"old": EVEN, "new": UP})
    for scored in ([], ["r-old"], ["r-new"]):
        state = ran(exp, "old", "new")
        state.scored, state.no_score = frozenset(scored), frozenset({"r-old", "r-new"} - set(scored))
        assert goals.verdict(good, exp, state) is None
        found = goals.verdict(good, exp, state, ended="no more")
        assert found.verdict == "undecided" and "held back tasks" not in found.checked
        assert any("held back" in text for text in found.not_checked)


def test_the_claim_names_the_held_back_tasks_that_were_scored():
    exp = an_experiment(tasks={"ids": ["t1", "t2", "t3", "t4"], "held_back": ["t3", "t4"]})
    good, state = Hand({"old": EVEN, "new": UP}), ran(exp, "old", "new")
    for arm in ("old", "new"):
        state.runs[f"q-{arm}"] = st.Run(f"q-{arm}", arm, "t4", "t4#1")
        state.filler[(arm, "t4", "t4#1")] = f"q-{arm}"
    state.no_score = frozenset({"q-old", "q-new"})
    found = goals.verdict(good, exp, state)
    assert found.verdict == "adopt" and "1 of the 2 held back tasks" in found.claim
    state.scored |= {"q-old", "q-new"}
    assert "1 of the 2" not in goals.verdict(good, exp, state).claim


def test_a_candidate_that_is_worse_on_the_held_back_tasks_is_not_adopted():
    exp = held()
    c = {"old": [1.0], "new": [1.0]}
    worse = Hand({"old": EVEN, "new": UP}, held=({"old": EVEN, "new": DOWN}, c))
    assert goals.verdict(worse, exp, ran(exp, "old", "new")) is None


def test_the_customer_may_leave_them_out():
    exp = held(held_back_use="none")
    found = goals.verdict(Hand({"old": EVEN, "new": UP}), exp, empty(exp))
    assert found.verdict == "adopt" and "held back tasks" in found.not_checked


def test_each_goal_says_what_it_is_in_the_numbers_the_code_reads():
    for goal, text in (({}, "a higher quality than old"), ({"cost_cap_usd": 0.5}, "0.5 USD"),
                       ({"kind": "cheapest_within_margin", "margin": 0.1}, "0.1 lower"),
                       ({"kind": "cost_per_accepted", "accept_at": 1}, "accepted result")):
        assert text in goals.describe_goal(names("old", "new", **goal))
        assert goals.describe_goal(names("one", "two", base=None, **goal)).startswith("the ")


# Looks, and the fit.


SOME_LOOKS = [goals.Looks(1, 1), goals.Looks(3, 8), goals.Looks(7, None), goals.Looks(30, 30)]


@pytest.mark.parametrize("looks", SOME_LOOKS)
def test_a_verdict_carries_the_looks_it_was_asked_with_and_the_line_they_give(looks):
    for exp in (names("old", "new"), names("one", "two", base=None), an_experiment(sure=0.9)):
        for q in (UP, EVEN, DOWN, UP * 93 + DOWN * 7, UP + DOWN):
            first, second = exp.names
            engine = Hand({first: EVEN, second: q})
            found = goals.verdict(engine, exp, empty(exp), ended="no more", looks=looks)
            assert found.looks == looks and found.line == goals.line_for(exp, looks)
            early = goals.verdict(engine, exp, empty(exp), looks=looks)
            assert early is None or (early.looks, early.line) == (found.looks, found.line)


def test_a_line_that_the_experiment_states_is_its_line_at_every_look():
    exp = an_experiment(sure=0.9)
    assert {goals.line_for(exp, looks) for looks in (None, *SOME_LOOKS)} == {0.9}
    engine = Hand({"old": EVEN, "new": UP * 93 + DOWN * 7})
    plain = goals.verdict(engine, exp, empty(exp))
    for looks in SOME_LOOKS:
        assert dataclasses.replace(goals.verdict(engine, exp, empty(exp), looks=looks), looks=None) == plain


def test_the_line_is_read_from_the_table_by_goal_candidates_and_planned_looks():
    table, rate = error_rates.LINES, f"{error_rates.ALPHA:g}"
    for kind, more in (("best_under_cost", {}), ("cheapest_within_margin", {"margin": 0.1}),
                       ("cost_per_accepted", {"accept_at": 1})):
        for row, size in enumerate(error_rates.CANDIDATES):
            exp = names("old", *[f"c{i}" for i in range(size - 1)], kind=kind, **more)
            for column, planned in enumerate(error_rates.LOOKS):
                assert goals.line_for(exp, goals.Looks(1, planned)) == table[kind][rate][row][column]
            # which look it is changes nothing: only how many are planned
            assert goals.line_for(exp, goals.Looks(8, 8)) == goals.line_for(exp, goals.Looks(1, 8))
            # with no looks, or with no plan, the line of the most looks the table holds
            assert goals.line_for(exp) == goals.line_for(exp, goals.Looks(7, None)) == table[kind][rate][row][-1]


def test_more_looks_can_turn_a_verdict_into_none():
    exp = names("old", "new")
    few, many = (goals.line_for(exp, goals.Looks(1, planned)) for planned in (1, 16))
    assert few < many
    share = round(100 * (few + many) / 2)  # how sure a belief is that lies between the two lines, in draws of 100
    engine = Hand({"old": EVEN, "new": UP * share + DOWN * (100 - share)})
    assert few <= goals.sure(engine, exp, "new") < many
    assert says(exp, engine, looks=goals.Looks(1, 1)) == ("adopt", "new")
    assert says(exp, engine, looks=goals.Looks(1, 16)) is None and says(exp, engine) is None
    late = goals.verdict(engine, exp, empty(exp), ended="no more", looks=goals.Looks(16, 16))
    assert (late.verdict, late.line) == ("undecided", many)


def test_a_fit_that_was_not_checked_is_listed():
    exp, engine = names("old", "new"), Hand({"old": EVEN, "new": UP})
    assert not any("fit" in text for text in goals.verdict(engine, exp, empty(exp)).not_checked)
    engine.fits = "not checked"
    found = goals.verdict(engine, exp, empty(exp))
    assert found.verdict == "adopt" and any(text.startswith("fit") for text in found.not_checked)
