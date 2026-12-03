"""What a block is worth, against enumerating every outcome of it, and the stop by value against brute force.

The enumeration takes nothing from the lookahead. A copy of the engine is given the outcome of every run, and the means it
then has say which candidate is picked. Outcomes are on a fine grid of standard normals, weighted by their density."""

import copy
import itertools

import numpy as np
import pytest
from decide_ways import Loop

from loopmath.contracts import builders, goals
from loopmath.contracts.state import RunRow
from loopmath.decide import search
from loopmath.decide.search import Search, blocks, dollars
from loopmath.decide.strategy import Block, Seen
from loopmath.decide.worth import LAST, Worth, normals

THREE = builders.Truth({"a": builders.Arm(0.5, 1.0, base=True), "b": builders.Arm(0.5, 0.7), "c": builders.Arm(0.5, 0.5)},
                       {"t1": -0.1, "t2": 0.0, "t3": 0.05, "t4": 0.1}, cost_sd=0.1)
NAMES, TASKS = list(THREE.arms), list(THREE.tasks)
NO_BASE = builders.replace(THREE, arms={n: builders.replace(a, base=False) for n, a in THREE.arms.items()})

GOALS = [({"kind": "best_under_cost"}, THREE), ({"kind": "best_under_cost", "cost_cap_usd": 0.8}, THREE),
         ({"kind": "cheapest_within_margin", "margin": 0.05}, THREE),
         ({"kind": "cheapest_within_margin", "margin": 0.05}, NO_BASE),
         ({"kind": "cost_per_accepted", "accept_at": 0.5}, THREE)]


def a_state(goal, truth=THREE, seed=0, made=(("a", "t1"), ("b", "t1"), ("c", "t1"), ("a", "t2"), ("b", "t2")), planned=(),
            **plan):
    """A search in its first runs. `planned`: keys that are taken."""
    loop = Loop(truth, builders.Plan(goal=goal, budget={"runs": 100}, more=plan), seed)
    for arm, task in made:
        loop.put(*builders.draw_run(truth, loop.plan, {"id": f"r-{arm}-{task}", "experiment": "exp-1", "arm": arm,
                                                       "task_id": task, "pair": f"{task}#1", "block_id": f"{task}#1",
                                                       "attempt": 1}, seed, 1).lines)
    look = loop.look()
    seen = Seen(look.experiment, look.engine, look.state)
    seen.pending = [(arm, task, f"{task}#9") for arm, task in planned]
    return seen


def grid(n, step):
    """Points and weights of a standard normal in `n` dimensions."""
    z = np.arange(-5.0, 5.0 + step / 2, step)
    at = np.array(list(itertools.product(z, repeat=n)))
    w = np.exp(-0.5 * (at ** 2).sum(axis=1))
    return at, w / w.sum()


STEP = {1: 0.01, 2: 0.1, 3: 0.25, 4: 0.4}


class Refits:
    """Gives the engine the outcomes of some runs, and says what it then believes of every candidate."""

    def __init__(self, seen, pairs):
        self.seen, self.pairs = seen, list(pairs)
        self.keys = [seen.key_of(n) for n in seen.names]
        params, cov = seen.engine._posterior()
        x = np.array([seen.engine._x(k, t) for k, t in self.pairs])
        self.mean, self.cov = x @ params, x @ cov @ x.T + seen.engine._planned_noise() * np.eye(len(self.pairs))

    def fit(self, outcomes):
        engine = copy.deepcopy(self.seen.engine)
        sd = np.sqrt(max(0.0, engine._planned_noise() - engine.noise ** 2))
        engine.add([RunRow(f"new-{i}", k, t, float(y), float(sd), None, None, True)
                    for i, ((k, t), y) in enumerate(zip(self.pairs, outcomes))])
        return engine.normal(self.keys)

    def means(self, step=None):
        """The candidates' means after every outcome of the grid, with the weight of each, and their covariance."""
        n = len(self.pairs)
        at, w = grid(n, step or STEP[n])
        outcomes = self.mean + at @ np.linalg.cholesky(self.cov).T
        start, cov = self.fit(self.mean)
        slope = np.array([self.fit(self.mean + np.eye(n)[i])[0] - start for i in range(n)])
        means = start + (outcomes - self.mean) @ slope
        for i in range(0, len(at), max(1, len(at) // 7)):  # the fit of an outcome is on that line
            assert np.allclose(self.fit(outcomes[i])[0], means[i], atol=1e-9)
        return means, w, cov


def picked(seen, means, cov):
    """What every candidate is worth as the pick, row by row: the best one is picked."""
    goal, keys = seen.experiment.goal, [seen.key_of(n) for n in seen.names]
    cost = np.asarray(seen.engine.c(keys), float)
    if goal.kind == "best_under_cost":
        low = np.asarray(seen.engine.c_interval(keys, 0.6)[0], float)
        under = np.ones(len(keys), bool) if goal.cost_cap_usd is None else low <= goal.cost_cap_usd
        return np.where(under, means, -np.inf)
    if goal.kind == "cost_per_accepted":  # as a verdict has it; with nothing accepted the dearest, and twenty times the
        now = goals._per_accepted(np.asarray(seen.engine.normal(keys)[0], float), cost)  # best of now at least
        each = goals._per_accepted(means, cost)
        finite = np.where(np.isfinite(each), each, 20.0 * now.min())
        return -np.where(np.isfinite(each), each, np.maximum(finite.max(axis=1)[:, None], 20.0 * now.min()))
    from scipy.stats import multivariate_normal, norm

    n = len(keys)
    if seen.base is not None:
        b = seen.names.index(seen.base)
        inside = [np.ones(len(means)) if k == b else norm.cdf(
            (means[:, k] - means[:, b] + goal.margin) / np.sqrt(cov[k, k] + cov[b, b] - 2 * cov[k, b])) for k in range(n)]
        return (cost[b] - cost) * np.array(inside).T
    inside = []
    for k in range(n):  # within the margin of every other one
        a = np.array([np.eye(n)[k] - np.eye(n)[j] for j in range(n) if j != k])
        inside.append(np.atleast_1d(multivariate_normal(np.zeros(n - 1), a @ cov @ a.T, allow_singular=True).cdf(
            means @ a.T + goal.margin)))
    return (cost.max() - cost) * np.array(inside).T


def enumerated(seen, pairs, step=None):
    """The gain of a block: what the pick after every outcome is worth, over what the pick of now is worth then."""
    planned = seen.pairs(seen.pending)
    step = step or STEP[len(planned) + len(pairs)]
    means, w, cov = Refits(seen, [*planned, *pairs]).means(step)
    after = picked(seen, means, cov)
    if not planned:
        now, at = seen.engine.normal([seen.key_of(n) for n in seen.names])
        old = np.broadcast_to(picked(seen, np.asarray(now)[None], np.asarray(at)).argmax(axis=1), len(w))
    else:  # the pick is made again when the planned runs are in: they come first in the grid
        mid, _, at = Refits(seen, planned).means(step)
        each = len(w) // len(mid)
        old = np.repeat(picked(seen, mid, at).argmax(axis=1), each)
    return float(w @ (after.max(axis=1) - after[np.arange(len(w)), old]))


def some_blocks(seen):
    key = {n: seen.key_of(n) for n in seen.names}
    return [[(key["b"], "t1")], [(key["c"], "t3")], [(key["a"], "t4"), (key["c"], "t4")],
            [(key[n], "t3") for n in NAMES], [(key[n], "t2") for n in NAMES], [(key["c"], t) for t in TASKS]]


@pytest.mark.parametrize("goal,truth", GOALS)
@pytest.mark.parametrize("seed", [1, 3])
def test_a_block_is_worth_what_enumerating_every_outcome_says(goal, truth, seed):
    seen = a_state(goal, truth, seed)
    worth = Worth(seen)
    nested = seen.base is None and goal["kind"] == "cheapest_within_margin"  # its enumeration is slow
    for pairs in some_blocks(seen)[:5 if nested else None]:
        assert worth.gain(pairs, LAST) == pytest.approx(enumerated(seen, pairs), rel=0.02, abs=1e-6), (goal, pairs)


@pytest.mark.parametrize("goal,truth", [g for g in GOALS if g[1] is THREE])
def test_a_block_beside_runs_that_are_taken_is_worth_what_enumerating_says(goal, truth):
    """They are planned on as if recorded: the gain is that of the block after them."""
    seen = a_state(goal, truth, 3, planned=[("c", "t2")])
    worth = Worth(seen)
    for pairs in some_blocks(seen)[:2]:
        assert worth.gain(pairs, LAST) == pytest.approx(enumerated(seen, pairs, 0.02), rel=0.02), (goal, pairs)


def test_one_run_under_a_cap_is_exact():
    """`block_gains` with one budget: no draw is in it."""
    for cap in (None, 0.8):
        goal = {"kind": "best_under_cost", **({} if cap is None else {"cost_cap_usd": cap})}
        seen = a_state(goal, seed=3)
        worth = Worth(seen)
        for name, task in itertools.product(NAMES, TASKS):
            pairs = [(seen.key_of(name), task)]
            assert worth.gain(pairs) == worth.gain(pairs, LAST) == pytest.approx(enumerated(seen, pairs), rel=2e-3,
                                                                                 abs=1e-9)


def between(d, s):
    """What the better one of two is expected to bring over the one that is better now, by an integral on a fine grid:
    they are `d` apart, and the difference moves by `s`."""
    z = np.linspace(-12.0, 12.0, 200_001)
    return float((np.maximum(0.0, s * z - abs(d)) * np.exp(-0.5 * z ** 2)).sum() * (z[1] - z[0]) / np.sqrt(2 * np.pi))


@pytest.mark.parametrize("quality", [0.6, 0.8, 0.9])
@pytest.mark.parametrize("planned", [(), (("c", "t3"),)])
def test_a_block_is_exact_where_two_may_be_under_the_cap(quality, planned):
    """However little it is worth, and with as few draws as blocks are compared with."""
    goal = {"kind": "best_under_cost", "cost_cap_usd": 0.8}
    seen = a_state(goal, builders.with_arm(THREE, "c", quality=quality), planned=planned)
    worth = Worth(seen)
    assert list(worth.eligible) == [False, True, True]
    for pairs in some_blocks(seen):
        mean, before = seen.engine.normal(worth.keys)
        step = np.array([0.0, 1.0, -1.0])
        moved = [np.sqrt(max(0.0, step @ (np.asarray(before) - cov) @ step)) for cov in (worth.after(pairs), worth.now)]
        exact = between(step @ mean, moved[0]) - (between(step @ mean, moved[1]) if planned else 0.0)
        assert worth.gain(pairs) == worth.gain(pairs, LAST) == pytest.approx(exact, rel=1e-3, abs=1e-15)
        assert worth.gain(pairs) > 0 or exact < 1e-15


def test_the_value_of_a_block_under_a_cap_is_that_of_the_exact_contrast():
    """Two of the three may be under the cap of 0.80 dollars, and the better one is far ahead."""
    seen = a_state({"kind": "best_under_cost", "cost_cap_usd": 0.8}, builders.with_arm(THREE, "c", quality=0.8), 0)
    pairs = [(seen.key_of(n), "t2") for n in NAMES]
    assert Worth(seen).gain(pairs) == Worth(seen).gain(pairs, LAST) == pytest.approx(1.6902e-6, rel=1e-4)


def given(goal, mean, sds, cost=None, truth=THREE):
    """A value with a belief of its own: the means, and how far a block moves each of them on its own."""
    worth = Worth(a_state(goal, truth))
    pairs = [(worth.keys[1], "t2")]
    worth.mean = np.array(mean)
    worth.before = worth.now = np.diag(np.square(sds))
    worth._after = {tuple(pairs): np.zeros((3, 3))}
    worth.cost = np.ones(3) if cost is None else np.array(cost)
    return worth, pairs


def test_a_small_share_of_accepted_results_is_worth_what_the_shared_rule_says():
    """One dollar a run and one accepted result in fifty. The second may turn out a little better or worse."""
    worth, pairs = given({"kind": "cost_per_accepted", "accept_at": 0.5}, [0.02, 0.02, 0.01], [0.0, 0.001, 0.0])
    assert worth.gain(pairs, LAST) == pytest.approx(0.9394, rel=0.02)
    assert worth.gain(pairs) == pytest.approx(0.9394, rel=0.02)


def test_a_finite_cost_of_an_accepted_result_keeps_its_value_in_the_draws():
    """Three candidates at 50, 2 and 60 dollars for an accepted result. The second, which is picked now, may turn out so
    bad that the first one is better: below one accepted result in fifty."""
    worth, pairs = given({"kind": "cost_per_accepted", "accept_at": 0.5}, [0.5, 0.5, 0.5], [0.0, 0.25, 0.0],
                         [25.0, 1.0, 30.0])
    new = worth.mean + normals(3, LAST) @ np.diag([0.0, 0.25, 0.0])
    better, q = worth._better(worth.mean[None, :], new, np.zeros((3, 3)), LAST), new[:, 1]
    some = (q > 0.005) & (q < 0.01)
    assert len(q) == 65536 and some.sum() == 75 and better[some].sum() / 65536 == pytest.approx(0.101402, abs=1e-6)

    def exact(low, high):
        at = np.linspace(low, high, 200_001)
        density = np.exp(-0.5 * ((at - 0.5) / 0.25) ** 2) / (0.25 * np.sqrt(2 * np.pi))
        return float(((1 / at - 50.0) * density).sum() * (at[1] - at[0]))

    for low, high in ((0.01, 0.02), (0.005, 0.01), (0.001, 0.005)):
        band = (q > low) & (q < high)
        assert better[band].sum() / 65536 == pytest.approx(exact(low, high), rel=0.05)
    assert not better[q > 0.02].any() and (better[q <= 0.0] == 10.0).all()  # no accepted result: as dear as the dearest
    assert worth.gain(pairs, LAST) > exact(0.001, 0.02) and worth.gain(pairs) > exact(0.005, 0.02)


def test_the_cost_of_an_accepted_result_is_the_one_of_the_verdict():
    """One that accepts nothing has none, and a gain is a number all the same: it counts as dear as the dearest one that
    accepts something, and as twenty times the best one of now at least. With no hope of an accepted result no run is
    worth anything."""
    goal = {"kind": "cost_per_accepted", "accept_at": 0.5}
    worth, pairs = given(goal, [0.5, 0.04, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 2.0])
    at = np.array([[0.5, 0.06, 0.07], [0.2, 0.11, 1.0]])
    assert np.array_equal(worth._per_accepted(at), goals._per_accepted(at, worth.cost))
    assert worth._per_accepted(np.array([[0.01, 0.0, -0.1], [0.5, 0.0, 0.5], [0.0, 0.0, 0.0]])).tolist() == [
        [100.0, 100.0, 100.0], [2.0, 40.0, 4.0], [40.0, 40.0, 40.0]]
    worth, pairs = given(goal, [0.0, -0.1, -0.1], [0.1, 0.5, 0.1])  # one may still be accepted
    assert np.isfinite(worth.gain(pairs)) and worth.gain(pairs) > 0
    worth, pairs = given(goal, [-0.5, -0.5, -0.5], [0.0, 0.1, 0.1])
    assert worth.gain(pairs) == 0.0 and len(worth.hopeful()) == 2


def test_every_block_is_valued_with_the_same_random_numbers():
    """With the same normals two blocks that tell the same are worth the same, to the last bit."""
    seen = a_state({"kind": "best_under_cost"}, made=())
    worth, key = Worth(seen), seen.key_of
    one = worth.gain([(key(n), "t1") for n in NAMES])
    assert one == pytest.approx(worth.gain([(key(n), "t4") for n in NAMES]), rel=1e-12)
    assert one == Worth(seen).gain([(key(n), "t1") for n in NAMES]) and normals(3, 12) is normals(3, 12)


def test_a_candidate_with_no_cost_evidence_is_always_eligible():
    seen = a_state({"kind": "best_under_cost", "cost_cap_usd": 0.01}, builders.with_arm(THREE, "c", usd=None))
    worth = Worth(seen)
    assert list(worth.eligible) == [False, False, True] and np.isnan(worth.lowest[2])
    assert worth.hopeful()[0] == seen.key_of("c")
    assert worth.gain([(seen.key_of("c"), "t2")]) == 0.0  # it is the only one that may be under the cap
    seen = a_state({"kind": "best_under_cost", "cost_cap_usd": 0.6}, builders.with_arm(THREE, "b", usd=None), 3)
    worth = Worth(seen)
    assert list(worth.eligible) == [False, True, True]
    under = [False, True, True]
    means, w, _ = Refits(seen, [(seen.key_of("b"), "t3")]).means()
    value = np.where(under, means, -np.inf)
    old = np.where(under, seen.engine.q([seen.key_of(n) for n in seen.names]), -np.inf).argmax()
    assert worth.gain([(seen.key_of("b"), "t3")]) == pytest.approx(w @ (value.max(axis=1) - value[:, old]), rel=0.02)


# Blocks.


def test_the_blocks_to_choose_among():
    truth = builders.Truth({f"c{i}": builders.Arm(0.5 + 0.01 * i, 1.0, base=i == 0) for i in range(12)},
                           builders.task_shifts([f"t{i:02d}" for i in range(70)], 0.1, 0))
    loop = Loop(truth, builders.Plan(budget={"runs": 2000}))
    look = loop.look()
    seen = Seen(look.experiment, look.engine, look.state)
    worth = Worth(seen)
    found = blocks(seen, worth)
    top = [n for n in seen.names if seen.key_of(n) in worth.hopeful()[:8]]
    default = found[0]
    assert default.arms == ("c0", *top) and len(default.pairs) == 1 and default.pairs[0].startswith(seen.row[0])
    shapes = {(len(b.arms), len(b.pairs)) for b in found}
    assert shapes == {(9, 1), (5, 1), (3, 1), (2, 1), (1, 1), (1, 8), (1, 64)}
    assert all(len(set(b.keys)) == len(b.keys) and (len(b.arms) == 1 or b.arms[0] == "c0") for b in found)
    assert all(len({p.partition("#")[0] for p in b.pairs}) == len(b.pairs) for b in found)
    assert {b.arms[0] for b in found if len(b.arms) == 1} == set(seen.names)  # the one that fits may be any of them


def test_with_no_base_every_block_compares_two_or_is_one_run():
    look = Loop(NO_BASE).look()
    found = blocks(seen := Seen(look.experiment, look.engine, look.state), Worth(seen))
    assert {(len(b.arms), len(b.pairs)) for b in found} == {(3, 1), (2, 1), (1, 1)}


def test_the_choice_is_the_gain_for_each_dollar():
    assert search.choose([1.0, 3.0, 2.0], [1.0, 4.0, 1.5]) == 2
    assert search.choose([1.0, 3.0, 2.0], [None, None, None]) == 1  # no price is known: the gain alone
    assert search.choose([1.0, 0.1, 0.2], [1.0, 0.0, 0.0]) == 2  # what costs nothing comes first
    assert search.choose([0.0, 0.0], [1.0, 2.0]) is None and search.choose([0.0, -1.0], [None, None]) is None


@pytest.mark.parametrize("price,usd", [(1., None), (0., None), (None, None), (1., 2.), (0., 2.)])
def test_best_block_breaks_near_ties_by_setting_length_and_task_even_after_filtering(price, usd, monkeypatch):
    seen = a_state({"kind": "best_under_cost"})
    prices, worth = search.Prices(seen), Worth(seen)
    monkeypatch.setattr(prices, "other", price)
    monkeypatch.setattr(prices, "of", lambda names: price)
    first, second = [f"{t}#1" for t in seen.row[:2]]
    winner = Block(("a",), (first,))
    tied = [Block(("b",), (first,)), Block(("a",), (first, second)), Block(("a",), (second,)), winner]
    rejected = Block(("c",), (first,))
    for jitter in (1e-14, -1e-14):
        monkeypatch.setattr(worth, "gain", lambda pairs, *args: 0.0 if pairs == seen.pairs(rejected.keys)
                            else 1 + jitter * (pairs == seen.pairs(winner.keys)))
        for offers in ([rejected, *tied], [*reversed(tied), rejected]):
            assert Search()._best(seen, worth, prices, offers, [], usd, ()) == (winner, None)
    monkeypatch.setattr(worth, "gain", lambda *args: 0.0)
    assert Search()._best(seen, worth, prices, tied, [], None, ()) == (tied[0], None)


def test_a_candidate_with_no_price_is_priced_as_the_others_are():
    seen = a_state({"kind": "best_under_cost"}, builders.with_arm(THREE, "c", usd=None))
    prices = search.Prices(seen)
    assert all(p is not None for p in prices.each.values())
    none = search.Prices(a_state({"kind": "best_under_cost"}, made=()))
    assert none.other is None and none.of(["a", "b"]) is None and none.cheapest() in NAMES


# The stop by value.


def every_block(seen):
    """Every block on one task, with the base or a single run: all that the search may choose among, at every size."""
    out = []
    for task, n in itertools.product(TASKS, (1, 2, 3)):
        out += [Block(arms, (seen.pair(task, arms),)) for arms in itertools.combinations(NAMES, n)
                if n == 1 or "a" in arms]
    return out


@pytest.mark.parametrize("cap", [None, 0.8])
@pytest.mark.parametrize("seed", range(5))
def test_the_stop_by_value_is_where_brute_force_stops(seed, cap):
    """Brute force: the dollars for a point at which the best block, of all of them, is worth no more than its price."""
    made = [(n, t) for n in NAMES for t in TASKS[:2]]
    goal = {"kind": "best_under_cost", **({} if cap is None else {"cost_cap_usd": cap})}

    def ended(usd):
        seen = a_state(goal, THREE, seed, made, usd_per_point=usd, min_runs=2)
        offer = Search().offer(seen)
        assert (offer.ended is None) == bool(offer.runs) and dollars(seen) == usd
        return offer.ended

    seen = a_state(goal, THREE, seed, made)
    assert sum(Worth(seen).eligible) == (3 if cap is None else 2)
    prices = search.Prices(seen)
    brute = min(prices.of(b.names) / gain for b in every_block(seen)
                if (gain := enumerated(seen, seen.pairs(b.keys))) > 1e-12)
    assert "worth" in ended(0.9 * brute) and "price" in ended(0.9 * brute)
    assert ended(1.1 * brute) is None
