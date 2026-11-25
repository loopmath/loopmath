"""The frontier engine: the contract of an engine, and the rules of its lane. Whether it finds what was planted is in
`test_engines_recovery.py`."""

import math
from dataclasses import replace

import numpy as np
import pytest

from loopmath.contracts import builders
from loopmath.contracts.interfaces import NotBuilt
from loopmath.contracts.testing import EngineThinContract, a_truth
from loopmath.engines.frontier import FrontierEngine, _prior
from loopmath.frontier.belief import RUN_VARIANCE, AdaptiveBelief, InertCost, run_weight
from loopmath.frontier.misfit import Monitor


class TestFrontierEngine(EngineThinContract):
    def make(self, experiment, design, statements=(), prices=None):
        return FrontierEngine(experiment, design, statements, prices)


def filled(truth=None, change=None, seed=0, **plan):
    """An engine with the rows of a truth, each changed first where a change is given."""
    experiment, design, rows = EngineThinContract().setup_one(truth, seed, **plan)
    rows = [change(r, i) for i, r in enumerate(rows)] if change else rows
    engine = FrontierEngine(experiment, design)
    engine.add(rows)
    return engine, experiment, rows


def same(one, two, rtol=1e-12):
    return np.allclose(one, two, rtol=rtol, atol=0, equal_nan=True)


# Cost (D7).


def test_dollars_have_no_size_of_their_own():
    """With every price a thousand times higher every cost is, so no fixed amount stands anywhere behind them."""
    truth = builders.with_arm(a_truth(), "more", quality=0.6, usd=None)
    plain, _, _ = filled(truth)
    dear, _, _ = filled(truth, lambda r, i: replace(r, usd=None if r.usd is None else 1000 * r.usd))
    keys = plain.keys
    assert same(1000 * plain.c(keys), dear.c(keys), 1e-6)
    for mine, theirs in zip(plain.c_interval(keys, 0.8), dear.c_interval(keys, 0.8)):
        assert same(1000 * mine, theirs, 1e-6)
    assert same(1000 * np.array(plain.plan_price(keys)), dear.plan_price(keys), 1e-6)
    (q, c), (q2, c2) = (e.draws(keys, 100, np.random.default_rng(5)) for e in (plain, dear))
    assert same(q, q2) and same(1000 * c, c2, 1e-6)


def test_with_no_dollars_anywhere_there_is_no_cost():
    engine, _, _ = filled(change=lambda r, i: replace(r, usd=None))
    keys = engine.keys
    assert np.isnan(engine.c(keys)).all() and engine.plan_price(keys) == [None, None]
    assert all(np.isnan(end).all() for end in engine.c_interval(keys, 0.9))
    q, c = engine.draws(keys, 10, np.random.default_rng(0))
    assert np.isfinite(q).all() and np.isnan(c).all()


def test_before_any_run_only_a_hint_is_a_price():
    truth = builders.with_arm(builders.with_arm(a_truth(), "new", cost_hint_usd=0.25), "more", quality=0.6, usd=3.0)
    experiment, design, _ = EngineThinContract().setup_one(truth)
    engine = FrontierEngine(experiment, design)
    assert engine.plan_price(["old", "new", "more"]) == [0.25, 0.25, 0.25]
    assert np.isnan(engine.c(engine.keys)).all()


def test_a_hint_is_a_plan_price_and_no_cost():
    truth = builders.with_arm(builders.with_arm(a_truth(), "new", usd=None, cost_hint_usd=0.25), "more", quality=0.6,
                              usd=None)
    engine, _, _ = filled(truth)
    old, new, more = engine.plan_price(["old", "new", "more"])
    assert old == float(engine.c(["old"])[0]) and new == 0.25 and math.isclose(more, (old + new) / 2)
    assert np.isnan(engine.c(["new", "more"])).all()
    assert np.isnan(engine.draws(["new", "more"], 5, np.random.default_rng(0))[1]).all()
    assert all(np.isnan(end).all() for end in engine.c_interval(["new", "more"], 0.9))


def test_a_run_with_no_dollars_adds_to_quality_and_not_to_cost():
    some, experiment, rows = filled(blocks=4)
    more = FrontierEngine(experiment, some.design)
    more.add([*rows, *(replace(r, run=f"{r.run}-again", usd=None) for r in rows)])
    keys = some.keys
    assert same(some.c(keys), more.c(keys))
    assert all(same(a, b) for a, b in zip(some.c_interval(keys, 0.9), more.c_interval(keys, 0.9)))
    assert all(np.diag(more.normal(keys)[1]) < 0.8 * np.diag(some.normal(keys)[1]))
    assert more.support("old")["own_runs"] == 24 and more.support("old")["own_priced_runs"] == 12


def test_costs_are_close_to_the_planted_ones():
    engine, _, _ = filled(builders.with_arm(a_truth(), "new", usd=10.0), blocks=10)
    assert same(engine.c(["old", "new"]), [1.0, 10.0], 0.25)
    lo, hi = engine.c_interval(["old", "new"], 0.99)
    assert np.all((lo < [1.0, 10.0]) & (hi > [1.0, 10.0]) & (hi < 2 * lo))


# Scores.


def test_a_run_of_pass_or_fail_weighs_one():
    assert run_weight(0.0) == 1.0 and run_weight(0.5) == 0.5 and run_weight(0.0, 0.01) == 25.0


def test_a_steady_score_is_read_closer_than_a_coin_toss():
    """Scores show how far a run is from its mean: the sds of means go with that, and never above those of tosses."""
    rng = np.random.default_rng(11)
    sds = []
    for run_sd in (0.02, 0.1, 0.2):
        engine, _, _ = filled(a_truth(run_sd=run_sd), lambda r, i: replace(r, quality_sd=0.0), blocks=20)
        sds.append(math.sqrt(engine.normal(["new"])[1][0, 0]))
    tossed, _, _ = filled(change=lambda r, i: replace(r, quality=float(rng.random() < 0.5), quality_sd=0.0), blocks=20)
    sds.append(math.sqrt(tossed.normal(["new"])[1][0, 0]))
    assert sds == sorted(sds) and sds[0] < 0.6 * sds[1] and sds[2] < 0.6 * sds[3]


def test_one_score_among_coin_tosses_changes_little():
    rng = np.random.default_rng(12)
    tossed = [float(rng.random() < 0.5) for _ in range(120)]
    plain, _, _ = filled(change=lambda r, i: replace(r, quality=tossed[i], quality_sd=0.0), blocks=20)
    mixed, _, _ = filled(change=lambda r, i: replace(r, quality=tossed[i] if i else 0.5, quality_sd=0.0), blocks=20)
    for mine, theirs in zip(plain.normal(plain.keys), mixed.normal(plain.keys)):
        assert np.allclose(mine, theirs, atol=0.015)


def test_a_wrong_sd_of_some_scores_does_not_make_the_others_sure():
    plain, _, _ = filled(blocks=10)
    mixed, _, _ = filled(change=lambda r, i: replace(r, quality_sd=0.0 if i % 2 else 0.4), blocks=10)
    assert np.all(np.diag(mixed.normal(plain.keys)[1]) > np.diag(plain.normal(plain.keys)[1]))


def test_an_uncertain_score_says_less():
    near, _, _ = filled(change=lambda r, i: replace(r, quality_sd=0.0))
    far, _, _ = filled(change=lambda r, i: replace(r, quality_sd=0.5))
    assert np.all(np.diag(far.normal(near.keys)[1]) > 3 * np.diag(near.normal(near.keys)[1]))


def test_a_candidate_that_often_scores_one_is_not_underrated():
    """The runs of a candidate all weigh the same, whatever they scored."""
    engine, _, _ = filled(change=lambda r, i: replace(r, quality=1.0 if r.key == "new" and r.run[-1] in "02468" else 0.6,
                                                      quality_sd=0.0), blocks=20)
    rows = [r.quality for r in engine._rows.values() if r.key == "new"]
    assert 0.7 < np.mean(rows) < 0.9 and engine.q(["new"])[0] == pytest.approx(np.mean(rows), abs=0.03)


def test_a_candidate_that_crashes_is_not_steady():
    """The runs at 0 show the spread as well as the others do."""
    engine, _, rows = filled(change=lambda r, i: replace(r, quality=0.0 if i % 10 < 2 and r.key == "new" else 0.9,
                                                         quality_sd=0.0), blocks=20)
    own = np.array([r.quality for r in rows if r.key == "new"])
    assert 0.05 < np.mean(own == 0) < 0.4
    assert math.sqrt(engine.normal(["new"])[1][0, 0]) > 0.8 * own.std() / math.sqrt(len(own))


def test_a_huge_sd_is_read():
    """Two scores with sds of 1e155 and 0 (a score line with a tiny range can say that)."""
    engine, _, _ = filled(change=lambda r, i: replace(r, quality_sd=0.0 if i else 1e155))
    assert np.isfinite(engine.normal(engine.keys)[1]).all()
    for mine, theirs in zip(*(filled(change=lambda r, i: replace(r, quality_sd=sd))[0].normal(engine.keys)
                              for sd in (1e5, 1e155))):
        assert np.allclose(mine, theirs, rtol=0, atol=1e-6)


def test_the_runs_of_a_pass_or_fail_log_are_weighed_by_the_plain_formula_to_the_bit(monkeypatch):
    """One number at a time: for an array, the square of a number can differ from its power in the last bit."""
    sds, fed, add = [0.2551, 0.0, 0.05, 0.3, 1.1], [], AdaptiveBelief.add

    def watched(self, s, t, y, usd, probe=None, weight=1.0):
        fed.append(weight)
        add(self, s, t, y, usd, probe, weight)

    monkeypatch.setattr(AdaptiveBelief, "add", watched)
    engine, _, rows = filled(change=lambda r, i: replace(r, quality=float(i % 2), quality_sd=sds[i % len(sds)]))
    engine.normal(engine.keys)
    assert fed == [RUN_VARIANCE / (RUN_VARIANCE + r.quality_sd ** 2) for r in sorted(rows, key=lambda r: r.run)]


def test_a_huge_sd_is_a_weight_near_zero():
    assert run_weight(1e8) == 0.25 / (0.25 + 1e16)
    assert run_weight(1e155) == 0.25 / 1e155 / 1e155 and run_weight(1e200) == 0.0


@pytest.mark.parametrize("qualities", [(0.7, 0.7), (1.0, 0.0), (0.9999, 0.0001), (1.0, 1.0), (0.0, 0.999)])
def test_scores_at_the_ends_or_all_alike_are_read(qualities):
    engine, _, _ = filled(change=lambda r, i: replace(r, quality=qualities[r.key == "new"], quality_sd=0.0))
    mean, cov = engine.normal(["old", "new"])
    assert np.allclose(mean, qualities, atol=0.3) and np.all((mean > 0) & (mean < 1)) and np.all(np.diag(cov) > 0)
    q, _ = engine.draws(["old", "new"], 100, np.random.default_rng(0))
    assert np.all((q > 0) & (q < 1))


def test_what_no_row_may_say_is_refused_by_name():
    engine, _, rows = filled()
    before = engine.q(engine.keys)
    for wrong in ({"quality": 1.01}, {"quality": -0.01}, {"quality": math.nan}, {"quality_sd": -0.1},
                  {"quality_sd": math.inf}, {"usd": -1.0}, {"usd": math.inf}, {"key": "nobody"}, {"task": "t99"}):
        with pytest.raises(ValueError, match="run 'odd'"):
            engine.add([replace(rows[0], run="fine"), replace(rows[0], run="odd", **wrong)])
    assert np.array_equal(engine.q(engine.keys), before) and engine.runs("old", "t1") == 3


def test_a_probe_may_have_a_score():
    """The ratio of a probe has a mean of at most 1 for every score with the predicted mean."""
    p = 0.3
    for y, chance in (([0.0, 1.0], [0.7, 0.3]), ([0.1, 0.3, 0.5], [0.25, 0.5, 0.25]), ([0.3], [1.0])):
        got = []
        for value in y:
            monitor = Monitor(["a"], 3)
            monitor.probe(0, 1, value, p)
            got.append(monitor._acc[0].copy())
        assert np.all(np.average(got, axis=0, weights=chance) <= 1 + 1e-12)
    for value in (-0.1, 1.1, math.nan):
        with pytest.raises(ValueError, match="from 0 to 1"):
            Monitor(["a"], 3).probe(0, 1, value, p)


# Tasks, keys and order.


def test_quality_by_task():
    truth = a_truth(tasks={"t1": -0.2, "t2": 0.0, "t3": 0.2})
    engine, experiment, _ = filled(truth, blocks=20)
    mean, sd = engine.by_task(["old", "new"], ["t1", "t2", "t3"])
    assert np.allclose(mean, [[0.3, 0.5, 0.7], [0.5, 0.7, 0.9]], atol=0.06)
    assert np.all((sd > 0.005) & (sd < 0.06))
    for i, task in enumerate(("t1", "t2", "t3")):
        q, cov = engine.normal(["old", "new"], [task])
        assert np.allclose(q, mean[:, i], atol=1e-9) and np.allclose(np.sqrt(np.diag(cov)), sd[:, i], atol=1e-9)
        drawn, _ = engine.draws(["old", "new"], 4000, np.random.default_rng(i), [task])
        assert np.allclose(drawn.mean(0), mean[:, i], atol=0.004)
    assert np.array_equal(engine.by_task(["new"], ["t3", "t1"])[0], mean[1:, [2, 0]])


def test_the_order_of_the_rows_does_not_matter():
    one, experiment, rows = filled(blocks=6)
    two = FrontierEngine(experiment, one.design)
    for row in [*rows[::2][::-1], *rows[1::2], rows[0]]:
        two.add([row])
    assert all(np.array_equal(a, b) for a, b in zip(one.normal(one.keys), two.normal(one.keys)))
    drawn = [e.draws(one.keys, 50, np.random.default_rng(1)) for e in (one, two)]
    assert all(np.array_equal(a, b) for a, b in zip(*drawn))
    assert one.plan_price(one.keys) == two.plan_price(one.keys)


def test_a_name_means_nothing():
    """A candidate is not taken for the model whose name it has."""
    truth = a_truth()
    renamed = replace(truth, arms={"gpt-5.1": truth.arms["old"], "claude-opus-4-5": truth.arms["new"]})
    engine, _, rows = filled(truth)
    experiment, design, _ = EngineThinContract().setup_one(renamed)
    other = FrontierEngine(experiment, design)
    other.add([replace(r, key={"old": "gpt-5.1", "new": "claude-opus-4-5"}[r.key]) for r in rows])
    assert np.allclose(engine.normal(["old", "new"])[0], other.normal(["gpt-5.1", "claude-opus-4-5"])[0], atol=1e-9)
    assert FrontierEngine(experiment, design).q(design.listed) == pytest.approx([0.5, 0.5], abs=1e-9)


def test_an_arm_that_is_not_listed_is_fitted_and_prices_nothing():
    experiment, design, rows = EngineThinContract().setup_one(builders.with_arm(a_truth(), "new", usd=None))
    design = replace(design, keys={**design.keys, "stray": "stray"})
    engine = FrontierEngine(experiment, design)
    old = [r for r in rows if r.key == "old"]
    engine.add([*rows, *(replace(r, run=f"s-{r.run}", key="stray", quality=0.95, usd=9.0, block="b") for r in old)])
    assert engine.q(["stray"])[0] > 0.85 > engine.q(["old"])[0]
    assert engine.c(["stray"])[0] > 5 and engine.plan_price(["new"])[0] == engine.plan_price(["old"])[0]


# What is not there yet.


def test_the_full_part_is_not_built():
    engine, experiment, _ = filled()
    for call in (lambda: engine.c_by_task(["old"], ["t1"]), lambda: engine.lookahead("old", ["t1"]),
                 lambda: engine.lookahead_pairs([("old", "t1")]),
                 lambda: engine.lookahead_block([("old", "t1")], ["old", "new"]), engine.effects):
        with pytest.raises(NotBuilt):
            call()
    assert engine.misfit("old") == "not checked" and engine.fit_kind == "quick"


def test_what_is_given_and_not_used_is_said():
    experiment, design, _ = EngineThinContract().setup_one()
    assert FrontierEngine(experiment, replace(design, parts={})).notes() == []
    stated = [{"about": "quality", "candidate": "new", "value": 0.7, "sd": 0.1}]
    said = FrontierEngine(experiment, design, stated).notes()
    assert len(said) == 2 and "priors were not used" in said[0] and "parts of the candidates" in said[1]


# The frontier command, which shares the model.


def posterior(weight=1.0, before=None):
    """A posterior of pass or fail runs after its refit. `before`: what an earlier version saved, from that run on."""
    post = AdaptiveBelief(_prior(6), np.full((6, 12), 1 / 12), InertCost(6), list("abcdef")).post
    rng = np.random.default_rng(24)  # at equal slopes the tau of these runs is another
    chance = 1 / (1 + np.exp(-rng.uniform(0.2, 3, 12) * (rng.normal(size=(6, 1)) - rng.normal(size=12))))
    for i in range(216):
        if i == before:  # it has the counts of passes and of runs, and nothing else of them
            for later in ("k1", "n1"):
                post.__dict__.pop(later, None)
        s, t = i % 6, i // 6 % 12
        post.add(s, float(rng.random() < chance[s, t]), 1.0, t, weight)
        post.fit()
    post.refit(min_runs=0)
    return post


def test_a_snapshot_of_before_takes_the_next_run():
    plain, saved = posterior(), posterior(before=100)
    assert np.array_equal(plain.z, saved.z) and np.array_equal(plain.Cz, saved.Cz)


def test_a_run_that_is_worth_just_over_one_moves_next_to_nothing():
    plain, over = posterior(), posterior(1 + 1e-9)
    assert abs(plain.tau - over.tau) < 1e-6 and np.allclose(plain.z, over.z, rtol=0, atol=1e-5)
