"""Stated priors: on the quality of a candidate, or of one against another, and on what a run costs (D15, C15)."""

import math
from dataclasses import replace

import numpy as np
import pytest
from engine_worlds import full, planted, price_table

from loopmath.contracts import builders
from loopmath.contracts.builders import Arm
from loopmath.contracts.state import RunRow
from loopmath.contracts.testing import a_truth
from loopmath.engines.frontier import FrontierEngine

TASKS = {f"t{i:02d}": 0.0 for i in range(10)}
ARMS = {"old": Arm(0.5, 1.0, base=True), "new": Arm(0.55, 1.0), "more": Arm(0.5, 1.0)}
QUALITY = {"about": "quality", "candidate": "new", "versus": "old", "value": 0.2, "sd": 0.05}
COST = {"about": "cost", "candidate": "new", "value": 3.0, "sd": 0.6}


def filled(statements=(), arms=ARMS, skip=(), make=FrontierEngine, prices=None, change=None, **plan):
    experiment, design, rows = planted(arms, TASKS, **{"blocks": 2, **plan})
    engine = make(experiment, design, statements, prices)
    engine.add([change(r) if change else r for r in rows if r.key not in skip])
    return engine


def contrast(engine, one="new", two="old"):
    mean, cov = engine.normal([one, two])
    return mean[0] - mean[1], math.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])


# Quality.


class StatedFit(FrontierEngine):
    """Keep the likelihood of the fitted runs so the reference can vary only the statement."""

    def _fed(self, rows, weights):
        self.observations = rows, weights
        return super()._fed(rows, weights)

    def contrast_with(self, statements):
        self._belief()
        other = FrontierEngine(self.experiment, self.design, statements)
        other._fitted = other._fed(*self.observations)
        return contrast(other)


def one_look(fit, value, sd):
    """The independent normal update from the same run likelihood, before adding the statement."""
    mean, spread = fit.contrast_with([])
    weights = np.array([1 / spread ** 2, 1 / sd ** 2])
    return (pytest.approx(weights @ [mean, value] / weights.sum(), abs=0.01),
            pytest.approx(weights.sum() ** -0.5, rel=0.05))


@pytest.mark.parametrize("value, sd", [(0.2, 0.05), (0.05, 0.02), (-0.1, 0.03), (0.3, 0.2), (0.0, 0.01)])
def test_a_stated_difference_is_one_look_at_it(value, sd):
    fit = filled([{**QUALITY, "value": value, "sd": sd}], make=StatedFit)
    assert contrast(fit) == one_look(fit, value, sd)


@pytest.mark.parametrize("copies", [0, 2], ids=["omitted", "counted twice"])
def test_the_once_only_reference_rejects_a_missing_or_repeated_statement(copies):
    value, sd = -0.1, 0.03
    statement = {**QUALITY, "value": value, "sd": sd}
    fit = filled([statement], make=StatedFit)
    expected = one_look(fit, value, sd)
    assert fit.contrast_with([statement] * copies) != expected


def seen(engine):
    q, _ = engine.draws(["new", "old"], 20000, np.random.default_rng(0))
    return q[:, 0] - q[:, 1]


def test_the_draws_hear_a_statement_once_on_what_is_stated():
    """The draws that decide are of the posterior that `normal` reports: a difference that is stated, far more sure than
    the prior, is as sure in both, and the draws are nowhere near the edge of it."""
    stated = {"about": "quality", "candidate": "new", "versus": "old", "value": 0.3, "sd": 0.01}
    engine = filled([stated], skip=("old", "new", "more"))
    gain, (mean, sd) = seen(engine), contrast(engine)
    assert mean == pytest.approx(0.3, abs=0.002) and sd == pytest.approx(0.01, rel=0.05)
    assert gain.mean() == pytest.approx(mean, abs=0.002) and gain.std() == pytest.approx(sd, rel=0.05)
    assert np.mean(np.abs(gain - 0.3) < 0.02) > 0.93 and np.abs(gain - 0.3).max() < 0.05


@pytest.mark.parametrize("sd", [0.01, 0.05])
def test_the_draws_are_those_of_the_exact_posterior_of_a_statement(sd):
    """With no runs: the prior's own draws, each weighted by the density of the statement on its actual difference."""
    engine = filled([{"about": "quality", "candidate": "new", "versus": "old", "value": 0.3, "sd": sd}],
                    skip=("old", "new", "more"))
    post, rng = engine._belief().post, np.random.default_rng(4)
    at = [engine._at[k] for k in ("new", "old", "more")]
    z = post.z0 + rng.standard_normal((400000, len(post.z0))) @ np.linalg.cholesky(np.linalg.inv(post.Pz)).T
    q = np.stack([1 / (1 + np.exp(-(z[:, [s]] - z[:, post.S_:]))) @ post.W[s] for s in at], axis=1)
    weight = np.exp(-(((q[:, 0] - q[:, 1] - 0.3) / sd) ** 2) / 2)
    mean = weight @ q / weight.sum()
    spread = np.sqrt(weight @ (q - mean) ** 2 / weight.sum())
    drawn, _ = engine.draws(["new", "old", "more"], 20000, np.random.default_rng(0))
    assert drawn.mean(0) == pytest.approx(mean, abs=0.01) and drawn.std(0) == pytest.approx(spread, rel=0.04)
    off = q[:, 0] - q[:, 1] - (mean[0] - mean[1])
    assert (drawn[:, 0] - drawn[:, 1]).std() == pytest.approx(math.sqrt(weight @ off ** 2 / weight.sum()), rel=0.04)


@pytest.mark.parametrize("sd", [0.05, 0.2])
def test_the_draws_have_the_spread_that_is_reported(sd):
    """Beside some runs too: the difference, and the quality of one, are the same in the moments and in the draws."""
    stated = {"about": "quality", "candidate": "new", "versus": "old", "value": 0.1, "sd": sd}
    engine = filled([stated], blocks=1)
    gain, (mean, reported) = seen(engine), contrast(engine)
    assert gain.mean() == pytest.approx(mean, abs=0.03) and gain.std() == pytest.approx(reported, rel=0.15)
    q, _ = engine.draws(["new"], 20000, np.random.default_rng(0))
    one, cov = engine.normal(["new"])
    assert q[:, 0].mean() == pytest.approx(one[0], abs=0.03) and q[:, 0].std() == pytest.approx(math.sqrt(cov[0, 0]),
                                                                                                  rel=0.2)


def test_two_statements_are_heard_in_the_draws():
    said = [{"about": "quality", "candidate": "new", "versus": "old", "value": 0.1, "sd": 0.03},
            {"about": "quality", "candidate": "more", "value": 0.6, "sd": 0.02}]
    engine = filled(said, skip=("old", "new", "more"))
    q, _ = engine.draws(["new", "old", "more"], 20000, np.random.default_rng(0))
    mean, cov = engine.normal(["new", "old", "more"])
    assert np.std(q[:, 0] - q[:, 1]) == pytest.approx(math.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]), rel=0.1)
    assert q[:, 2].std() == pytest.approx(0.02, rel=0.1) and q[:, 2].mean() == pytest.approx(0.6, abs=0.01)


def test_a_stated_quality_at_the_edge_is_taken():
    engine = filled([{"about": "quality", "candidate": "new", "value": 1.0, "sd": 0.01},
                     {"about": "quality", "candidate": "old", "value": 0.0, "sd": 1e-6}], skip=("new", "old", "more"))
    q, _ = engine.draws(["new", "old"], 2000, np.random.default_rng(0))
    assert np.all(np.isfinite(q)) and np.all((q >= 0) & (q <= 1)) and q[:, 0].mean() > 0.9 > 0.1 > q[:, 1].mean()


def test_a_stated_quality_of_one_candidate():
    engine = filled([{"about": "quality", "candidate": "new", "value": 0.8, "sd": 0.01}], skip=("old", "new", "more"))
    mean, cov = engine.normal(["new"])
    assert mean[0] == pytest.approx(0.8, abs=0.005) and math.sqrt(cov[0, 0]) == pytest.approx(0.01, rel=0.1)
    (old, more), cov = engine.normal(["old", "more"])  # of the others it says what the tuned prior of two models does
    assert old == pytest.approx(more) and 0.5 < old < 0.8 and np.all(np.diag(cov) > 0.1 ** 2)


def test_a_statement_is_no_run():
    plain, said = filled(skip=("new",)), filled([QUALITY, COST], skip=("new",))
    for key in plain.keys:
        assert plain.support(key) == said.support(key)
    assert said.support("new") == {"own_runs": 0, "own_priced_runs": 0, "part_runs": 0, "prior_only": True}
    assert math.isnan(said.c(["new"])[0]) and said.runs("new", "t00") == 0 and said.misfit("new") == "not checked"
    assert contrast(said)[0] > 0.1  # and yet it is heard


def test_a_statement_is_there_after_every_refit():
    """A refit of the steps, the slopes and the tau makes the prior again: the statement still says what it did."""
    wide = {f"n{i}": Arm(0.4 + 0.02 * i, 1.0, {"model": m, "effort": e}, base=i == 0) for i, (m, e) in enumerate(
        (m, e) for m in ("claude-opus-5", "gpt-6-sol", "mine") for e in ("low", "high", "max"))}
    said = {"about": "quality", "candidate": "n8", "versus": "n0", "value": 0.4, "sd": 0.01}
    engine = filled([said], wide, skip=("n8",), blocks=6, form="accepted")
    belief = engine._belief()
    assert len(engine._rows) == 480 and belief.last_full == 480  # it was refitted, and at the end
    assert not np.array_equal(belief.post.step_spread["q"], belief.post.prior["steps"]["q"]["spread0"])
    assert contrast(engine, "n8", "n0") == (pytest.approx(0.4, abs=0.01), pytest.approx(0.01, rel=0.1))
    for _ in range(3):
        belief.last_full = -1
        belief.refit()
        assert contrast(engine, "n8", "n0") == (pytest.approx(0.4, abs=0.01), pytest.approx(0.01, rel=0.1))


def test_with_no_statement_nothing_is_another_number():
    plain, empty = filled(), FrontierEngine(*planted(ARMS, TASKS, blocks=2)[:2], [], None)
    empty.add(planted(ARMS, TASKS, blocks=2)[2])
    assert np.array_equal(plain.normal(plain.keys)[1], empty.normal(plain.keys)[1]) and "stated" not in vars(
        plain._belief().post)


def test_the_order_of_statements_and_of_runs_does_not_matter():
    said = [QUALITY, COST, {**QUALITY, "candidate": "more", "value": 0.1}]
    one, two = filled(said), filled(said[::-1])
    for a, b in zip(one.normal(one.keys), two.normal(one.keys)):
        assert np.allclose(a, b, atol=1e-9)
    assert np.allclose(one.c(one.keys), two.c(one.keys), rtol=1e-12)


@pytest.mark.parametrize("make", [FrontierEngine, full])
def test_a_statement_that_is_far_off_is_taken(make):
    """A statement no run agrees with, and one that is almost exact: the fit ends, and is what it should be."""
    far = filled([{**QUALITY, "value": 1.0, "sd": 1e-12}, {**QUALITY, "candidate": "more", "value": -0.9, "sd": 0.01}],
                 make=make, blocks=6)
    mean, cov = far.normal(far.keys)
    assert np.all(np.isfinite(mean)) and np.all(np.linalg.eigvalsh(cov) > -1e-12)
    old, new, more = mean
    assert new - old > 0.9 > old + 0.8 and more - old > -0.2  # they cannot both be, and the sure one wins


def test_the_fit_is_at_rest():
    """At the posterior every pull is in balance: of the prior, of the runs, and of the statements, each of which is on
    the quality as it is read."""
    said = [QUALITY, {"about": "quality", "candidate": "more", "value": 0.3, "sd": 0.1}]
    belief = filled(said)._belief()
    post, S = belief.post, belief.S
    _, beta, _ = belief._mom()
    d, q = post.W * beta * post.a[None, :], belief.q()
    pull = -post.Pz @ (post.z - post.z0)
    r = (post.kst - post.nst * post._p(post.z)) * post.a[None, :]
    pull += np.concatenate([r.sum(1), -r.sum(0)])
    for s, r, value, sd in ((1, 0, 0.2, 0.05), (2, None, 0.3, 0.1)):
        x = np.concatenate([np.eye(S)[s] * d[s].sum(), -d[s]])
        away = value - q[s]
        if r is not None:
            x, away = x - np.concatenate([np.eye(S)[r] * d[r].sum(), -d[r]]), away + q[r]
        pull += x * away / sd ** 2
    assert np.abs(pull).max() < 1e-6


# Cost.


def test_a_stated_cost_is_a_plan_price_and_no_cost_evidence():
    engine = filled([COST], skip=("new",))
    assert engine.plan_price(["new"])[0] == pytest.approx(3.0, rel=1e-6) and math.isnan(engine.c(["new"])[0])
    assert math.isnan(engine.draws(["new"], 5, np.random.default_rng(0))[1][0, 0])
    plain = filled(skip=("new",))
    assert np.allclose(engine.c(["old", "more"]), plain.c(["old", "more"]), rtol=0.02)


def test_a_hint_goes_before_a_stated_cost():
    engine = filled([COST], {**ARMS, "new": replace(ARMS["new"], cost_hint_usd=0.4)}, skip=("new",))
    assert engine.plan_price(["new"]) == [0.4]


def test_a_stated_cost_is_moved_by_its_own_runs_alone():
    engine = filled([COST], blocks=1, change=lambda r: r if r.key != "new" or r.task == "t00" else replace(r, usd=None))
    assert 1.0 < engine.c(["new"])[0] < 3.0  # one run of about 1 dollar
    sure = filled([{**COST, "sd": 1e-6}], blocks=1,
                  change=lambda r: r if r.key != "new" or r.task == "t00" else replace(r, usd=None))
    assert sure.c(["new"])[0] == pytest.approx(3.0, rel=0.03)  # a sure prior holds
    many = filled([COST], blocks=8)
    assert many.c(["new"])[0] == pytest.approx(1.0, rel=0.4)


def test_no_fit_of_the_widths_moves_a_stated_cost(tmp_path):
    """The others' dollars are far from what their models cost, so the widths are fitted wide. The stated one stays."""
    arms = {f"k{i}": Arm(0.5, 10.0 ** (i - 2), {"model": m, "effort": "high"}, base=i == 0)
            for i, m in enumerate(("claude-opus-4-7", "claude-haiku-5-5", "gpt-6-sol", "claude-opus-4-8"))}
    said = {"about": "cost", "candidate": "k3", "value": 3.0, "sd": 0.6}
    engine = filled([said], arms, skip=("k3",), prices=price_table(tmp_path), blocks=6)
    cost, variance = engine._belief().cost, math.log1p(0.2 ** 2)
    assert np.any(np.abs(np.log(cost.widths)) > 0.1)  # the fit did move widths
    assert cost.Sc0[3, 3] == pytest.approx(variance, abs=1e-8) and not cost.Sc0[3, :3].any()
    assert engine.plan_price(["k3"])[0] == pytest.approx(3.0, rel=1e-6)
    lo, hi = engine._belief().c_interval(0.9)
    half = 1.6449 * math.sqrt(variance)
    assert math.log(hi[3] / lo[3]) == pytest.approx(2 * half, rel=1e-3)


@pytest.mark.parametrize("sd", [2.0, 1e-9])
def test_the_same_stated_cost_again_says_the_same_dollars(sd):
    said = {"about": "cost", "candidate": "new", "value": 2.0, "sd": sd}
    for n in (1, 2, 3):
        assert filled([said] * n, skip=("new",)).plan_price(["new"])[0] == pytest.approx(2.0, rel=1e-9)


def test_a_stated_cost_gives_back_the_dollars_that_agree_with_it():
    """Forty bills of exactly what was stated: the dollars are not what the prior's own spread of a run would make of
    them."""
    said = {"about": "cost", "candidate": "new", "value": 3.0, "sd": 0.001}
    engine = filled([said], skip=("new",))
    assert engine.plan_price(["new"])[0] == pytest.approx(3.0, rel=1e-9)
    bills = [RunRow(f"b{i:03d}", "new", f"t{i % 10:02d}", 0.5, 0.0, 3.0, f"t{i % 10:02d}#{i // 10 + 1}", True)
             for i in range(40)]
    engine.add(bills)
    (lo,), (hi,) = engine.c_interval(["new"], 0.9)
    assert engine.c(["new"])[0] == pytest.approx(3.0, rel=1e-3) and lo < 3.0 < hi


def test_two_statements_on_a_cost_are_taken_together():
    one, two = filled([COST], skip=("new",)), filled([COST, COST], skip=("new",))
    assert two.plan_price(["new"])[0] == pytest.approx(one.plan_price(["new"])[0], rel=0.03)
    assert two._stated_usd[1][1] == pytest.approx(one._stated_usd[1][1] / 2)


def test_a_stated_cost_goes_before_the_price_of_a_model(tmp_path):
    arms = {"old": Arm(0.5, 1.0, {"model": "gpt-6-sol"}, base=True), "new": Arm(0.5, 1.0, {"model": "claude-opus-4-7"})}
    engine = filled([COST], arms, skip=("old", "new"), prices=price_table(tmp_path))
    assert engine.plan_price(["new"])[0] == pytest.approx(3.0, rel=1e-6)
    assert engine.plan_price(["old"])[0] == filled([], arms, skip=("old", "new"), prices=price_table(tmp_path)
                                                   ).plan_price(["old"])[0]


def test_a_stated_cost_is_fine_beside_free_runs():
    engine = filled([COST], change=lambda r: replace(r, usd=0.0) if r.key == "new" else r)
    assert engine.c(["new"])[0] == 0.0 and engine.plan_price(["new"]) == [0.0]


# What is not used is said.


@pytest.mark.parametrize("change, why", [
    ({"part": "prompt"}, "this engine takes priors on candidates"),
    ({"candidate": "nobody"}, "'nobody' is no candidate here"),
    ({"versus": "nobody"}, "'nobody' is no candidate here"),
    ({"versus": "new"}, "'new' has the same parts"),
    ({"value": 1.5}, "a quality of 1.5 cannot be"),
    ({"versus": None, "value": -0.2}, "a quality of -0.2 cannot be"),
    ({"about": "cost"}, "this engine takes priors on the cost of one candidate"),
    ({"about": "cost", "versus": None, "value": 0.0}, "a cost has to be above 0 dollars"),
])
def test_what_is_not_used_is_said(change, why):
    engine, plain = filled([{**QUALITY, **change}]), filled()
    about = change.get("part") or change.get("candidate") or "new"
    assert engine.notes() == [f"a stated prior on {about} was not used: {why}"] and plain.notes() == []
    assert np.array_equal(engine.normal(engine.keys)[1], plain.normal(plain.keys)[1])


def test_names_that_share_a_key_share_a_statement():
    experiment, design, rows = planted(ARMS, TASKS, blocks=2)
    design = replace(design, keys={**design.keys, "twin": "new"})
    one, two = (FrontierEngine(experiment, design, [{**QUALITY, "candidate": n}]) for n in ("new", "twin"))
    for e in (one, two):
        e.add(rows)
    assert np.array_equal(one.normal(one.keys)[0], two.normal(one.keys)[0]) and two.notes() == []


def test_the_planted_truth_is_found_with_a_wrong_statement_and_enough_runs():
    engine = filled([{**QUALITY, "value": 0.3, "sd": 0.2}], blocks=30)
    assert contrast(engine)[0] == pytest.approx(builders.mean_quality(builders.Truth(ARMS, TASKS), "new") - 0.5, abs=0.04)
    assert a_truth().arms  # the shared truth is what it was
