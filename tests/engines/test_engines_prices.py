"""What a run costs: free runs, what a model costs by the price table, and a table that changes (D7, D21)."""

import math
from dataclasses import replace

import numpy as np
import pytest
from engine_worlds import RATES, full, planted, price_table

from loopmath.app import build
from loopmath.contracts import builders, pipeline
from loopmath.contracts.builders import Arm
from loopmath.engines import parts
from loopmath.engines.frontier import FrontierEngine

TASKS = {f"t{i:02d}": 0.0 for i in range(10)}
OPUS, HAIKU, SOL = RATES
MODELS = {"opus": OPUS, "haiku": HAIKU, "sol": SOL}


def models(**usd):
    """A candidate for each model; what its runs cost, if it has any."""
    return {name: Arm(0.5, usd.get(name), {"model": model, "effort": "high"}, base=name == "opus")
            for name, model in MODELS.items()}


def filled(arms, prices=None, change=None, skip=(), make=FrontierEngine, **plan):
    experiment, design, rows = planted(arms, TASKS, **plan)
    rows = [change(r, i) if change else r for i, r in enumerate(rows) if r.key not in skip]
    engine = make(experiment, design, (), prices)
    engine.add(rows)
    return engine


# Free runs: a run that cost 0 is not a run whose dollars are not known.


def test_the_share_of_free_runs_is_in_the_cost():
    arms = {"old": Arm(0.5, 2.0, base=True), "new": Arm(0.5, 2.0)}
    paid = filled(arms, blocks=4)
    free = filled(arms, blocks=4, change=lambda r, i: replace(r, usd=0.0) if r.key == "new" and i % 4 < 2 else r)
    runs = [r for r in free._rows.values() if r.key == "new"]
    share = sum(r.usd > 0 for r in runs) / len(runs)
    assert 0.2 < share < 0.8 and len(runs) == 40
    plain = filled(arms, blocks=4, change=lambda r, i: replace(r, usd=None) if r.key == "new" and i % 4 < 2 else r)
    for mine, theirs in ((free.c(["new"]), plain.c(["new"])),
                         (free.c_interval(["new"], 0.9), plain.c_interval(["new"], 0.9)),
                         (free.draws(["new"], 50, np.random.default_rng(1))[1],
                          plain.draws(["new"], 50, np.random.default_rng(1))[1])):
        assert np.allclose(mine, share * np.array(theirs), rtol=1e-12)  # the product of the share and the paid cost
    assert free.c(["new"])[0] == pytest.approx(2.0 * share, rel=0.15)
    assert free.plan_price(["new"])[0] == free.c(["new"])[0]
    assert np.array_equal(free.c(["old"]), plain.c(["old"])) and np.array_equal(free.q(["new"]), paid.q(["new"]))
    assert free.support("new")["own_priced_runs"] == 40 and plain.support("new")["own_priced_runs"] < 40


def test_a_candidate_that_is_always_free_costs_nothing():
    engine = filled({"old": Arm(0.5, 2.0, base=True), "new": Arm(0.5, 0.0), "none": Arm(0.5, None)}, blocks=2)
    assert engine.c(["new"])[0] == 0.0 and engine.plan_price(["new"]) == [0.0]
    assert [float(end[0]) for end in engine.c_interval(["new"], 0.9)] == [0.0, 0.0]
    assert not engine.draws(["new"], 20, np.random.default_rng(0))[1].any()
    assert math.isnan(engine.c(["none"])[0]) and engine.plan_price(["none"])[0] == pytest.approx(
        np.mean([0.0, engine.c(["old"])[0]]))
    assert np.allclose(engine.c_by_task(["old", "new"], ["t00", "t01"]), np.tile(engine.c(["old", "new"])[:, None], 2))


def test_free_runs_alone_make_no_dollars_of_others():
    engine = filled({"old": Arm(0.5, 0.0, base=True), "new": Arm(0.5, None)}, blocks=2)
    assert engine.c(["old"])[0] == 0.0 and math.isnan(engine.c(["new"])[0]) and engine.plan_price(["new"]) == [0.0]


# Prices of models.


def test_what_a_model_costs_is_todays(tmp_path):
    """The anchors and the covariance are those of `frontier.commands.frontier_cost` on the same settings."""
    commands = pytest.importorskip("loopmath.frontier.commands")
    assert parts.LEVELS == commands.EFFORT and parts.COST_STEP == commands.COST_STEP
    table = price_table(tmp_path)
    settings = [(m, e) for m in RATES for e in ("low", "default", "max")]
    experiment, design, _ = planted({f"k{i}": Arm(0.5, None, {"model": m, "effort": e}, base=i == 0)
                                     for i, (m, e) in enumerate(settings)}, {"t1": 0.0}, blocks=1)
    engine = FrontierEngine(experiment, design, (), table)
    mine = engine._belief().cost
    theirs = commands.frontier_cost([dict(model=m, effort=e) for m, e in settings], table.path)
    assert np.array_equal(mine.anchor, theirs.anchor) and np.array_equal(mine.Sc, theirs.Sc)
    assert np.array_equal(engine.plan_price(engine.keys), theirs.per_run())


def test_the_rates_the_benchmark_dollars_go_with_are_todays():
    """The benchmark tariffs are fixed, so a change to a current rate can scale its measured anchor."""
    import pandas as pd

    from loopmath import frontier
    from loopmath.frontier.model import family

    tb = pd.read_csv(frontier.__path__[0] + "/tb_prior.csv")
    assert set(parts.PAID_AT) <= set(tb.model) and all(family(m) for m in parts.PAID_AT)
    assert all(parts.PAID_AT[m] == sum(RATES[m]) for m in RATES if m in parts.PAID_AT)


def test_a_model_that_has_a_price_and_no_benchmark_is_not_taken_for_a_dollar(tmp_path):
    table = price_table(tmp_path, {HAIKU: (0.1, 0.5), "mine": (10.0, 20.0)})
    arms = {"a": Arm(0.5, None, {"model": HAIKU}, base=True), "b": Arm(0.5, None, {"model": "mine"}),
            "c": Arm(0.5, None, {"model": "no price of it"}), "d": Arm(0.5)}
    engine = filled(arms, table, skip=("a", "b", "c", "d"))
    a, b, c, d = engine.plan_price(["a", "b", "c", "d"])
    assert b == pytest.approx(50 * a) and 0.01 < a < 1.0 < b < 20.0  # by price, at what benchmarks use
    assert c == d == pytest.approx((a + b) / 2)  # the mean of those that are known


def test_a_benchmark_of_an_unknown_day_gives_way_to_the_price_of_its_model(tmp_path):
    """The model has benchmark dollars, and nobody knows at what prices. A change of its own price moves its plan price
    in proportion, and no other model's."""
    arms = {"x": Arm(0.5, None, {"model": "gpt-5-6-sol", "effort": "default"}, base=True),
            "y": Arm(0.5, None, {"model": OPUS, "effort": "default"})}
    plan = []
    for rates in ((2.0, 10.0), (4.0, 20.0)):
        table = price_table(tmp_path, {**RATES, "gpt-5-6-sol": rates})
        plan.append(filled(arms, table, skip=("x", "y")).plan_price(["x", "y"]))
    assert plan[1][0] == pytest.approx(2 * plan[0][0]) and plan[1][1] == plan[0][1]
    assert "gpt-5-6-sol" not in parts.PAID_AT and plan[0][0] > 0


def test_shipped_gpt_aliases_use_current_prices_and_the_unmeasured_transfer_width(tmp_path):
    from loopmath.price import load_prices

    models = ["gpt-5-5", "gpt-5-6-luna", "gpt-5-6-sol", "gpt-5-6-terra", "gpt-6-1-sol", "gpt-5-4"]
    arms = {m: Arm(.5, None, {"model": m, "effort": "max"}, base=i == 0) for i, m in enumerate(models)}
    arms["unknown"] = Arm(.5, None, {"model": "no-such-model"})
    old = filled(arms, load_prices(gpt_versions=False), skip=arms)
    table = load_prices()
    current = filled(arms, table, skip=arms)
    assert [bool(old._measured[old.keys.index(k)]) for k in models] == [True] * 5 + [False]
    assert old.plan_price(["gpt-6-1-sol"]) == pytest.approx([1.9199409225609758])  # TB 4.0, codex, max effort
    assert not any(current._measured)
    source = parts._benchmarks()
    level = parts._usual_level(source[source.cost > 0])
    dotted_names = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6.1-sol", "gpt-5.4"]
    for model, dotted in zip(models, dotted_names, strict=True):
        rate = table.rate(dotted)
        assert current.plan_price([model], fallback=False)[0] == pytest.approx((rate["input"] + rate["output"]) * level)
    transfer = current._belief().cost.components["transfer"]
    assert np.sqrt(transfer.diagonal()[[current.keys.index(m) for m in models]]) == pytest.approx([1.2] * 6)
    old_transfer = old._belief().cost.components["transfer"].diagonal()
    assert np.sqrt(old_transfer[[old.keys.index(m) for m in models[:-1]]]) == pytest.approx([.6] * 5)
    doubled = price_table(tmp_path, {"gpt-6.1-sol": (4.0, 20.0)})
    single = {"gpt-6-1-sol": replace(arms["gpt-6-1-sol"], base=True), "unknown": arms["unknown"]}
    assert filled(single, doubled, skip=single).plan_price(["gpt-6-1-sol"]) == pytest.approx([24 * level])
    assert current.plan_price(["unknown"], fallback=False) == [None]
    assert current.plan_price(["unknown"])[0] == pytest.approx(np.mean(current.plan_price(models)))


def test_with_no_price_table_no_model_has_a_price():
    engine = filled(models(), skip=MODELS)
    assert engine.plan_price(list(MODELS)) == [None] * 3


def test_a_model_that_is_free_by_the_table(tmp_path):
    table = price_table(tmp_path, {**RATES, "free": (0.0, 0.0)})
    arms = {**models(), "free": Arm(0.5, None, {"model": "free", "effort": "high"})}
    engine = filled(arms, table, skip=(*MODELS, "free"))
    assert engine.plan_price(["free"]) == [0.0] and math.isnan(engine.c(["free"])[0])
    paid = filled({**arms, "free": replace(arms["free"], usd=3.0)}, table, skip=MODELS, blocks=3)
    assert paid.c(["free"])[0] == pytest.approx(3.0, rel=0.2)  # what was paid for it counts, not what the table says


def test_the_levels_of_the_prior_are_not_moved_by_the_price_of_an_unknown_model(tmp_path):
    """A model with no price and no benchmark is expected to cost what is typical, not what the others' tables say."""
    arms = {**models(opus=4.0, haiku=0.02), "mine": Arm(0.5, 1.0, {"model": "mine", "effort": "high"})}
    engine = filled(arms, price_table(tmp_path), skip=("sol",), blocks=3)
    assert engine.c(["mine"])[0] == pytest.approx(1.0, rel=0.3)


# A change of prices.


def test_a_price_change_moves_the_plan_price_of_a_model_and_nothing_that_was_paid(tmp_path):
    """In the middle: `opus` and `haiku` have runs, and `sol`, which has none, is twice as dear from now on."""
    arms = models(opus=4.0, haiku=0.02)
    first, second = price_table(tmp_path), price_table(tmp_path, {**RATES, SOL: (4.0, 20.0)})
    before, after = (filled(arms, t, skip=("sol",), blocks=4) for t in (first, second))
    assert after.plan_price(["sol"])[0] == pytest.approx(2 * before.plan_price(["sol"])[0], rel=1e-9)
    assert math.isnan(before.c(["sol"])[0]) and math.isnan(after.c(["sol"])[0])  # it is no cost evidence
    paid = ["opus", "haiku"]
    assert np.array_equal(before.c(paid), after.c(paid)) and before.plan_price(paid) == after.plan_price(paid)
    for mine, theirs in zip(before.normal(before.keys), after.normal(after.keys)):
        assert np.array_equal(mine, theirs)  # and quality does not read a price
    _, _, rows = planted(arms, TASKS, blocks=4)
    after.add([replace(next(r for r in rows if r.key == "sol"), usd=0.7)])  # its first priced run
    assert 0.1 < after.c(["sol"])[0] < 5.0 and after.support("sol")["own_priced_runs"] == 1
    assert after.plan_price(["sol"])[0] == after.c(["sol"])[0]


def test_paid_dollars_stay_when_the_price_of_their_own_model_changes(tmp_path):
    arms = models(opus=4.0, haiku=0.02)
    first, second = price_table(tmp_path), price_table(tmp_path, {**RATES, OPUS: (10.0, 50.0)})
    before, after = (filled(arms, t, skip=("sol",), blocks=4) for t in (first, second))
    assert [r.usd for r in before._rows.values()] == [r.usd for r in after._rows.values()]
    assert np.allclose(before.c(["opus", "haiku"]), after.c(["opus", "haiku"]), rtol=0.03)
    assert before.support("opus") == after.support("opus")


def test_dollars_worked_out_from_tokens_move_with_the_table(tmp_path):
    """The store works them out again, so the rows of the new table have other dollars, and everything moves with it."""
    arms = models(opus=4.0, haiku=0.02)
    before = filled(arms, price_table(tmp_path), skip=("sol",), blocks=4)
    after = filled(arms, price_table(tmp_path, times=2.0), skip=("sol",), blocks=4,
                   change=lambda r, i: replace(r, usd=2 * r.usd))
    assert np.allclose(after.plan_price(list(MODELS)), 2 * np.array(before.plan_price(list(MODELS))), rtol=1e-6)


def test_before_any_run_a_plan_price_goes_with_the_table(tmp_path):
    one, two = (filled(models(), price_table(tmp_path, times=x), skip=MODELS) for x in (1.0, 2.0))
    assert np.allclose(np.array(two.plan_price(list(MODELS))), 2 * np.array(one.plan_price(list(MODELS))), rtol=1e-9)


def test_a_price_is_a_plan_price_and_no_hint_moves_with_it(tmp_path):
    arms = models()
    arms["sol"] = replace(arms["sol"], cost_hint_usd=0.4)
    prices = [filled(arms, price_table(tmp_path, times=x), skip=MODELS).plan_price(["sol", "haiku"]) for x in (1.0, 3.0)]
    assert prices[0][0] == prices[1][0] == 0.4 and prices[1][1] == pytest.approx(3 * prices[0][1])


@pytest.mark.parametrize("make", [FrontierEngine, full])
def test_nothing_outlives_a_price_table(tmp_path, make):
    """An engine on the first table, one on the second, and one on the first again: the first and the third are equal."""
    arms, tables = models(opus=4.0, haiku=0.02), [price_table(tmp_path, times=x) for x in (1.0, 2.0, 1.0)]
    engines = [filled(arms, t, skip=("sol",), make=make, blocks=2) for t in tables]
    prices = [e.plan_price(list(MODELS)) for e in engines]
    assert prices[0] == prices[2] != prices[1]
    assert all(np.array_equal(a, b) for a, b in zip(engines[0].c_interval(list(MODELS)[:2], 0.9),
                                                   engines[2].c_interval(list(MODELS)[:2], 0.9)))


def test_a_changed_price_table_goes_through_the_whole_path(tmp_path):
    """The glue warns, the plan price moves, what was paid does not, and nothing stops."""
    truth = builders.Truth({n: replace(a, usd=1.0 if n == "opus" else None) for n, a in models().items()}, TASKS)
    app = build(use={"engine": FrontierEngine})
    built = builders.build_log(truth, builders.Plan(blocks=2), 0)
    assert built.put(app.log).ok
    seen = []
    for rates in (None, RATES, {**RATES, SOL: (4.0, 20.0)}):  # the table of the define line, and two others
        app.prices = rates and price_table(tmp_path, rates).path
        look = pipeline.look(app, "exp-1")
        seen.append((look.engine.plan_price(["sol"])[0], look.engine.c(["opus"])[0],
                     "prices_changed" in {w["code"] for w in look.state.warnings}))
        assert math.isnan(look.engine.c(["sol"])[0])
    assert [warned for _, _, warned in seen] == [False, True, True]
    assert seen[2][0] == pytest.approx(2 * seen[1][0]) and seen[2][1] == seen[1][1]
