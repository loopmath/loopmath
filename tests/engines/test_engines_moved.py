"""The tests of `tests/frontier/test_frontier_cost_builder.py` and of `test_frontier_seam.py` that are about math the
engine carries, with their assertions as they were. What they read came from a command and now comes from the engine."""

import inspect

import numpy as np

from engine_worlds import planted
from loopmath.contracts import prices as price_tables
from loopmath.contracts.builders import Arm
from loopmath.engines import parts
from loopmath.engines.frontier import FrontierEngine
from loopmath.frontier import cost
from loopmath.price import load_prices



def engine_of(settings):
    """An engine on these settings, with the packaged prices and no run."""
    arms = {name: Arm(0.5, None, {"model": m, "effort": e}, base=i == 0) for i, (name, m, e) in enumerate(settings)}
    experiment, design, _ = planted(arms, {"t1": 0.0, "t2": 0.0}, blocks=1)
    return FrontierEngine(experiment, design, (), price_tables.load())


def test_anchor_order_is_tb_then_price_then_fallback():
    engine = engine_of([("tb", "claude-opus-4-7", "high"), ("price", "claude-haiku-5-5", "high"),
                        ("none", "no-such-model", "high")])
    anchor = engine._belief().cost.anchor
    rows = parts._benchmarks()
    rows = rows[(rows.model == "claude-opus-4-7") & (rows.cost > 0)]
    rows = rows[rows.bench.astype(float) == rows.bench.astype(float).max()]
    efforts = np.array([parts.LEVELS.get(str(e), 4) for e in rows.effort])
    assert np.isclose(anchor[0], np.exp(np.mean(np.log(rows.cost) + parts.COST_STEP * (2 - efforts))))
    rate = load_prices().rate
    price = [rate(m)["input"] + rate(m)["output"] for m in ("claude-opus-4-7", "claude-haiku-5-5")]
    assert np.isclose(anchor[1] / anchor[0], price[1] / price[0])  # one level shared with the TB-matched setting
    assert anchor[2] == 1.0


def test_a_fresh_frontier_prices_runs_inside_its_intervals_and_issues_under_50_usd():
    engine = engine_of([("opus-high", "claude-opus-4-7", "high"), ("haiku-low", "claude-haiku-5-5", "low")])
    belief = engine._belief()
    for usd, low, high in zip(belief.c(), *belief.c_interval(0.9)):
        assert 0 < low <= usd <= high
    assert all(price <= 50 for price in engine.plan_price(engine.keys))


def test_cost_model_protocol_methods():
    names = {"add", "fit", "refit", "per_run", "sample_mean"}
    assert names <= {n for n in vars(cost.CostModel) if not n.startswith("_")}
    for n in names:
        assert callable(getattr(cost.StudyCost, n))
    assert list(inspect.signature(cost.CostModel.sample_mean).parameters) == ["self", "K", "rng"]
