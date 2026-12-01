"""The pin for D19: on a grid of models and efforts given as parts, the engine has the posterior of today's frontier on the
same data. It is the proof that the tuning was kept.

`Q` to `DRAW_COST` are what the code of e8fdd45, before the rewrite, says of the runs of `data()`: its
`frontier.commands._new_belief` on the six settings with the packaged prices (`RATES`), at equal task weights, the runs
added in this order, then a full refit. They are compared to `ACROSS`, for another machine. In this tree the same calls
are made beside the engine, with the runs in the order the engine fits them (`content`, made from what they hold and not
from their ids), and compared to the last bit, as the base's own tests of a rebuild are. In the order of `data()` the
two differ by roundoff only, at most 1e-15 of a number.
"""

import numpy as np
import pytest
from engine_worlds import RATES, planted, price_table, with_columns

from loopmath.contracts import builders
from loopmath.contracts.state import RunRow
from loopmath.engines.frontier import FrontierEngine, content

MODELS = tuple(RATES)
EFFORTS = ("low", "high")
TASKS = 8
ACROSS = 1e-7  # for numbers of another run of the fit, which ends within about 1e-8 of the mode

Q = [0.3720122389761509, 0.4514830641813836, 0.5127721231490138, 0.6144227637968476, 0.7528015591367643,
     0.8261507411471454]
COV_FIRST = [0.009246046559520776, 0.0025381974007067033, 0.0016005353585896477, -0.0009391197752295867,
             0.0009968260001284787, -0.0006327046743536588]
VARIANCES = [0.009246046559520776, 0.009208343896126079, 0.009958627188833825, 0.008806980867218003,
             0.007709958678277042, 0.005024660642550528]
BY_TASK_FIRST = [0.3951798952257362, 0.3586213913043268, 0.3951798952257362, 0.33304225538767573, 0.42877046588006207,
                 0.3292503159656469, 0.4068033768543763, 0.3292503159656469]
COST = [0.06367792582188056, 0.12342662071127623, 0.18466721708776915, 0.2521256246849745, 0.30737549991094715,
        0.38313402140314085]
COST_LOW = [0.05590742924489932, 0.10835488896104954, 0.16211417345655704, 0.22132870016109066, 0.2698670503331945,
            0.3363491936107513]
COST_HIGH = [0.07209630883918824, 0.13975592369606632, 0.2091023524866554, 0.28549308898438214, 0.348011319231205,
             0.43382253157395556]
LOOK_SHIFT = [0.008541305420533203, 0.031039618566064242, -0.0029014903496657443, 0.00562764368103615,
              -0.0020565809854850457, 0.0031252411664491483]
LOOK_AFTER = [0.009173086996294037, 0.008244885975399319, 0.00995020085949395, 0.008775305688164387,
              0.007705728032041291, 0.005014892212474936]
DRAW = [0.6076753630022304, 0.3093286812689064, 0.640802608698763, 0.5253276315101066, 0.7765050163242581,
        0.7488356386710282]
DRAW_COST = [0.0613421998840656, 0.11303853215938377, 0.1846752673779136, 0.2501165632265553, 0.3419823663061843,
             0.4065226852982184]


def data():
    """Two runs of each of six settings on each of eight tasks: run, setting, task, passed, dollars."""
    out = []
    for s in range(len(MODELS) * len(EFFORTS)):
        for t in range(TASKS):
            for rep in range(2):
                passed = int((7 * s + 3 * t + 5 * rep) % 11 < 4 + s)
                usd = round(0.05 * (1 + s) * (1 + ((3 * t + rep) % 5) / 10), 4)
                out.append((f"r{len(out):03d}", s, t, passed, usd))
    return out


def grid(models=MODELS, efforts=EFFORTS, columns=True):
    """The experiment, the design and the rows. The names say nothing; the first setting is the base."""
    settings = [(m, e) for m in models for e in efforts]
    arms = {f"k{i}": builders.Arm(0.5, 1.0, {"model": m, "effort": e}, base=i == 0)
            for i, (m, e) in enumerate(settings)}
    experiment, design, _ = planted(arms, {f"t{t}": 0.0 for t in range(TASKS)}, blocks=1)
    if columns:
        design = with_columns(design, "k0", {k: dict(a.parts) for k, a in arms.items()})
        assert len(design.columns) == len(models) + len(efforts) - 2  # a main effect each, and nothing more
    rows = [RunRow(run, f"k{s}", f"t{t}", float(passed), 0.0, usd, f"t{t}#1", True, direct_outcome=True)
            for run, s, t, passed, usd in data() if s < len(settings)]
    return experiment, design, rows, settings


def engine_of(experiment, design, rows, prices):
    engine = FrontierEngine(experiment, design, (), prices)
    engine.add(rows)
    assert engine.keys == list(design.listed) and engine.notes() == []
    return engine


def today_of(settings, rows, prices):
    """The belief of `frontier.commands`, in this tree, on the same runs in the engine's order."""
    commands = pytest.importorskip("loopmath.frontier.commands")
    rec = {"settings": [{"name": f"{m} {e}", "model": m, "effort": e} for m, e in settings], "prices": prices.path,
           "config": {"policy": {"refit_every": 20}},
           "tasks": [{"id": f"t{t}", "weight": 1 / TASKS} for t in range(TASKS)]}
    belief = commands._new_belief(rec)
    for row in sorted(rows, key=content):
        belief.add(int(row.key[1:]), int(row.task[1:]), int(row.quality), row.usd)
    belief.refit()
    return belief


@pytest.fixture
def prices(tmp_path):
    return price_table(tmp_path)


def close(one, two):
    return np.allclose(one, two, rtol=0, atol=ACROSS)


@pytest.mark.parametrize("columns", [True, False])
def test_a_grid_given_as_parts_has_the_posterior_of_the_frontier_before_the_rewrite(columns, prices):
    experiment, design, rows, _ = grid(columns=columns)
    engine = engine_of(experiment, design, rows, prices)
    mean, cov = engine.normal(engine.keys)
    assert close(mean, Q) and close(cov[0], COV_FIRST) and close(np.diag(cov), VARIANCES)
    assert close(engine.by_task(engine.keys[:1], experiment.tasks)[0], [BY_TASK_FIRST])
    assert close(engine.c(engine.keys), COST)
    assert all(close(*ends) for ends in zip(engine.c_interval(engine.keys, 0.9), (COST_LOW, COST_HIGH)))
    assert all(close(*ends) for ends in zip(engine.lookahead("k1", ["t0", "t3", "t3"]), (LOOK_SHIFT, LOOK_AFTER)))
    q, c = engine.draws(engine.keys, 3, np.random.default_rng(3))
    assert close(q[0], DRAW) and close(c[0], DRAW_COST)


@pytest.mark.parametrize("columns", [True, False])
def test_a_grid_given_as_parts_has_the_posterior_of_todays_frontier_to_the_last_bit(columns, prices):
    experiment, design, rows, settings = grid(columns=columns)
    engine, today = engine_of(experiment, design, rows, prices), today_of(settings, rows, prices)
    theirs, keys = today.worlds(), engine.keys
    q, c = theirs.to_qc(*theirs.sample_latent(50, np.random.default_rng(3)))
    pairs = [(k, t) for k in keys for t in experiment.tasks]
    for mine, other in (
            (engine.normal(keys)[0], today.normal()[0]), (engine.normal(keys)[1], today.normal()[1]),
            (engine.by_task(keys, experiment.tasks)[0], today.p()),
            (engine.by_task(keys, experiment.tasks)[1], today.p_sd()),
            (engine.c(keys), today.c()), (engine.c_by_task(keys, experiment.tasks), today.c_pair()),
            (engine.c_interval(keys, 0.9)[0], today.c_interval(0.9)[0]),
            (engine.c_interval(keys, 0.9)[1], today.c_interval(0.9)[1]),
            (engine.draws(keys, 50, np.random.default_rng(3))[0], q),
            (engine.draws(keys, 50, np.random.default_rng(3))[1], c),
            (engine.lookahead("k4", ["t1", "t6"])[0], today.lookahead(4, [1, 6])[0]),
            (engine.lookahead("k4", ["t1", "t6"])[1], today.lookahead(4, [1, 6])[1]),
            (engine.lookahead_pairs(pairs)[0], np.vstack([today.lookahead_pairs(s, range(TASKS))[0] for s in range(6)])),
            (engine.lookahead_pairs(pairs)[1], np.vstack([today.lookahead_pairs(s, range(TASKS))[1] for s in range(6)]))):
        assert np.array_equal(mine, other)


def test_a_model_nobody_knows_has_the_quality_of_today(prices):
    """Its quality too. Its cost is not: today's has an anchor of 1 dollar, which no one stated (contracts 3.11)."""
    models = ("claude-opus-4-7", "my-own-model", "another")
    experiment, design, rows, settings = grid(models)
    engine, today = engine_of(experiment, design, rows, prices), today_of(settings, rows, prices)
    for mine, other in zip(engine.normal(engine.keys), today.normal()):
        assert np.array_equal(mine, other)


def test_with_no_run_a_candidate_is_planned_at_the_anchor_of_today(prices):
    experiment, design, rows, settings = grid()
    engine, today = engine_of(experiment, design, [], prices), today_of(settings, [], prices)
    assert np.isnan(engine.c(engine.keys)).all()
    assert np.array_equal(engine.plan_price(engine.keys), today.c())
    assert np.allclose(engine.plan_price(engine.keys), today.cost.anchor, rtol=1e-12)
