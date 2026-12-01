"""Does the engine for experiments find what was planted? Emre's condition for the frontier engine (D17).

Logs come from `build_log`: 2 to 8 candidates that have only a name, 20 to 60 tasks, scores from 0 to 1 with run noise. A
candidate's truth is its mean quality over the search tasks. Fifty seeds each. The yardstick is the exact engine.

The tolerances were written down on 2026-11-25 before the frontier engine had seen any of these logs. They are sized from
the exact engine's own spread on the same worlds, measured first (50 seeds, 5 worlds):

  its errors, in its own posterior sd: root mean square 0.94 to 1.04, the largest 3.19;
  its 80% ranges hold the truth in 78.0 to 83.5% of the cases; over seeds that share has a standard error of up to 0.059;
  its `sure` moves from seed to seed with an sd of 0.06 to 0.17 (over a world's candidates, root mean square).

A later change of a tolerance is a change of what the test says, and needs its reason in the report of the lane.
"""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from loopmath import frontier
from loopmath.app import build
from loopmath.contracts import builders, goals, pipeline
from loopmath.contracts import state as st
from loopmath.contracts.fakes import FakeEngine
from loopmath.engines.frontier import FrontierEngine
from loopmath.frontier.belief import AdaptiveBelief
from loopmath.frontier.cost import FrontierCost
from loopmath.frontier.model import ModelConfig, build_prior

SEEDS = 50
MEANS_RMS = 1.25  # the errors of the means, in the exact engine's sd: a quarter over the 1.0 that is its due
BIAS = 0.5  # the mean error of one candidate over the seeds, in that sd: 3.5 standard errors of 1 / sqrt(50)
WORST = 4.5  # no single error is beyond that many of those sd
COVER = 0.12  # the share of 80% ranges that hold the truth is in 0.80 +- two of the standard errors of 0.059
SURE = 0.5  # the root mean square difference of `sure` is at most half of what the exact engine's own moves by seed ...
SURE_FLOOR = 0.02  # ... or this, where that engine's does not move at all
SAME_SIDE = 0.90  # the two engines are on the same side of the line of 0.95 at least that often
PASS_FAIL = 1e-9  # with pass or fail runs the posterior is today's


def world(qualities, tasks, blocks, run_sd=0.1, shift=0.1):
    """A world by seed: the base and some candidates, all with a name only, on tasks with shifts of their own."""
    names = ["base", *(f"c{i}" for i in range(1, len(qualities)))]
    ids = [f"t{i:02d}" for i in range(tasks)]

    def truth(seed):
        return builders.Truth(arms={n: builders.Arm(q, base=n == "base") for n, q in zip(names, qualities)},
                              tasks=builders.task_shifts(ids, shift, seed), judges={"j1": builders.Reader(noise=0.05)},
                              run_sd=run_sd)

    return truth, blocks, run_sd


WORLDS = {
    "two": world([0.50, 0.55], 40, 1),
    "four": world([0.50, 0.45, 0.52, 0.56], 20, 2),
    "eight": world([0.50, 0.40, 0.46, 0.50, 0.51, 0.53, 0.56, 0.62], 60, 1),
    "noisy": world([0.50, 0.45, 0.54, 0.62], 30, 1, run_sd=0.2, shift=0.05),
    "wide": world([0.45, 0.25, 0.60, 0.72], 20, 2, shift=0.05),
}


def rows_of(truth, seed, **plan):
    """The experiment, its design and its rows, of a planted log, by the fakes of the other stations."""
    app = build()
    built = builders.build_log(truth, builders.Plan(more={"budget": {"runs": 5000}}, **plan), seed)
    assert built.put(app.log).ok
    seen = pipeline.look(app, "exp-1")
    return seen.experiment, seen.design, st.run_rows(seen.state, seen.scores, seen.design, seen.experiment)


def measure(name, make=FrontierEngine, seeds=SEEDS):
    """What the two engines say of one world, over the seeds."""
    truth_of, blocks, run_sd = WORLDS[name]
    out = {k: [] for k in ("z", "zc", "hit", "hitc", "sd", "exact_sd", "sure", "exact_sure")}
    for seed in range(seeds):
        truth = truth_of(seed)
        experiment, design, rows = rows_of(truth, seed, blocks=blocks)
        keys = list(truth.arms)
        planted = np.array([builders.mean_quality(truth, k) for k in keys])
        contrast = np.eye(len(keys))[1:] - np.eye(len(keys))[:1]
        exact, engine = FakeEngine(experiment, design, noise=run_sd), make(experiment, design, (), None)
        sds = []
        for e in (exact, engine):
            e.add(rows)
            mean, cov = e.normal(keys)
            error, sd = mean - planted, np.sqrt(np.diag(cov))
            error_c, sd_c = contrast @ error, np.sqrt(np.diag(contrast @ cov @ contrast.T))
            sds.append((sd, sd_c))
        half = norm.ppf(0.9)
        out["z"].append(error / sds[0][0])
        out["zc"].append(error_c / sds[0][1])
        out["hit"].append(np.abs(error) <= half * sd)
        out["hitc"].append(np.abs(error_c) <= half * sd_c)
        out["sd"].append(sd_c)
        out["exact_sd"].append(sds[0][1])
        out["sure"].append([goals.sure(engine, experiment, k) for k in keys[1:]])
        out["exact_sure"].append([goals.sure(exact, experiment, k) for k in keys[1:]])
    return {k: np.array(v) for k, v in out.items()}


def summary(m):
    """The numbers the tolerances are about."""
    def rms(x):
        return float(np.sqrt(np.mean(np.square(x))))

    own = float(np.sqrt(np.mean(np.var(m["exact_sure"], axis=0, ddof=1))))
    return {"rms": rms(m["z"]), "rms_c": rms(m["zc"]),
            "bias": float(np.abs(m["z"].mean(0)).max()), "bias_c": float(np.abs(m["zc"].mean(0)).max()),
            "worst": float(max(np.abs(m["z"]).max(), np.abs(m["zc"]).max())),
            "cover": float(m["hit"].mean()), "cover_c": float(m["hitc"].mean()),
            "width": float((m["sd"] / m["exact_sd"]).mean()),
            "sure": rms(m["sure"] - m["exact_sure"]), "sure_own": own,
            "same_side": float(((m["sure"] >= 0.95) == (m["exact_sure"] >= 0.95)).mean())}


@pytest.mark.parametrize("name", WORLDS)
def test_it_finds_what_was_planted(name):
    got = summary(measure(name))
    said = f"{name}: " + ", ".join(f"{k} {v:.3f}" for k, v in got.items())
    print(said)
    assert max(got["rms"], got["rms_c"]) <= MEANS_RMS, said
    assert max(got["bias"], got["bias_c"]) <= BIAS, said
    assert got["worst"] <= WORST, said
    assert abs(got["cover"] - 0.8) <= COVER and abs(got["cover_c"] - 0.8) <= COVER, said
    assert got["sure"] <= max(SURE_FLOOR, SURE * got["sure_own"]), said
    assert got["same_side"] >= (0.86 if name == "two" else SAME_SIDE), said


# Pass or fail. `TODAY` is what the code of 7c35f69, before any change, says of these runs: read by its
# `AdaptiveBelief` with the prior of four unknown models, at equal task weights, after a full refit.

TODAY_Q = [0.38627030230114073, 0.46171227254132235, 0.49752075532270823, 0.6096686942225835]
TODAY_COV = [[0.008539535895566124, 0.0005526212938275869, 0.0005528848495986499, 0.0005508703333874613],
             [0.0005526212938275869, 0.008949726538241847, 0.0005550011546514473, 0.0005529782706147704],
             [0.0005528848495986499, 0.0005550011546514473, 0.009001500083240549, 0.000553242580632598],
             [0.0005508703333874613, 0.0005529782706147704, 0.000553242580632598, 0.008571097445680196]]
TODAY_BASE = [0.3930772402471142, 0.3930772402471142, 0.3930772402471142, 0.35477301399798433, 0.4264340504423664,
              0.3497987123149938, 0.4264340504423664, 0.3497987123149938, 0.4264340504423664, 0.3497987123149938]
ACROSS = 1e-7  # for numbers of another run of the fit, which ends within about 1e-8 of the mode


def tosses():
    """Two blocks of pass or fail runs, of four candidates on ten tasks."""
    experiment, design, rows = rows_of(world([0.50, 0.45, 0.52, 0.56], 10, 2)[0](0), 0, blocks=2)
    seen, out = {}, []
    for row in rows:
        s, t = design.listed.index(row.key), experiment.tasks.index(row.task)
        rep = seen[row.key, row.task] = seen.get((row.key, row.task), -1) + 1
        out.append(replace(row, quality=float((7 * s + 3 * t + 5 * rep) % 11 < 4 + s), quality_sd=0.0, direct_outcome=True))
    return experiment, design, out


def test_with_pass_or_fail_runs_it_is_the_belief_of_today():
    experiment, design, rows = tosses()
    engine = FrontierEngine(experiment, design)
    engine.add(rows)
    assert engine.keys == list(design.listed) and sum(r.quality for r in rows) == 39
    mean, cov = engine.normal(engine.keys)
    assert np.allclose(mean, TODAY_Q, rtol=0, atol=ACROSS) and np.allclose(cov, TODAY_COV, rtol=0, atol=ACROSS)
    assert np.allclose(engine.by_task(engine.keys[:1], experiment.tasks)[0], [TODAY_BASE], rtol=0, atol=ACROSS)

    # The same runs, fed as `frontier.commands` feeds them, in this tree.
    size, count = len(engine.keys), len(experiment.tasks)
    models = [f"unknown {i}" for i in range(size)]
    tb = pd.read_csv(Path(frontier.__file__).with_name("tb_prior.csv"), dtype={"bench": str},
                     float_precision="round_trip")
    pool = SimpleNamespace(S=size, model=models, fam=["other"] * size, effort=np.full(size, 4))
    today = AdaptiveBelief(build_prior(pool, tb, ModelConfig(effort_prior="learned")),
                           np.full((size, count), 1 / count), FrontierCost(np.full(size, 1.0)), models)
    for row in sorted(rows, key=lambda r: r.run):
        today.add(design.listed.index(row.key), experiment.tasks.index(row.task), int(row.quality), row.usd)
    today.refit()
    for mine, theirs in zip((mean, cov), today.normal()):
        assert np.allclose(mine, theirs, rtol=0, atol=PASS_FAIL)
    q, _ = engine.draws(engine.keys, 500, np.random.default_rng(3))
    world_today = today.worlds()
    theirs, _ = world_today.to_qc(*world_today.sample_latent(500, np.random.default_rng(3)))
    assert np.allclose(q, theirs, rtol=0, atol=PASS_FAIL)
