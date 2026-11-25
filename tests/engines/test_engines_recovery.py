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

import numpy as np
import pytest
from scipy.stats import norm

from loopmath.app import build
from loopmath.contracts import builders, goals, pipeline
from loopmath.contracts import state as st
from loopmath.contracts.fakes import FakeEngine
from loopmath.engines.frontier import FrontierEngine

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
    assert got["same_side"] >= SAME_SIDE, said
