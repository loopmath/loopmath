"""Does the frontier engine know how far the runs of each candidate spread, and does it stay careful where it cannot?

A spread that is too small gives a wrong verdict; one that is too large only costs runs. So these worlds, unlike those of
`test_engines_recovery.py`, have one sided tolerances. In all of them every candidate has the same mean: nothing is better.

The worlds and the tolerances were written down on 2026-11-25, before the engine was changed for them, from the review of
the engine and from what the exact engine says of them when it is told the spread of each candidate. That one, at 50 seeds:

  its 80% ranges hold the truth in 70 to 100% of the cases, by candidate, and the ranges of the differences in 74 to 100%;
  its `sure` reaches the line of 0.95 for a candidate in 0 to 6 of the 50;
  its errors for the candidate that is not steady are 0.88 of its own sd (root mean square).

A later change of a tolerance is a change of what the test says, and needs its reason in the report of the lane.
"""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import norm

import test_engines_recovery as recovery
from loopmath.contracts import builders, goals
from loopmath.contracts.fakes import FakeEngine
from loopmath.engines.frontier import FrontierEngine

SEEDS = 50
LINE = 0.95
COVER_LEAST = 0.68  # the 80% ranges of a candidate hold the truth at least that often: two standard errors of 50 below
SURE_MOST = 6  # how often of 50 `sure` may reach the line for a candidate that is no better than the base
SD_LEAST = 0.85  # the sd of the candidate that is not steady, in the sd of the exact engine: no less than that
NOTHING = 1e-6  # what a score whose sd is 100000 may change
HALF = 0.015  # what a score that is worth half a run may change in a log of twenty runs of each candidate


def equal(count, tasks, blocks, sds, seed, shift=0.05, tossed=False):
    """Candidates with the same mean of 0.5, and their spreads by place: every run is drawn around the mean of its task,
    to one side or the other by just the spread where it is `tossed`."""
    truth = recovery.world([0.5] * count, tasks, blocks, shift=shift)[0](seed)
    experiment, design, rows = recovery.rows_of(truth, seed, blocks=blocks)
    rng, keys = np.random.default_rng([seed, 23]), list(truth.arms)
    sd = dict(zip(keys, sds))
    out = []
    for row in rows:
        noise = sd[row.key] * (rng.choice([-1.0, 1.0]) if tossed else rng.normal())
        out.append(replace(row, quality=float(np.clip(0.5 + truth.tasks[row.task] + noise, 0, 1)), quality_sd=0.0))
    return experiment, design, out, keys, builders.mean_quality(truth, keys[0]), sd


def told(experiment, design, rows, sd):
    """The exact engine, which is told the spread of each candidate's runs."""
    engine = FakeEngine(experiment, design, noise=0.01)
    engine.add([replace(r, quality_sd=math.hypot(r.quality_sd, sd[r.key])) for r in rows])
    return engine


def learned(experiment, design, rows, sd):
    """The frontier engine, which is told nothing."""
    engine = FrontierEngine(experiment, design)
    engine.add(rows)
    return engine


def measure(make, count, tasks, blocks, sds, **more):
    """What an engine says over the seeds, by candidate: whether its range holds the truth, and the range of its
    difference from the base; the errors; the sds; and `sure`, of every candidate but the base."""
    out = {k: [] for k in ("hit", "hit_c", "error", "sd", "sure")}
    for seed in range(SEEDS):
        experiment, design, rows, keys, mean, sd = equal(count, tasks, blocks, sds, seed, **more)
        engine = make(experiment, design, rows, sd)
        got, cov = engine.normal(keys)
        half = norm.ppf(0.9)
        spread = np.sqrt(np.diag(cov))
        apart = np.sqrt(np.diag(cov) + cov[0, 0] - 2 * cov[0])[1:]
        out["hit"].append(np.abs(got - mean) <= half * spread)
        out["hit_c"].append(np.abs(got[1:] - got[0]) <= half * apart)
        out["error"].append(got - mean)
        out["sd"].append(spread)
        out["sure"].append([goals.sure(engine, experiment, k) for k in keys[1:]])
    return {k: np.array(v) for k, v in out.items()}


WORLDS = {  # the candidates, the tasks, the blocks, and the spread of a run of each candidate
    "one is three times as noisy": dict(count=4, tasks=20, blocks=2, sds=[0.1, 0.1, 0.1, 0.3]),
    "the base is three times as noisy": dict(count=4, tasks=20, blocks=2, sds=[0.3, 0.1, 0.1, 0.1]),
    "seven are steady and one is not": dict(count=8, tasks=20, blocks=1, sds=[0.0] * 7 + [0.3], shift=0.0, tossed=True),
    "five runs each": dict(count=4, tasks=5, blocks=1, sds=[0.3] * 4),
    "three tasks twice": dict(count=2, tasks=3, blocks=2, sds=[0.3] * 2),
    "one run each": dict(count=4, tasks=1, blocks=1, sds=[0.3] * 4, shift=0.0, tossed=True),
}


def say(name, m):
    return (f"{name}: holds the truth {m['hit'].mean(0).round(2)}, of the difference {m['hit_c'].mean(0).round(2)}, "
            f"sure at the line {(m['sure'] >= LINE).sum(0)} of {SEEDS}, sd {m['sd'].mean(0).round(3)}")


@pytest.mark.parametrize("name", WORLDS)
def test_nothing_is_better(name):
    got = measure(learned, **WORLDS[name])
    said = say(name, got)
    print(said)
    assert got["hit"].mean(0).min() >= COVER_LEAST and got["hit_c"].mean(0).min() >= COVER_LEAST, said
    assert (got["sure"] >= LINE).sum(0).max() <= SURE_MOST, said


def test_a_candidate_that_is_not_steady_is_read_as_the_exact_engine_reads_it():
    world = WORLDS["seven are steady and one is not"]
    mine, exact = measure(learned, **world), measure(told, **world)
    error = float(np.sqrt(np.mean((mine["error"][:, -1] / exact["sd"][:, -1]) ** 2)))
    sd = float(np.mean(mine["sd"][:, -1] / exact["sd"][:, -1]))
    same = float(np.mean((mine["sure"][:, -1] >= LINE) == (exact["sure"][:, -1] >= LINE)))
    print(f"error {error:.3f}, sd {sd:.3f}, the same side of the line {same:.2f}")
    assert error <= recovery.MEANS_RMS and sd >= SD_LEAST and same >= recovery.SAME_SIDE


def test_one_run_of_two_candidates_says_little():
    """All four outcomes of two candidates that score 0.2 or 0.8 once, on one task. Their true means are 0.5."""
    experiment, design, rows, keys, _, sd = equal(2, 1, 1, [0.3] * 2, 0, shift=0.0)
    for one in (0.2, 0.8):
        for two in (0.2, 0.8):
            engine = learned(experiment, design, [replace(r, quality={keys[0]: one, keys[1]: two}[r.key]) for r in rows], sd)
            mean, cov = engine.normal(keys)
            assert np.all(np.abs(mean - 0.5) <= norm.ppf(0.9) * np.sqrt(np.diag(cov))), (one, two, mean)
            assert goals.sure(engine, experiment, keys[1]) < LINE


def test_a_pass_and_a_fail_with_a_huge_sd_say_nothing():
    """One run each, of a base that fails and a rival that passes: as if there were none."""
    experiment, design, rows, keys, _, _ = equal(2, 1, 1, [0.0] * 2, 0, shift=0.0)
    quiet = learned(experiment, design, [], None).normal(keys)
    for sd in (1e8, 1e5, 1e155):
        pair = [replace(r, quality=float(r.key == keys[1]), quality_sd=sd) for r in rows]
        for mine, theirs in zip(learned(experiment, design, pair, None).normal(keys), quiet):
            assert np.allclose(mine, theirs, rtol=0, atol=NOTHING), (sd, mine, theirs)


def test_a_late_score_that_says_next_to_nothing_changes_nothing():
    """The rival passed eight blocks, and the runs of the base wait for scores. Then comes one reading of the base. And a
    setting counts as seen once its runs are worth one pass or fail run: two readings of half a run, not one."""
    experiment, design, rows, keys, _, _ = equal(2, 1, 8, [0.0] * 2, 0, shift=0.0)
    passed = [replace(r, quality=1.0, quality_sd=0.0, direct_outcome=True) for r in rows if r.key == keys[1]]
    waits = [r for r in rows if r.key == keys[0]]
    plain = learned(experiment, design, passed, None)
    mean, cov = plain.normal(keys)
    for quality, sd in ((0.5, 1e5), (0.5, 1e155), (0.0, 1e8)):
        late = learned(experiment, design, [*passed, replace(waits[0], quality=quality, quality_sd=sd)], None)
        for mine, theirs in zip(late.normal(keys), (mean, cov)):
            assert np.allclose(mine, theirs, rtol=0, atol=NOTHING), (quality, sd, mine, theirs)
        assert abs(goals.sure(late, experiment, keys[1]) - goals.sure(plain, experiment, keys[1])) <= NOTHING
    halves = [replace(r, quality=0.0, quality_sd=0.5) for r in waits[:2]]
    for some, enough in ((halves[:1], False), (halves, True)):
        late = learned(experiment, design, [*passed, *some], None)
        assert (late._belief().refits[-1]["tasks"] is not None) == enough


def counted(*extra):
    """The base fails six times and its rival passes three times of six, on one task; and more scores of the base."""
    experiment, design, rows, keys, _, _ = equal(2, 1, 6, [0.0] * 2, 0, shift=0.0)
    seen, out = {}, []
    for row in rows:
        seen[row.key] = seen.get(row.key, 0) + 1
        out.append(replace(row, quality=float(row.key == keys[1] and seen[row.key] > 3), direct_outcome=True))
    out += [replace(out[0], run=f"more-{i}", key=keys[0], quality=q, quality_sd=sd, direct_outcome=False) for i, (q, sd) in enumerate(extra)]
    engine = learned(experiment, design, out, None)
    return engine, engine.normal(keys), goals.sure(engine, experiment, keys[1])


def test_one_uncertain_score_of_the_base_does_not_make_its_rival_win():
    _, (mean, cov), sure = counted()
    assert 0.85 < sure < LINE
    _, (near, _), less = counted((0.5, 0.5))
    assert near[0] >= mean[0] and less <= sure + 0.005, (near, mean, less, sure)
    for sd in (1e5, 1e155):
        _, (same, same_cov), as_sure = counted((0.5, sd))
        assert np.allclose(same, mean, rtol=0, atol=NOTHING) and np.allclose(same_cov, cov, rtol=0, atol=NOTHING)
        assert abs(as_sure - sure) <= 0.001, (as_sure, sure)


@pytest.mark.parametrize("sd, most", [(0.5, HALF), (1e5, NOTHING), (1e155, NOTHING)])
def test_one_uncertain_score_among_passes_and_fails_changes_next_to_nothing(sd, most):
    experiment, design, rows = recovery.tosses()
    plain = learned(experiment, design, rows, None).normal(design.listed)
    mixed = learned(experiment, design, [*rows, replace(rows[0], run="more", quality=0.5, quality_sd=sd, direct_outcome=False)], None)
    for mine, theirs in zip(mixed.normal(design.listed), plain):
        assert np.allclose(mine, theirs, rtol=0, atol=most)


def test_a_direct_pass_one_float_step_off_the_end_counts_as_on_it():
    """A declared pass is fitted on its endpoint even after roundoff."""
    experiment, design, rows, keys, _, _ = equal(2, 8, 1, [0.1] * 2, 0)
    tops, seen = sorted(r.run for r in rows if r.key == keys[1])[:2], []
    for top in (1.0, float(np.nextafter(1.0, 0.0)), 1.0 - 2 ** -52):
        engine = learned(experiment, design, [replace(r, quality=top, direct_outcome=True) if r.run in tops else r for r in rows], None)
        seen.append((goals.sure(engine, experiment, keys[1]), engine._belief().post.z.copy()))
    for sure, z in seen[1:]:
        assert sure == seen[0][0] and np.array_equal(z, seen[0][1]), (sure, seen[0][0], z - seen[0][1])


def test_a_direct_pass_enters_a_mixed_frontier_fit_once_with_unit_weight(monkeypatch):
    from loopmath.app import build
    from loopmath.contracts import pipeline, testing
    from loopmath.frontier.belief import AdaptiveBelief, RUN_VARIANCE, run_weight
    from loopmath.score import JudgeScorer

    app = build(use={"engine": FrontierEngine, "scorer": JudgeScorer})
    testing.define(app, testing.a_truth(judges={"j1": builders.Reader()}), builders.Plan())
    rows = [testing.a_row("pass", experiment="exp-1", arm="old", cost={"usd": 1},
                          outcome={"accepted": True, "by": "j1", "observed_at": testing.AT}),
            testing.a_score("grade-pass", "pass", value=0)]
    # Distinct costs identify the rows at the input to the belief, including three qualities of 1.
    for i, (value, sd) in enumerate([(0.6, 0.1)] * 6 + [(1.0, 0.0), (1.0, 0.35)], 2):
        rows.extend([testing.a_row(f"r{i}", experiment="exp-1", arm="old", cost={"usd": i}),
                     testing.a_score(f"s{i}", f"r{i}", value=value, sd=sd)])
    assert app.log.append(rows).ok
    look = pipeline.look(app, "exp-1")
    observed = {}
    add = AdaptiveBelief.add

    def record(belief, s, t, quality, usd, weight):
        observed.setdefault(belief, []).append((usd, quality, weight))
        return add(belief, s, t, quality, usd, weight=weight)

    monkeypatch.setattr(AdaptiveBelief, "add", record)
    look.engine.normal([look.design.key_of("old")])
    final = next(reversed(observed.values()))
    assert sorted(usd for usd, _, _ in final) == list(range(1, 10))
    fed = {usd: (quality, weight) for usd, quality, weight in final}
    assert fed[1] == (1.0, 1.0)
    assert look.scores.quality["r8"] == (1.0, 0.0) and look.scores.quality["r9"] == (1.0, 0.35)
    spread = RUN_VARIANCE / fed[8][1]  # undo run_weight for the judge that stated zero sd
    assert fed[8][1] > 1.0
    assert fed[9][1] == pytest.approx(run_weight(0.35, spread))
    assert all(fed[i][1] == pytest.approx(run_weight(0.1, spread)) for i in range(2, 8))


def test_mixed_frontier_uses_the_posterior_weights_for_residual_spread(monkeypatch):
    from loopmath.app import build
    from loopmath.contracts import pipeline, testing
    from loopmath.experiment import PartsDesigner
    from loopmath.frontier.belief import AdaptiveBelief
    from loopmath.score import JudgeScorer

    app = build(use={"designer": PartsDesigner, "engine": FrontierEngine, "scorer": JudgeScorer})
    testing.define(app, testing.a_truth(judges={"j1": builders.Reader()}), builders.Plan())
    rows = [testing.a_row("pass", experiment="exp-1", arm="old", outcome={
        "accepted": True, "by": "j1", "observed_at": testing.AT}), testing.a_score("grade", "pass", value=0)]
    for i in range(6):
        rows.extend([testing.a_row(str(i), experiment="exp-1", arm="old"),
                     testing.a_score(f"grade{i}", str(i), value=0.6)])
    assert app.log.append(rows).ok
    observed = {}
    add = AdaptiveBelief.add

    def record(belief, s, t, quality, usd, weight):
        observed.setdefault(belief, []).append((quality, weight))
        return add(belief, s, t, quality, usd, weight=weight)

    monkeypatch.setattr(AdaptiveBelief, "add", record)
    look = pipeline.look(app, "exp-1")
    mean, _ = look.engine.normal([look.design.key_of("old")])
    final = next(reversed(observed.values()))
    assert [w for quality, w in final if quality == 1] == [1.0]
    # The independent reference gives the pass variance 0.25 in both the fit and its residual leverage.
    assert [w for quality, w in final if quality == 0.6] == pytest.approx([1.981283971] * 6, rel=0, abs=1e-8)
    assert mean[0] == pytest.approx(0.580088209, rel=0, abs=1e-8)


def test_eight_equal_candidates_do_not_give_a_false_95_percent_signal():
    experiment, design, rows, keys, _, sd = equal(8, 3, 1, [0.4] + [0.02] * 7, 0, shift=0.0, tossed=True)
    engine = learned(experiment, design, rows, sd)
    assert max(goals.sure(engine, experiment, key) for key in keys[1:]) < LINE


def test_four_grades_including_two_perfect_scores_are_fitted_as_grades():
    experiment, design, rows, keys, _, _ = equal(2, 4, 1, [0.0] * 2, 0)
    own = [r for r in rows if r.key == keys[1]]
    grades = [replace(r, quality=q) for r, q in zip(own, (0.9, 1.0, 1.0, 0.95))]
    almost = [replace(r, quality=min(r.quality, 1 - 1e-7)) for r in grades]

    def variance(observations):
        return learned(experiment, design, observations, None).normal([keys[1]])[1][0, 0]

    assert variance(grades) == pytest.approx(variance(almost), abs=1e-7)
