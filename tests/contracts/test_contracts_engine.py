"""The exact engine against a calculation that conditions the joint normal of everything by brute force."""

import itertools

import numpy as np
import pytest

from loopmath.contracts import builders, fakes, testing
from loopmath.contracts import state as st

KEYS = ["a", "b", "c"]
TASKS = ["t1", "t2", "t3", "t4"]
NOISE, MEAN, MEAN_SD, TASK_SD = 0.1, 0.5, 0.3, 0.2


def made(rows=(), **more):
    found = testing.an_experiment(
        candidates=[{"name": "a", "base": True}, {"name": "b"}, {"name": "c"}], tasks={"ids": TASKS}, **more)
    design = fakes.FakeDesigner().design(found, [])
    engine = fakes.FakeEngine(found, design)
    engine.add(rows)
    return engine


def some_rows(n=18, seed=0):
    rng = np.random.default_rng(seed)
    quality = {"a": 0.4, "b": 0.5, "c": 0.7}
    out = []
    for i in range(n):
        key, task = KEYS[i % 3], TASKS[int(rng.integers(0, 4))]
        out.append(st.RunRow(f"r{i}", key, task, float(quality[key] + rng.normal(0, 0.1)), float(rng.uniform(0, 0.2)),
                             float(np.exp(rng.normal())), f"{task}#{i}", True))
    return out


def brute(rows, pairs=(), weights=None, planned=0.0):
    """Mean and covariance of the keys' mean quality. The joint normal of the key means, the task shifts, every reading
    and every planned run is written down whole, and conditioned on the readings (and, for the covariance, on the planned
    runs as well)."""
    weights = np.array(weights or [1.0] * 4)
    weights = weights / weights.sum()
    every = [(r.key, r.task) for r in rows] + list(pairs)
    size = 7 + len(every)
    cov = np.zeros((size, size))
    for i in range(3):
        cov[i, i] = MEAN_SD ** 2
    for j in range(4):
        cov[3 + j, 3 + j] = TASK_SD ** 2
    loads = np.zeros((len(every), 7))
    for n, (key, task) in enumerate(every):
        loads[n, KEYS.index(key)] = loads[n, 3 + TASKS.index(task)] = 1
    noise = [NOISE ** 2 + r.quality_sd ** 2 for r in rows] + [planned] * len(pairs)
    cov[7:, 7:] = loads @ cov[:7, :7] @ loads.T + np.diag(noise)
    cov[7:, :7] = loads @ cov[:7, :7]
    cov[:7, 7:] = cov[7:, :7].T
    mean = np.concatenate([[MEAN] * 3, [0.0] * 4, [MEAN] * len(every)])
    read = np.hstack([np.eye(3), np.tile(weights, (3, 1))])
    seen = np.arange(7, 7 + len(rows))
    gain = cov[:7][:, seen] @ np.linalg.inv(cov[np.ix_(seen, seen)]) if rows else np.zeros((7, 0))
    after_mean = mean[:7] + gain @ (np.array([r.quality for r in rows]) - mean[seen])
    both = np.arange(7, size)
    gain = cov[:7][:, both] @ np.linalg.inv(cov[np.ix_(both, both)]) if every else np.zeros((7, 0))
    after_cov = cov[:7, :7] - gain @ cov[both][:, :7]
    return read @ after_mean, read @ after_cov @ read.T


def planned_noise(rows):
    return NOISE ** 2 + float(np.mean([r.quality_sd ** 2 for r in rows])) if rows else NOISE ** 2


@pytest.mark.parametrize("seed", range(5))
def test_the_belief(seed):
    rows = some_rows(seed=seed)
    mean, cov = made(rows).normal(KEYS)
    want = brute(rows)
    assert np.allclose(mean, want[0], atol=1e-10) and np.allclose(cov, want[1], atol=1e-10)


def test_task_weights():
    rows = some_rows()
    mean, cov = made(rows, task_weights={"t1": 3.0, "t4": 0.5}).normal(KEYS)
    want = brute(rows, weights=[3.0, 1.0, 1.0, 0.5])
    assert np.allclose(mean, want[0], atol=1e-10) and np.allclose(cov, want[1], atol=1e-10)


@pytest.mark.parametrize("seed", range(5))
def test_one_run_of_a_block_and_whole_blocks(seed):
    rows = some_rows(seed=seed)
    engine, noise = made(rows), planned_noise(rows)
    blocks = [[(k, t) for k in KEYS] for t in TASKS] + [[("a", "t1")], [("a", "t1"), ("b", "t1")],
                                                       [(k, t) for k in KEYS for t in TASKS], [("c", "t2")] * 3]
    for pairs in blocks:
        want = brute(rows, pairs, planned=noise)[1]
        assert np.allclose(engine.lookahead_block(pairs, KEYS), want, atol=1e-10)
        part = engine.lookahead_block(pairs, ["c", "a"])
        assert np.allclose(part, want[np.ix_([2, 0], [2, 0])], atol=1e-10)


def test_lookahead_and_lookahead_pairs():
    rows = some_rows()
    engine, noise = made(rows), planned_noise(rows)
    _, before = brute(rows)
    for key, tasks in itertools.product(KEYS, ([TASKS[0]], TASKS[1:3], TASKS)):
        after = brute(rows, [(key, t) for t in tasks], planned=noise)[1]
        moved, s = before - after, KEYS.index(key)
        shift, var = engine.lookahead(key, tasks)
        assert np.allclose(shift, moved[:, s] / np.sqrt(moved[s, s]), atol=1e-10)
        assert np.allclose(var, np.diag(after), atol=1e-10)
    pairs = list(itertools.product(KEYS, TASKS))
    shift, var = engine.lookahead_pairs(pairs)
    for i, (key, task) in enumerate(pairs):
        after = brute(rows, [(key, task)], planned=noise)[1]
        moved, s = before - after, KEYS.index(key)
        assert np.allclose(shift[i], moved[:, s] / np.sqrt(moved[s, s]), atol=1e-10)
        assert np.allclose(var[i], np.diag(after), atol=1e-10)


def test_a_block_is_not_the_sum_of_its_runs():
    rows = some_rows()
    engine = made(rows)
    _, before = engine.normal(KEYS)
    block = [(k, "t1") for k in KEYS]
    together = before - engine.lookahead_block(block, KEYS)
    apart = sum(before - engine.lookahead_block([p], KEYS) for p in block)
    assert not np.allclose(together, apart, atol=1e-4)


def test_draws_of_cost_have_the_right_mean_and_range():
    rows = [st.RunRow(f"r{i}", "a", "t1", 0.5, 0.0, u, f"t1#{i}", True) for i, u in enumerate([1.0, 2.0, 4.0])]
    engine = made(rows)
    _, c = engine.draws(["a"], 200000, np.random.default_rng(0))
    assert abs(c.mean() / engine.c(["a"])[0] - 1) < 0.01
    lo, hi = engine.c_interval(["a"], 0.9)
    assert np.allclose(np.quantile(c, [0.05, 0.95]), [lo[0], hi[0]], rtol=0.01)


def test_a_candidate_that_is_free_some_of_the_time():
    rows = [st.RunRow(f"r{i}", "a", "t1", 0.5, 0.0, u, f"t1#{i}", True) for i, u in enumerate([0.0, 2.0])]
    half, whole = made(rows).c(["a"])[0], made(rows[1:]).c(["a"])[0]
    assert np.isclose(half, whole / 2)


def test_dollars_of_any_unit_give_the_same_cost():
    rows = some_rows()
    scaled = [st.RunRow(r.run, r.key, r.task, r.quality, r.quality_sd, r.usd * 1e-9, r.block, r.asked) for r in rows]
    assert np.allclose(made(scaled).c(KEYS) * 1e9, made(rows).c(KEYS), rtol=1e-9)


def test_a_stated_prior_is_one_more_observation():
    found = testing.an_experiment(candidates=[{"name": "a", "base": True}, {"name": "b"}, {"name": "c"}],
                                  tasks={"ids": TASKS})
    design = fakes.FakeDesigner().design(found, [])
    said = {"about": "quality", "candidate": "b", "versus": "a", "value": 0.2, "sd": 0.01}
    engine = fakes.FakeEngine(found, design, [said])
    mean, cov = engine.normal(["a", "b"])
    assert abs(mean[1] - mean[0] - 0.2) < 0.001
    assert np.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]) < 0.011
    assert engine.support("b")["prior_only"] and not engine.notes()
    cost = fakes.FakeEngine(found, design, [{"about": "cost", "candidate": "b", "value": 1.0, "sd": 1.0}])
    assert cost.notes() and np.isnan(cost.c(["b"])[0])


def test_effects_are_contrasts_of_the_listed_candidates():
    truth = builders.Truth(arms={"a": builders.Arm(0.4, parts={"p": 1, "q": "x"}, base=True),
                                 "b": builders.Arm(0.6, parts={"p": 2, "q": "x"}),
                                 "c": builders.Arm(0.6, parts={"p": 2, "q": "y"})},
                           tasks={t: 0.0 for t in TASKS})
    helper = TestHelper()
    engine, _, _ = helper.filled(truth, blocks=8)
    held = {(e["part"], e["value"]): e for e in engine.effects()}
    assert set(held) == {("p", "1"), ("p", "2"), ("q", "x"), ("q", "y")}
    assert abs(held[("p", "2")]["effect"] - 0.2) < 0.1 and held[("p", "1")]["effect"] == -held[("p", "2")]["effect"]


class TestHelper(testing.EngineThinContract):
    """The thin part alone, as a station that has not built the full part runs it."""

    def make(self, experiment, design, statements=(), prices=None):
        return fakes.FakeEngine(experiment, design, statements, prices)
