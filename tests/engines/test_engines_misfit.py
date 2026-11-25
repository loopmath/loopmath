"""What does not fit: the runs whose task was drawn at random, against what was predicted of them (`frontier.misfit`)."""

import math
from dataclasses import dataclass

import numpy as np
import pytest
from engine_worlds import planted

from loopmath.contracts.builders import Arm
from loopmath.contracts.state import RunRow
from loopmath.engines.frontier import FrontierEngine
from loopmath.frontier.misfit import Monitor

KEYS, TASKS = ("old", "new"), 8


def engine_of(rows):
    arms = {"old": Arm(0.5, 1.0, {"prompt": "v1"}, base=True), "new": Arm(0.5, 1.0, {"prompt": "v2"})}
    experiment, design, _ = planted(arms, {f"t{t}": 0.0 for t in range(TASKS)}, blocks=1)
    engine = FrontierEngine(experiment, design)
    engine.add(rows)
    return engine


def drawn(seed, blocks=20, quality=lambda key, t: 0.5, predicted=lambda key, t: 0.5, said=None, toss=False, sd=0.1):
    """Runs of both candidates on every task of a block, drawn at random. `said` changes what stands in `chosen`."""
    rng, rows = np.random.default_rng(seed), []
    for b in range(blocks):
        for t in range(TASKS):
            for key in KEYS:
                mean = quality(key, t)
                y = float(rng.random() < mean) if toss else float(np.clip(rng.normal(mean, sd), 0, 1))
                chosen = {"by": "draw", "p": 0.5, "predicted": predicted(key, t), **(said or {})}
                rows.append(RunRow(f"r{b:03d}-{t}-{key}", key, f"t{t}", y, 0.0, 1.0, f"t{t}#{b + 1}", True, chosen))
    return rows


def test_a_key_whose_runs_fit_has_nothing():
    engine = engine_of(drawn(1))
    assert [engine.misfit(k) for k in KEYS] == [None, None]


@pytest.mark.parametrize("toss", [False, True])
@pytest.mark.parametrize("by, way", [(0.2, "higher"), (-0.2, "lower")])
def test_runs_that_score_other_than_was_predicted_are_found(toss, by, way):
    rows = drawn(2, blocks=30, quality=lambda k, t: 0.5 + by * (k == "new"), toss=toss)
    engine = engine_of(rows)
    assert engine.misfit("new") == f"its runs score {way} than was predicted of them"
    assert engine.misfit("old") is None


def test_a_candidate_that_does_better_on_some_tasks_is_found():
    """On the first four tasks it is better than it was predicted to be, on the other four worse: on average it fits."""
    engine = engine_of(drawn(3, blocks=40, quality=lambda k, t: 0.5 + 0.2 * (k == "new") * (1 if t < 4 else -1)))
    assert engine.misfit("new") == "on some tasks it keeps scoring higher than was predicted, and on others lower"
    assert engine.misfit("old") is None or engine.misfit("old").startswith("over all candidates, some tasks keep")


def test_a_model_that_is_wrong_on_some_tasks_for_everyone_is_found():
    engine = engine_of(drawn(4, blocks=40, quality=lambda k, t: 0.5 + 0.2 * (1 if t < 4 else -1)))
    assert all("tasks" in engine.misfit(k) for k in KEYS)
    both = [engine_of(drawn(seed, blocks=40, quality=lambda k, t: 0.5 + 0.1 * (1 if t < 4 else -1))) for seed in range(8)]
    whole = "over all candidates, some tasks keep scoring higher than was predicted, and others lower"
    assert any(all(e.misfit(k) == whole for k in KEYS) for e in both)  # found in both, where neither alone is plain


@pytest.mark.parametrize("toss, sd", [(False, 0.1), (False, 0.3), (True, 0.0)])
def test_what_fits_is_seldom_taken_for_what_does_not(toss, sd):
    """The test is bounded at any number of looks, for pass or fail and for scores: few of 60 fits that are good raise a
    flag. Its level is 0.05, and scores raise fewer, since they vary less than a toss."""
    flags = 0
    for seed in range(30):
        engine = engine_of(drawn(seed, blocks=15, toss=toss, sd=sd))
        flags += sum(engine.misfit(k) is not None for k in KEYS)
    assert flags <= 8


@pytest.mark.parametrize("said", [{"by": "plan"}, {"by": None}, {"p": None}, {"p": 0.0}, {"p": 1.5}, {"predicted": None},
                                  {"predicted": -0.1}, {"predicted": 1.1}, {"predicted": math.nan}, {"p": True}])
def test_a_run_that_was_not_drawn_or_has_no_prediction_is_not_read(said):
    engine = engine_of(drawn(5, quality=lambda k, t: 0.9, said=said))
    assert [engine.misfit(k) for k in KEYS] == ["not checked"] * 2


def test_a_run_with_no_choice_at_all_is_not_read():
    rows = [RunRow(r.run, r.key, r.task, r.quality, r.quality_sd, r.usd, r.block, r.asked) for r in drawn(5)]
    assert engine_of(rows).misfit("new") == "not checked"


def test_a_key_with_no_such_run_is_not_checked_though_others_have_some():
    rows = [r for r in drawn(6) if r.key == "old"]
    engine = engine_of(rows)
    assert engine.misfit("old") is None and engine.misfit("new") == "not checked"


def test_the_misfit_does_not_depend_on_the_order_of_the_rows():
    rows = drawn(7, blocks=40, quality=lambda k, t: 0.5 + 0.2 * (k == "new") * (1 if t < 4 else -1))
    one, two = engine_of(rows), FrontierEngine(*_of(rows))
    for r in rows[::-1]:
        two.add([r])
    assert [one.misfit(k) for k in KEYS] == [two.misfit(k) for k in KEYS]


def _of(rows):
    arms = {"old": Arm(0.5, 1.0, {"prompt": "v1"}, base=True), "new": Arm(0.5, 1.0, {"prompt": "v2"})}
    experiment, design, _ = planted(arms, {f"t{t}": 0.0 for t in range(TASKS)}, blocks=1)
    return experiment, design


def test_it_is_the_monitor_of_the_frontier():
    """The engine feeds it the probes of a block and then ticks, and reads the flags it latches."""
    rows = drawn(8, blocks=30, quality=lambda k, t: 0.5 + 0.2 * (k == "new"))
    engine, monitor = engine_of(rows), Monitor(["m0", "m1"], TASKS)
    for b in range(30):
        for t in range(TASKS):
            for s, key in enumerate(KEYS):
                r = next(x for x in rows if x.run == f"r{b:03d}-{t}-{key}")
                monitor.probe(s, t, r.quality, 0.5)
            monitor.tick()
    assert np.array_equal(engine._monitor().sum, monitor.sum) and np.array_equal(engine._monitor().on, monitor.on)
    assert monitor.on.any() and engine._monitor().n == 30 * TASKS * 2


@dataclass(frozen=True)
class Timed(RunRow):
    """A row with the time it was recorded at, as it will be when `RunRow` has one."""

    at: str | None = None


def test_the_blocks_are_read_in_the_order_that_they_were_recorded_in():
    """The first block of each of 13 tasks, in the order 00, 12, 01 to 11; only 12 fails. The names of the tasks say
    nothing of that order: with the times it stays clear, as the monitor that reads them as they came does, and with no
    times the blocks come in the order of their repeats and names, as they did."""
    arms = {"old": Arm(0.5, 1.0, {"prompt": "v1"}, base=True), "new": Arm(0.5, 1.0, {"prompt": "v2"})}
    experiment, design, _ = planted(arms, {f"t{t:02d}": 0.0 for t in range(13)}, blocks=1)
    order = [0, 12] + list(range(1, 12))
    rows = [RunRow(f"r{n:02d}", "new", f"t{t:02d}", float(t != 12), 0.0, 1.0, f"t{t:02d}#1", True,
                   {"by": "draw", "p": 0.5, "predicted": 0.5}) for n, t in enumerate(order)]
    monitor = Monitor(["m0", "m1"], 13)
    for r in rows:
        monitor.probe(1, int(r.task[1:]), r.quality, 0.5)
        monitor.tick()
    timed = [Timed(**vars(r), at=f"2026-11-25T10:{n:02d}:00+00:00") for n, r in enumerate(rows)]

    def said(some):
        engine = FrontierEngine(experiment, design)
        engine.add(list(reversed(some)))  # the order of the rows is nothing
        return engine

    with_times = said(timed)
    assert with_times.misfit("new") is None and np.array_equal(with_times._monitor().on, monitor.on)
    assert said(rows).misfit("new") == "its runs score higher than was predicted of them"
    mixed = [timed[0]] + rows[1:]
    assert said(mixed).misfit("new") == said(rows).misfit("new")  # one row with no time, and the order is the old one
