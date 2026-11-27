"""The same evidence gives the same belief, whatever the runs are called (plan 02, section 6.3, check 9).

The fit sums its runs in an order, and a sum in floats depends on its order a little. Row 192 of the full drill (loss
0.10, cost per accepted, four candidates with shared parts, a stated prior, all scores late) fitted its runs in the
order of their ids. Before take 7 a play and the same play killed and started again held 24 runs equal in all but their
ids; the search's two best tasks were 1e-12 apart in gain per dollar, and the ids chose between them. The engine now
orders its runs by what they hold. Here the same runs under other ids give every read of the engine, and `sure`, to
the bit. A policy reads nothing else of the belief, so it makes the same choice."""

from dataclasses import replace

import numpy as np
import pytest

from engine_worlds import planted

from loopmath.contracts import builders, goals
from loopmath.contracts.state import Run, RunRow
from loopmath.contracts.testing import EngineThinContract
from loopmath.engines.frontier import FrontierEngine, content

TASKS = {"t1": -0.12, "t2": 0.05, "t3": 0.10, "t4": -0.03, "t5": 0.08, "t6": -0.15, "t7": 0.02, "t8": 0.07}
PARTS = ({"prompt": "v1", "retrieval": "r1"}, {"prompt": "v2", "retrieval": "r1"},
         {"prompt": "v1", "retrieval": "r2"}, {"prompt": "v3", "retrieval": "r2"})
PRIOR = {"about": "quality", "candidate": "new", "versus": "old", "value": -0.10, "sd": 0.02}


def row192(seed):
    """A world like row 192 before take 7: the base, a candidate 0.10 worse, two more 0.15 worse, parts shared, 15
    cents a run, every score late, judged accepted at a half; six blocks of the eight tasks so far, so 24 runs."""
    quality = {"old": 0.50, "new": 0.40, "alt1": 0.35, "alt2": 0.35}
    arms = {name: builders.Arm(q, 0.15, held, base=name == "old") for (name, q), held in zip(quality.items(), PARTS)}
    truth = builders.Truth(arms=arms, tasks=TASKS, judges={"j1": builders.Reader(noise=0.05)}, run_sd=0.15,
                           cost_sd=0.2, late=1.0)
    experiment, design, rows = EngineThinContract().setup_one(truth, seed, blocks=1,
                                                              goal={"kind": "cost_per_accepted", "accept_at": 0.5})
    return experiment, design, [r for r in rows if r.task not in ("t3", "t7")]


def fitted(experiment, design, rows):
    engine = FrontierEngine(experiment, design, [PRIOR])
    engine.add(rows)
    return engine


def renamed(rows, order):
    """The same runs under new ids, given out in `order` of the old ones."""
    names = {row.run: f"run_{i:04d}" for i, row in enumerate(order)}
    return [replace(row, run=names[row.run]) for row in rows]


def reads(engine, experiment):
    """Every number a policy or `describe` reads of the belief, as bytes."""
    keys, tasks = engine.keys, list(experiment.tasks)
    pairs = [(k, t) for k in keys for t in tasks]
    out = {"q": engine.q(keys), "normal": engine.normal(keys), "by_task": engine.by_task(keys, tasks),
           "draws": engine.draws(keys, 400, np.random.default_rng(3)), "c": engine.c(keys),
           "c_interval": engine.c_interval(keys, 0.8), "plan_price": np.array(engine.plan_price(keys), float),
           "lookahead": [engine.lookahead(k, tasks) for k in keys], "pairs": engine.lookahead_pairs(pairs),
           "block": engine.lookahead_block(pairs[::len(tasks)], keys),
           "sure": np.array([goals.sure(engine, experiment, n) for n in experiment.names if n != experiment.base]
                            + [goals.sure_none(engine, experiment)], float)}
    said = {name: flat(value).tobytes() for name, value in out.items()}
    said["said"] = repr([(engine.support(k), engine.misfit(k)) for k in keys])
    return said


def flat(value):
    if isinstance(value, (tuple, list)):
        return np.concatenate([flat(v) for v in value])
    return np.ravel(np.asarray(value, float))


@pytest.mark.parametrize("seed", [3, 4])
def test_the_same_runs_under_other_ids_give_the_same_belief_to_the_bit(seed):
    experiment, design, rows = row192(seed)
    assert len(rows) == 24 and {r.quality for r in rows} <= {0.0, 1.0}
    by_id = sorted(rows, key=lambda r: r.run)
    shuffled = [by_id[i] for i in np.random.default_rng(seed).permutation(len(by_id))]
    plays = [rows, renamed(rows, by_id[::-1]), renamed(rows, shuffled)]
    # The ids of each play put the runs in another order, so a fit by ids would sum them in another order.
    orders = [[content(r)[:-1] for r in sorted(play, key=lambda r: r.run)] for play in plays]
    assert len({repr(o) for o in orders}) == 3
    want = reads(fitted(experiment, design, plays[0]), experiment)
    for play in plays[1:]:
        got = reads(fitted(experiment, design, play), experiment)
        assert [name for name in want if got[name] != want[name]] == []


def test_runs_alike_in_what_the_fit_reads_may_swap_ids():
    """Repeated runs of one key on one task, the same in what the fit reads and not in the rest: their ids, times and
    blocks may change places and the belief stays to the bit."""
    experiment, design, rows = row192(3)
    first = sorted(rows, key=lambda r: r.run)[0]
    again = [replace(first, run=f"run_x{i}", block=None, asked=False, at=f"2026-11-0{i + 2}T00:00:00+00:00")
             for i in range(3)]
    swapped = [replace(r, run=again[-1 - i].run) for i, r in enumerate(again)]
    one, two = (reads(fitted(experiment, design, [*rows, *more]), experiment) for more in (again, swapped))
    assert [name for name in one if one[name] != two[name]] == []
    moved = [replace(r, at=again[-1 - i].at, block="b", asked=True) for i, r in enumerate(again)]
    three = reads(fitted(experiment, design, [*rows, *moved]), experiment)
    assert [name for name in one if name != "said" and one[name] != three[name]] == []


def test_the_order_puts_the_id_last():
    a = EngineThinContract().setup_one()[2][0]
    b = replace(a, run="zzz", quality=0.0 if a.quality else 1.0)
    c = replace(a, run="aaa")
    assert content(a)[-1] == a.run
    assert sorted([b, a], key=content)[0].quality == min(a.quality, b.quality)
    assert sorted([a, c], key=content) == [c, a]


# The misfit test reads the runs drawn at random, block by block. Blocks of one time, and runs of no block, go in an
# order made from what the test reads of them, so that the warning cannot turn on ids either.

AT = "2026-11-01T00:00:00+00:00"


def watched(rows):
    arms = {"old": builders.Arm(0.5, 1.0, {"prompt": "v1"}, base=True), "new": builders.Arm(0.5, 1.0, {"prompt": "v2"})}
    experiment, design, _ = planted(arms, {f"t{t}": 0.0 for t in range(8)}, blocks=1)
    engine = FrontierEngine(experiment, design)
    engine.add(rows)
    return engine.misfit("new"), engine.normal(["old", "new"])


@pytest.mark.parametrize("name", ["run_{:02d}", "x#{}"])
def test_runs_of_no_pair_at_one_time_give_the_same_warning_under_other_ids(name):
    """Runs recorded with no pair are each a block of their own, which the log names by the run's id (`task@id`). An
    id may end as a repeat does (`#5`), and is still no repeat."""
    def alone(ident, quality):
        return RunRow(ident, "new", "t1", quality, 0.0, 1.0, Run(ident, "new", "t1", None).key[2], True,
                      {"by": "draw", "p": 1.0, "predicted": 0.5}, AT)

    ids = [name.format(i) for i in range(13)]
    said = [watched([alone(i, 0.0 if i == failed else 1.0) for i in ids]) for failed in (ids[-1], ids[1])]
    assert said[0][1][0].tobytes() == said[1][1][0].tobytes() and said[0][1][1].tobytes() == said[1][1][1].tobytes()
    assert said[0][0] == said[1][0]


def test_runs_of_no_block_give_the_same_warning_whatever_their_chosen_holds():
    """Runs drawn on a pair that another run fills are extra and fill no block; `chosen` may hold more members, an id
    of the run among them."""
    planned = RunRow("run_p", "new", "t1", 0.8, 0.0, 1.0, "t1#1", True, {"by": "plan", "p": None, "predicted": None},
                     AT)

    def extra(ident, predicted):
        return RunRow(ident, "new", "t1", 0.8, 0.0, 1.0, None, False,
                      {"by": "draw", "p": 0.125, "predicted": predicted, "origin_id": ident}, AT)

    ids = [f"run_{c}" for c in "abcdef"]
    said = [watched([planned, *(extra(i, 0.95 if i == high else 0.05) for i in ids)]) for high in (ids[-1], ids[1])]
    assert said[0][0] == said[1][0]


@pytest.mark.parametrize("pair", ["batch#{}", "p{}", "t1@{}"])
def test_a_pair_is_one_block_whatever_its_name(pair):
    """A pair is any stable name, and the runs of two candidates under one are one pair (`spec/harness-runs.md`), so one
    epoch of the test, as when it is named `t1#j`. Only a block the log makes of a run of no pair (`task@id`) stands
    alone."""
    def rows(name):
        return [RunRow(f"run_{m}{key}", key, "t1", 1.0, 0.0, 1.0, name.format(m + 1), True,
                       {"by": "draw", "p": 1.0, "predicted": 0.5}, f"2026-11-01T00:0{m}:00+00:00")
                for m in range(6) for key in ("old", "new")]

    said = []
    for name in ("t1#{}", pair):
        experiment, design, _ = planted({"old": builders.Arm(0.5, 1.0, {"prompt": "v1"}, base=True),
                                         "new": builders.Arm(0.5, 1.0, {"prompt": "v2"})},
                                        {f"t{t}": 0.0 for t in range(8)}, blocks=1)
        engine = FrontierEngine(experiment, design)
        engine.add(rows(name))
        test = engine._monitor().misfit()
        said.append((test["epochs"], test["p"], engine.misfit("old"), engine.misfit("new")))
    assert said[0][0] == 6
    assert said[1] == said[0]
