"""The same evidence gives the same belief, whatever the runs are called (plan 02, section 6.3, check 9).

The main belief fitted its runs in the order of their ids and named each document by its run, and the fit's seed is a
hash of those names, so new ids moved its draws. The belief of everything did the same with the store's documents, the
groups of the effects of a part were in the order of their runs' smallest ids, and the task of a key was the one the run
with the smallest id stated. Here the same runs under other ids give every read to the bit. The ids are also where a
policy finds them and the fit must not look: in the block of a run with no pair (`task@id`) and in `chosen`."""

from dataclasses import replace

import numpy as np
import pytest
from main_world import a_run

from loopmath.app import build
from loopmath.contracts import builders, pipeline
from loopmath.contracts.testing import EngineThinContract
from loopmath.engines import main_fit
from loopmath.engines.main import MainEngine, told
from loopmath.engines.main_fit import Gathered, everything, live_belief, unnamed

TASKS = {"t1": -0.12, "t2": 0.05, "t3": 0.10, "t4": -0.03}
PARTS = ({"prompt": "v1", "retrieval": "r1"}, {"prompt": "v2", "retrieval": "r1"},
         {"prompt": "v1", "retrieval": "r2"}, {"prompt": "v3", "retrieval": "r2"})


def truth():
    """Four candidates with shared parts, a cost of their own each, a judge that reads every run."""
    quality = {"old": 0.50, "new": 0.60, "alt1": 0.45, "alt2": 0.55}
    arms = {name: builders.Arm(q, 0.15 + i / 20, held, base=name == "old")
            for i, ((name, q), held) in enumerate(zip(quality.items(), PARTS))}
    return builders.Truth(arms=arms, tasks=TASKS, judges={"j1": builders.Reader(noise=0.05)}, run_sd=0.15,
                          cost_sd=0.2)


def reads(engine):
    """Every number a policy or `describe` reads of a main belief, and its seed, as bytes."""
    keys, tasks = engine.keys, list(engine.tasks)
    out = {"q": engine.q(keys), "normal": engine.normal(keys), "by_task": engine.by_task(keys, tasks),
           "draws": engine.draws(keys, 400, np.random.default_rng(3)), "c": engine.c(keys),
           "c_interval": engine.c_interval(keys, 0.8), "lookahead": [engine.lookahead(k, tasks) for k in keys]}
    said = {name: flat(value).tobytes() for name, value in out.items()}
    said["effects"] = repr(engine.effects())
    said["seed"] = engine._reads().state.meta["seed_key"]
    return said


def flat(value):
    if isinstance(value, (tuple, list)):
        return np.concatenate([flat(v) for v in value])
    return np.ravel(np.asarray(value, float))


def differ(one, two):
    return [name for name in one if one[name] != two[name]]


# The main belief of an experiment.


def rows_of(seed):
    """An experiment, its design and its rows, two of which are the same in all the fit reads as two others."""
    experiment, design, rows = EngineThinContract().setup_one(truth(), seed, blocks=2)
    return experiment, design, [*rows, *(replace(r, run=r.run + "-again") for r in rows[:2])]


def renamed(rows, names):
    """The same rows under other ids, the i-th called `names[i]`. The rows of t1 have no pair, so their block is named
    by the id, and every `chosen` names its run."""
    return [replace(row, run=name, block=f"{row.task}@{name}" if row.task == "t1" else row.block,
                    chosen={"by": "plan", "p": None, "predicted": None, "origin_id": name})
            for row, name in zip(rows, names)]


def plays(rows, seed):
    """Three sets of ids for the same rows: in their order, against it, and shuffled."""
    n = len(rows)
    shuffled = np.random.default_rng(seed).permutation(n)
    return [renamed(rows, [f"run_{i:04d}" for i in order]) for order in (range(n), range(n)[::-1], shuffled)]


def fitted(experiment, design, rows):
    engine = MainEngine(experiment, design)
    engine.add(rows)
    return engine


@pytest.mark.parametrize("seed", [3, 4])
def test_the_same_runs_under_other_ids_give_the_same_main_belief_to_the_bit(seed):
    experiment, design, rows = rows_of(seed)
    some = plays(rows, seed)
    # Each set of ids puts the runs in another order, so a fit by ids would sum them in another order.
    assert len({repr([told(r)[:-1] for r in sorted(play, key=lambda r: r.run)]) for play in some}) == 3
    want = reads(fitted(experiment, design, some[0]))
    assert want["effects"] != "[]"
    for play in some[1:]:
        assert differ(want, reads(fitted(experiment, design, play))) == []


def test_runs_alike_in_what_the_fit_reads_may_swap_ids():
    """Two runs the same in key, task, quality and dollars, and not in id, block or `chosen`: they may change ids."""
    experiment, design, rows = rows_of(3)
    one = renamed(rows, [f"run_{i:04d}" for i in range(len(rows))])
    two = list(one)
    for a, b in ((0, len(one) - 2), (1, len(one) - 1)):  # each run and its repeat at the end
        two[a] = replace(one[a], run=one[b].run, block=one[b].block, chosen=one[b].chosen)
        two[b] = replace(one[b], run=one[a].run, block=one[a].block, chosen=one[a].chosen)
    assert differ(reads(fitted(experiment, design, one)), reads(fitted(experiment, design, two))) == []


def test_the_order_of_the_fit_reads_no_block_and_no_chosen_and_puts_the_id_last():
    row = EngineThinContract().setup_one()[2][0]
    more = replace(row, run="aaa", quality=row.quality + 0.1, block="t1@aaa", chosen={"origin_id": "aaa"})
    less = replace(row, run="zzz", block="t1@zzz", chosen={"origin_id": "zzz"})
    assert told(row)[-1] == row.run and [r.run for r in sorted([more, less], key=told)] == ["zzz", "aaa"]
    assert sorted([replace(row, run="b"), replace(row, run="a")], key=told)[0].run == "a"
    assert told(replace(row, quality=float("nan"))) == told(replace(row, quality=None))  # after every number


# The belief of everything.


def log_of(seed, names):
    """The lines of an experiment and of three runs of no experiment, the i-th run called `names[i]` and each reading of
    it after it. The runs of t1 have no pair, and every `chosen` names its run."""
    made = builders.build_log(truth(), builders.Plan(blocks=2), seed)
    own = [a_run(i, task=f"x{i % 2}", usd=0.5 + i / 10) for i in range(3)]
    runs = [line for line in made.lines if line.get("schema") == "loopmath.harness-runs/0.1"] + own
    called = {line["id"]: name for line, name in zip(runs, names)}
    out = []
    for line in [*made.lines, *own]:
        line = dict(line)
        if line["id"] in called:
            line["id"] = called[line["id"]]
            if "experiment" in line:
                line["chosen"] = {**line["chosen"], "origin_id": line["id"]}
                if line["task_id"] == "t1":
                    line.pop("pair", None)
        elif line.get("run") in called:
            line["run"] = called[line["run"]]
            line["id"] = f"s_{line['run']}_{line['judge']}_{line['call']}"
        out.append(line)
    return len(runs), builders.Built(lines=out, files=made.files)


def app_of(built):
    app = build()
    assert built.put(app.log).ok
    pipeline.refresh(app)
    return app


def live_reads(app, engine):
    """What the live belief says of each configuration on each task, with its draws, as bytes."""
    live, held = live_belief(app), engine._reads()
    out = []
    for key in engine.keys:
        for task in engine.tasks:
            for said, draws in live.predict_with_draws(held.task_of(key, task), [held.subjects[key].config]):
                out.append(repr(said.to_dict()) + repr({k: as_bytes(v) for k, v in draws.items()}))
    return out


def as_bytes(value):
    """An array of numbers as its bytes, and anything else as its text."""
    held = np.asarray(value)
    return held.tobytes() if held.dtype.kind in "biufc" else repr(value)


@pytest.mark.parametrize("seed", [0, 1])
def test_the_same_log_under_other_ids_gives_the_same_belief_of_everything_to_the_bit(seed):
    n = log_of(seed, [""] * 100)[0]
    order = np.random.default_rng(seed).permutation(n)
    apps = [app_of(log_of(seed, [f"run_{i:04d}" for i in ids])[1]) for ids in (range(n), range(n)[::-1], order)]
    engines = [everything(app) for app in apps]
    want, live = reads(engines[0]), live_reads(apps[0], engines[0])
    assert want["effects"] != "[]" and len(engines[0].keys) == 5
    for app, engine in zip(apps[1:], engines[1:]):
        assert differ(want, reads(engine)) == [] and live_reads(app, engine) == live
    states = [live_belief(app).state for app in apps]
    assert len({s.meta["seed_key"] for s in states}) == 1


def test_what_names_a_document_is_not_in_its_order():
    _, built = log_of(0, [f"run_{i:04d}" for i in range(100)])
    _, other = log_of(0, [f"run_{99 - i:04d}" for i in range(100)])
    texts = [sorted(unnamed(d) for d in app_of(b).store.runs("exp-1")) for b in (built, other)]
    assert texts[0] == texts[1] and not any("run_00" in t for t in texts[0])


def test_a_store_run_with_a_shipped_copy_keeps_its_id_and_the_copy_is_left_out(monkeypatch):
    """The fit knows a shipped copy by the id of the store's run, so that run is not named by its place."""
    app = build()
    other = build()
    for one in (app, other):
        assert one.log.append([a_run(i) for i in range(3)]).ok
        pipeline.refresh(one)
    shipped = [("sweep", doc) for doc in other.store.runs(None)[:1]]
    monkeypatch.setattr(main_fit, "bundle_entries", lambda: iter(shipped))
    state = live_belief(app).state
    assert state.meta["shipped_overlap"] == {"sweep": 1} and state.meta["runs_by_source"] == {"user": 3}
    held = main_fit.gather(app, *_seen(app))
    told_of, documents = main_fit.placed(held, shipped)
    names = [d["run"]["id"] for origin, d in documents if origin == "user"]
    assert shipped[0][1]["run"]["id"] in names and sum(n.startswith("fit-") for n in names) == 2


def test_a_name_by_place_is_none_that_another_document_has():
    held = Gathered(documents=[("user", {"run": {"id": f"r{i}"}}) for i in range(3)])
    _, documents = main_fit.placed(held, [("sweep", {"run": {"id": "fit-1"}})])
    assert [d["run"]["id"] for _, d in documents] == ["fit--0", "fit--1", "fit--2", "fit-1"]


def _seen(app):
    from loopmath.contracts import prices
    from loopmath.contracts.state import overview

    return overview(app.store), {}, prices.load(app.prices)


def test_runs_of_no_experiment_at_one_time_come_in_the_order_of_what_they_hold():
    """The store gives runs at one time in the order of their ids, and the belief of everything lists the keys and the
    tasks of runs of no experiment in the order they come: two at one time, of other configurations and tasks, give
    the same keys, tasks and reads under swapped ids."""
    def engine(ids):
        app = build()
        runs = [{**a_run(0, task="x2", model="made-up-2"), "id": ids[0]}, {**a_run(0, task="x1"), "id": ids[1]},
                a_run(3, task="x1"), a_run(4, task="x2", model="made-up-2")]
        assert app.log.append(runs).ok
        pipeline.refresh(app)
        return everything(app)

    one, two = engine(("run_a", "run_b")), engine(("run_b", "run_a"))
    assert len(one.keys) == 2 and (one.keys, list(one.tasks)) == (two.keys, list(two.tasks))
    assert differ(reads(one), reads(two)) == []


def held_of(*runs):
    """What the belief of everything is made from, for some runs of no experiment."""
    app = build()
    assert app.log.append(list(runs)).ok
    pipeline.refresh(app)
    return main_fit.gather(app, *_seen(app))


@pytest.mark.parametrize("repos, ids, want", [
    (("a/two", "a/one"), (("run_a", "run_b"), ("run_b", "run_a")), "a/one"),  # as many: the first text
    (("a/two", "a/one", "a/two"), (("run_b", "run_a", "run_c"), ("run_a", "run_c", "run_b")), "a/two"),  # the most
])
def test_the_task_of_a_key_is_what_most_runs_say_and_not_the_first_id(repos, ids, want):
    """Runs of one configuration say other things of a task. Under each set of ids the run with the smallest id says
    another, and it does not choose."""
    def task(names):
        runs = [{**a_run(i, id=name), "task": {"repo": repo}} for i, (name, repo) in enumerate(zip(names, repos))]
        held = held_of(*runs)
        (key,) = held.parsed
        assert len({r.task.repo for r in held.parsed[key]}) == 2
        return main_fit._tasks(held)(key, "x1")

    first = [dict(zip(names, repos))[min(names)] for names in ids]
    assert len(set(first)) == 2
    one, two = (task(names) for names in ids)
    assert one == two and one.repo == want
