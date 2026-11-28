"""The same evidence gives the same belief, whatever the runs are called (plan 02, section 6.3, check 9).

The main belief fitted its runs in the order of their ids and named each document by its run, and the fit's seed is a
hash of those names, so new ids moved its draws. The belief of everything did the same with the store's documents, the
groups of the effects of a part were in the order of their runs' smallest ids, and the task of a key was the one the run
with the smallest id stated. Here the same runs under other ids give every read to the bit. The ids are also where a
policy finds them and the fit must not look: in the block of a run with no pair (`task@id`) and in `chosen`."""

from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pytest
from main_world import a_home, a_run, add

from loopmath.app import build
from loopmath.belief import design
from loopmath.contracts import builders, pipeline, prices
from loopmath.contracts.canon import canonical
from loopmath.contracts.project import LOG_KEY
from loopmath.contracts.testing import EngineThinContract
from loopmath.engines import main_fit
from loopmath.engines.main import MainEngine, told
from loopmath.engines.main_fit import Gathered, everything, live_belief, parsed_of, read_of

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


def test_what_names_a_document_is_not_in_what_the_fit_reads_of_it():
    def texts(built):
        app = app_of(built)
        table = prices.load(app.prices)
        return sorted(read_of(d, parsed_of(d, table)) for d in app.store.runs("exp-1"))

    one = texts(log_of(0, [f"run_{i:04d}" for i in range(100)])[1])
    assert one == texts(log_of(0, [f"run_{99 - i:04d}" for i in range(100)])[1])
    assert None not in one and not any("run_00" in t for t in one)


def test_a_store_run_with_a_shipped_copy_is_named_as_the_copy_and_the_copy_is_left_out(monkeypatch):
    """The fit knows a shipped copy by the id of the store's run less a stamp, so that run is named by that and not by
    its place. Here its id has no stamp."""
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


# Review 1 (lanes/main-order/REVIEW-1.md): each case as the reviewer made it.


def app_with(*rows):
    app = build()
    add(app, *rows)
    return app


def attached(app, doc):
    """The line of a run whose document is attached as it is, under the id it holds."""
    run = doc["run"]
    return {"schema": "loopmath.harness-runs/0.1", "id": run["id"], "task_id": run["task"]["id"],
            "started_at": run["started_at"], "ended_at": doc["attempts"][-1]["ended_at"],
            "document": {"sha256": app.log.attach(canonical(doc).encode())}}


def fit_of(app):
    """The live belief's seed and what it says of each configuration on each task, with its draws."""
    engine = everything(app)
    return live_belief(app).state.meta["seed_key"], live_reads(app, engine)


def test_a_document_attached_again_under_its_id_is_read_once():
    """Finding 1. A run's document attached again under the id it holds is one more document of one run: the fit reads
    the run once and says the copy is dropped (D23), as it did before documents were named by their place."""
    plain = app_with(a_run(0), a_run(1, accepted=False))
    copied = app_with(a_run(0), a_run(1, accepted=False))
    (doc,) = [d for d in copied.store.runs(None) if d["run"]["ext"][LOG_KEY]["run"] == "run_own0"]
    add(copied, attached(copied, doc))
    assert len(copied.store.runs(None)) == 3
    meta = live_belief(copied).state.meta
    assert meta["runs_by_source"]["user"] == 2 and meta["dropped"].get("duplicate run id") == 1
    assert fit_of(copied) == fit_of(plain)


def native(ids):
    """Two runs at one time, one accepted, with no row ids: the tool's own run ids name them (`runner:<id>`), and an
    extension holds a path with the id."""
    rows = []
    for accepted, ident in zip((True, False), ids):
        row = a_run(0, accepted=accepted, tool={"name": "runner", "run_id": ident},
                    ext={"org.example.trace": f"/runs/{ident}/trace.json"})
        del row["id"]
        rows.append(row)
    return app_with(*rows)


def test_the_ids_of_a_tool_and_paths_with_them_do_not_order_the_fit():
    """Finding 2. Swapping the tool's run ids of two runs that differ in their outcome gives the same fit."""
    one, two = native(("a", "z")), native(("z", "a"))
    assert sorted(d["run"]["ext"][LOG_KEY]["run"] for d in one.store.runs(None)) == ["runner:a", "runner:z"]
    assert fit_of(one) == fit_of(two)


def shipped_and_copy(monkeypatch, stamp):
    """A shipped run `run_prior`, the store's copy of it under a stamped id, and one rejected run."""
    other = app_with(a_run(5))
    (doc,) = other.store.runs(None)
    shipped = {**doc, "run": {**doc["run"], "id": "run_prior"}}
    monkeypatch.setattr(main_fit, "bundle_entries", lambda: iter([("sweep", shipped)]))
    copy = {**doc, "run": {**doc["run"], "id": f"run_prior-{stamp}"}}
    app = build()
    add(app, attached(app, copy), a_run(1, accepted=False))
    return app


def test_a_store_copy_of_a_shipped_run_seeds_the_fit_by_its_canonical_name(monkeypatch):
    """Finding 3. The store's copy of a shipped run is matched to it by the id less its start stamp, and the fit is
    seeded by that name: two stamps give the same fit."""
    fits = []
    for stamp in ("20260101-010101", "20260202-020202"):
        app = shipped_and_copy(monkeypatch, stamp)
        meta = live_belief(app).state.meta
        assert meta["shipped_overlap"] == {"sweep": 1} and meta["runs_by_source"] == {"user": 2}
        fits.append(fit_of(app))
    assert fits[0] == fits[1]


@pytest.mark.parametrize("revision", [None, 1, 2, 3, 4])
def test_a_belief_kept_before_the_order_changed_is_made_again(tmp_path, revision):
    """Finding 4. A home keeps its belief under a key of the log's state and of what made it. A belief kept by this
    version before the fit took its documents in their new order and names (`9cdb36d`, `29a1b89`) has a key without
    the order's revision, and one kept by `47a694d` a key of revision 1; it is not read, and the belief is made
    again."""
    def home(name, *rows):
        app = a_home(tmp_path, name)
        add(app, *rows)
        return app

    app, other = home("one", a_run(0), a_run(1, accepted=False)), home("two", a_run(0))
    live_belief(other)
    kept = main_fit._load(main_fit._path(other, False), main_fit._key(other, False, dict(other.store.as_of),
                                                                         main_fit.settings(other)))
    assert kept is not None
    made_with = {name: app.name_of(name) for name in ("scorer", "designer", "prior_source")}
    before = main_fit.short("fit-", {"as_of": main_fit.answers.plain_as_of(dict(app.store.as_of)),
                                     "design": main_fit.CANDIDATE_DESIGN_VERSION, "full": False,
                                     "config": dict(main_fit.settings(app)), "software": main_fit.__version__,
                                     **({} if revision is None else {"order": revision}), **made_with}, 24)
    main_fit._keep(main_fit._path(app, False), before, kept)  # some other belief, under the key it had before
    fresh = home("three", a_run(0), a_run(1, accepted=False))
    assert fit_of(app) == fit_of(fresh)


# Review 2 (lanes/main-order/REVIEW-2.md): each case as the reviewer made it.


def test_a_copy_of_a_free_run_changes_no_cost_and_no_support():
    """Finding 1. The cost and the support of a key count the runs the fit reads: a document attached again under its
    id gives no row, as it gives the fit no run, and the share of runs that were paid stays one half."""
    def world(copy):
        app = app_with(a_run(0, usd=0), a_run(1, accepted=False, usd=1))
        if copy:
            (doc,) = [d for d in app.store.runs(None) if d["run"]["ext"][LOG_KEY]["run"] == "run_own0"]
            add(app, attached(app, doc))
        return app

    plain, copied = world(False), world(True)
    assert live_belief(copied).state.meta["dropped"].get("duplicate run id") == 1
    one, two = everything(plain), everything(copied)
    assert one.keys == two.keys and [two.support(k)["own_priced_runs"] for k in two.keys] == [2]
    assert [one.support(k) for k in one.keys] == [two.support(k) for k in two.keys]
    assert differ(reads(one), reads(two)) == [] and fit_of(plain) == fit_of(copied)


class Clock(datetime):
    """The wall clock, at a time a test sets."""

    at = datetime(2026, 10, 2, tzinfo=timezone.utc)

    @classmethod
    def now(cls, tz=None):
        return cls.at if tz is None else cls.at.astimezone(tz)


def test_a_belief_kept_before_a_recorded_event_is_the_one_made_after_it(tmp_path, monkeypatch):
    """Finding 2. Two accepted runs, the first reverted at 01:00 the next day. The order of the documents is read as of
    the times they hold, as the fit reads them, not of the clock: a belief kept at 00:59 and read at 01:01 is the one a
    new home makes at 01:01."""
    source = app_with(a_run(0, id="run_p", outcome={"accepted": True, "observed_at": "2026-10-01T00:11:00+00:00"}),
                      a_run(0, id="run_q", outcome={"accepted": True, "observed_at": "2026-10-01T00:10:00+00:00"}))
    first, second = sorted(source.store.runs(None), key=lambda d: d["run"]["ext"][LOG_KEY]["run"])
    revert = {"id": "sig_revert", "kind": "event", "name": "revert", "value": "pr-7",
              "observed_at": "2026-10-02T01:00:00+00:00", "tier": "reported"}
    docs = [{**first, "run": {**first["run"], "signals": [*first["run"]["signals"], revert]}}, second]

    def home(name):
        app = a_home(tmp_path, name)
        add(app, *[attached(app, d) for d in docs])
        return app

    monkeypatch.setattr(design, "datetime", Clock)
    monkeypatch.setattr(Clock, "at", datetime(2026, 10, 2, 0, 59, tzinfo=timezone.utc))
    kept = home("kept")
    before = fit_of(kept)
    monkeypatch.setattr(Clock, "at", datetime(2026, 10, 2, 1, 1, tzinfo=timezone.utc))
    assert fit_of(kept) == before == fit_of(home("fresh"))


def by_own(ids, flow):
    """Two accepted runs on the tasks aa and zz, each with its verdict by its own id (`outcome.by`), or with a flow
    whose plan is its id."""
    rows = [a_run(0, task=task, id=ident, **({} if flow else {"outcome": {"accepted": True, "by": ident}}))
            for task, ident in zip(("aa", "zz"), ids)]
    app = app_with(*rows)
    if not flow:
        return app
    out = build()
    add(out, *[attached(out, {**d, "run": {**d["run"], "flow": {"id": "f1", "arm": "base", "plan": d["run"]["id"]}}})
               for d in app.store.runs(None)])
    return out


@pytest.mark.parametrize("flow", [False, True])
def test_a_run_named_in_a_verdict_or_a_flow_plan_does_not_order_the_fit(flow):
    """Finding 3. The source of a verdict and the plan of a flow are not read by this fit, and do not order it: swapping
    the ids of two runs, each named in its own verdict or plan, gives the same fit."""
    assert fit_of(by_own(("run_a", "run_z"), flow)) == fit_of(by_own(("run_z", "run_a"), flow))


def test_a_copy_does_not_move_the_names_past_a_prior_named_as_a_place():
    """Finding 5. A shared prior's run is called `fit-2`. Two runs and a copy of the first are two runs, named `fit-0`
    and `fit-1` as without the copy, so the copy moves no draw."""
    other = app_with(a_run(5))
    (prior,) = other.store.runs(None)

    class Source:
        def __init__(self, log=None, home=None):
            pass

        def documents(self, experiment=None):
            return [("shared", {**prior, "run": {**prior["run"], "id": "fit-2"}})]

    def world(copy):
        app = build({"prior_source": Source})
        add(app, a_run(0), a_run(1, accepted=False))
        if copy:
            (doc,) = [d for d in app.store.runs(None) if d["run"]["ext"][LOG_KEY]["run"] == "run_own0"]
            add(app, attached(app, doc))
        return app

    plain, copied = world(False), world(True)
    for app in (plain, copied):
        meta = live_belief(app).state.meta
        assert meta["runs_by_source"]["user"] == 2 and meta["runs_by_source"]["shared"] == 1
    assert live_belief(copied).state.meta["dropped"].get("duplicate run id") == 1
    assert fit_of(plain) == fit_of(copied)
