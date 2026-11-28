"""One test for the whole class (fix note 2, item 6): the same evidence gives every public read of the belief of
everything and of the live belief to the bit (plan 02, section 6.3, check 9; D1, D9, D23), when

- every id in the log is another: of rows and of attached documents, a tool's run ids and the paths that hold them,
  the runs a verdict names (`outcome.by`), a flow's plan label and a stored copy's start stamp, with ids that are
  prefixes of each other and ids the fit gives documents by place (`fit-<n>`);
- an exact copy of a document is attached again;
- the lines come in another order;
- the belief was kept before a recorded event and is read after it, beside a home that makes it after it.

The names of experiments are read apart. They name keys (`<experiment>/<arm>`), and a flow's name is a level of the
step factor of the carried fit (`step:<experiment>#<step>`), whose seed hashes it: the draws, the lookahead and the
live belief's predictions, which are drawn, are another sample under other names. What is not drawn holds within the
tolerance of the base's test of experiment names (`test_engines_main_effects`), 1e-7, and the keys, the support and
what the effects are of are the same.

The worlds: runs of no experiment, priced and free, with verdicts that name runs and runs named by a tool; an
experiment with repeated calls of one judge beside them; two experiments whose alike candidates have alike runs (review 2, finding 4); a shipped run
with a stored copy and a shared prior's run named by the place a copy would take if it were counted; and runs of a
flow read by two judges. Each world also holds two runs alike but for the time of their verdict, the first reverted
later (the recorded event), and two runs alike but for their task whose verdicts, or flow plans, name themselves."""

from datetime import datetime, timezone
from functools import lru_cache

import numpy as np
import pytest
from main_world import a_home, a_run, add, is_run

from loopmath.app import build
from loopmath.belief import design
from loopmath.contracts import builders
from loopmath.contracts.canon import canonical
from loopmath.contracts.lines import new_id
from loopmath.contracts.project import LOG_KEY
from loopmath.engines import main_fit
from loopmath.engines.main_fit import everything, live_belief

ROW = "loopmath.harness-runs/0.1"
EVENT = "2026-11-21T01:00:00+00:00"  # the revert, after every other time in a world
QUALITY = {"name": "quality>=0.5", "definition": "quality at least 0.5", "requires": [],
           "score": {"name": "quality", "target": 0.5, "better": "higher", "scale": "fraction"},
           "excludes_events": ["revert", "incident"], "window_days": 14}
EXPERIMENTS = ("exp-1", "exp-a", "exp-z")
OTHER = {"run_a": "fit-1", "run_b": "q", "run_c": "fit-2", "run_r": "r", "run_s": "r0", "by_m": "y", "by_n": "b",
         "f0": "r1", "f1": "r10", "f2": "f", "f3": "f0", "t1": "z", "t2": "a", "doc": "fit-0",
         "copy": "run_prior-20260202-020202", "plan-1": "fit-2", "exp-1": "zz", "exp-a": "exp-z", "exp-z": "exp-a",
         **{f"e{i}": f"run_{99 - i:02d}" for i in range(60)}}


def plain(label):
    return {"copy": "run_prior-20260101-010101"}.get(label, label)


def other(label):
    """Every id another, but the names of experiments."""
    return label if label in EXPERIMENTS else OTHER.get(label, label)


def renamed(label):
    """The names of experiments others, and every id plain."""
    return OTHER[label] if label in EXPERIMENTS else plain(label)


# What the log holds.


class World:
    """The lines of a log, documents to attach as they are, files and the runs of priors, each named by `name`."""

    def __init__(self, name):
        self.name, self.lines, self.files, self.shipped, self.shared = name, [], [], list(shipped()), []
        self.again = ("run_a", None)  # the run whose document is attached again, by its label, and its experiment

    def row(self, label, n, **more):
        """A row of no experiment called `label`, of the n-th day."""
        self.lines.append(a_run(n, id=self.name(label), **more))

    def document(self, doc):
        """A document attached under the id it holds, which is its line's."""
        self.lines.append(("document", doc))

    def named(self, label, doc, **run):
        self.document({**doc, "run": {**doc["run"], "id": self.name(label), **run}})

    def experiment(self, made, called):
        """The lines of an experiment that was built, under a name: its definition is made again under that name."""
        define, data = builders.define_line({**made.input, "id": self.name(called)})
        self.files.append(data)
        self.lines += [define, *({**line, "experiment": self.name(called)} if is_run(line) else line
                                 for line in made.lines[1:])]

    def common(self, flow=False):
        """Two runs accepted on 20 November, the first at 00:11 and reverted on the 21st inside its window, the second
        at 00:10 (review 2, finding 2); and two runs on the tasks aa and zz whose verdicts, or the plans of their flow,
        name themselves (finding 3)."""
        for label, minute, more in (("run_r", 11, [{"id": "sig_revert", "kind": "event", "name": "revert",
                                                     "value": "pr-7", "observed_at": EVENT, "tier": "reported"}]),
                                    ("run_s", 10, [])):
            doc = projected(a_run(0, id="twin", started_at="2026-11-20T00:00:00+00:00", usd=0.4,
                                  ended_at="2026-11-20T00:10:00+00:00",
                                  outcome={"accepted": True, "observed_at": f"2026-11-20T00:{minute}:00+00:00"}))
            self.named(label, doc, signals=[*doc["run"]["signals"], *more])
        for label, task in (("by_m", "aa"), ("by_n", "zz")):
            if flow:
                doc = projected(a_run(8, id="own", task=task))
                self.named(label, doc, flow={"id": "f1", "arm": "base", "plan": self.name(label)})
            else:
                self.row(label, 8, task=task, outcome={"accepted": True, "by": self.name(label)})


@lru_cache(maxsize=None)
def shipped():
    """Runs that ship, the same in every world: 12 runs of two models on three tasks."""
    app = build()
    add(app, *[a_run(i % 4, id=f"ship{i}", task=f"x{i % 3}", model=f"made-up-{1 + i % 2}", usd=0.3 + i / 20,
                     accepted=i % 3 != 0) for i in range(12)])
    return tuple(("sweep", doc) for doc in app.store.runs(None))


def projected(row):
    """The document the store makes of a row."""
    app = build()
    add(app, row)
    (doc,) = app.store.runs(None)
    return doc


def live(name):
    """Runs of no experiment: a free run, priced runs, verdicts that name a run, two runs at one time named by a
    tool, with a path that holds the tool's id."""
    out = World(name)
    out.row("run_a", 0, usd=0, outcome={"accepted": True, "by": name("run_a")})
    out.row("run_b", 1, task="x2", usd=1.0, outcome={"accepted": False, "by": name("run_a")})
    out.row("run_c", 1, model="made-up-2", usd=0.6)
    for accepted, tool in ((True, "t1"), (False, "t2")):
        row = a_run(2, model="made-up-2", usd=0.7, accepted=accepted, tool={"name": "runner", "run_id": name(tool)},
                    ext={"org.example.trace": f"/runs/{name(tool)}/trace.json"})
        del row["id"]
        out.lines.append(row)
    out.common()
    return out


def experiment(name):
    """An experiment of three candidates on three tasks, its runs named `e<i>`, beside two runs of no experiment."""
    arms = {"c0": builders.Arm(0.5, 1.0, {"prompt": "v1", "retrieval": "r1"}, base=True),
            "c1": builders.Arm(0.6, 1.2, {"prompt": "v2", "retrieval": "r1"}),
            "c2": builders.Arm(0.55, 0.9, {"prompt": "v1", "retrieval": "r2"})}
    truth = builders.Truth(arms, {"t1": -0.1, "t2": 0.0, "t3": 0.1},
                           judges={"j1": builders.Reader(calls=3, noise=0.2)}, cost_sd=0.0)
    made = builders.build_log(truth, builders.Plan(id="exp-1", blocks=2), 3)
    runs = [line["id"] for line in made.lines if line.get("schema") == ROW]
    named = {ident: name(f"e{i}") for i, ident in enumerate(runs)}
    lines = []
    for line in made.lines:
        line = dict(line)
        if line["id"] in named:
            line["id"] = named[line["id"]]
            line["chosen"] = {**line["chosen"], "origin_id": line["id"]}
        elif line.get("run") in named:
            line["run"] = named[line["run"]]
            # All three calls share a timestamp. Use the IDs that score add would generate after the rename.
            line["id"] = new_id("s_", line)
            if line["call"] == "1":
                # An earlier ID at the same instant loses only this call's tie.
                lines.append({**line, "id": f"first_{line['run']}", "value": 1.0})
        lines.append(line)
    out = World(name)
    out.again = ("e0", "exp-1")  # a run of the experiment, attached again as a run of no experiment
    out.experiment(builders.Built(input=made.input, lines=lines), "exp-1")
    out.row("run_a", 3, usd=0.5)
    out.row("run_b", 4, accepted=False, usd=0)
    out.common()
    return out


def crossed(name):
    """Two experiments of prompts v1 and v2 crossed with regions one and two, on one task and with no noise: region
    one scores 0.1 and 0.8 in both, region two 0.05 in the first and 0.95 in the second, so that the region one keys
    of the two are alike, and so are their runs (review 2, finding 4)."""
    out = World(name)
    for two, seed, called in ((0.05, 52, "exp-a"), (0.95, 53, "exp-z")):
        parts = [("v1", "one", 0.1), ("v2", "one", 0.8), ("v1", "two", two), ("v2", "two", two)]
        arms = {arm: builders.Arm(q, 1.0, {"prompt": p, "region": r}, base=arm == "a")
                for arm, (p, r, q) in zip("abcd", parts)}
        truth = builders.Truth(arms=arms, tasks={"t1": 0.0}, judges={"j1": builders.Reader()}, run_sd=0.0,
                               cost_sd=0.0)
        out.experiment(builders.build_log(truth, builders.Plan(id=f"plan-quality-{seed}", blocks=5), seed), called)
    out.row("run_a", 3, usd=0.5)
    out.row("run_b", 4, accepted=False, usd=0)
    out.common()
    return out


def priors(name):
    """A shipped run `run_prior` and the store's copy of it under a stamp, a run attached under an id of its own, two
    rows, and a shared prior's run named `fit-<n>`, n the runs of the log: the place a copy would take if the names
    by place counted it (review 2, finding 5)."""
    out = World(name)
    doc = projected(a_run(5, usd=0.9))
    out.shipped.append(("sweep", {**doc, "run": {**doc["run"], "id": "run_prior"}}))
    out.named("copy", doc)
    out.named("doc", projected(a_run(7, id="own", task="x2")))
    out.row("run_a", 0)
    out.row("run_b", 1, accepted=False, model="made-up-2", usd=0)
    out.common()
    held = projected(a_run(6, id="held", accepted=False, model="made-up-2"))
    out.shared.append(("shared", {**held, "run": {**held["run"], "id": f"fit-{len(out.lines)}"}}))
    return out


def flows(name):
    """Four runs of a flow in two arms, each scored by two judges on a fraction, with the rule's score at 0.5 and a
    verdict that names the run, and the flow's plan label."""
    out = World(name)
    out.row("run_a", 5, model="made-up-2", usd=0)
    for i in range(4):
        doc = projected(a_run(i, id=name(f"f{i}"), task=f"x{i % 2}", usd=0.5 + i / 10))
        run, attempt = doc["run"], doc["attempts"][-1]
        scores = [{"id": f"sig_{judge}", "kind": "score", "name": "quality", "value": value, "better": "higher",
                   "scale": "fraction", "observed_at": attempt["ended_at"], "tier": "reported",
                   "at_attempt": attempt["id"], "source": {"kind": "judge", "ref": judge}}
                  for judge, value in (("j1", 0.3 + 0.15 * i), ("j2", 0.35 + 0.12 * i))]
        verdict = {**run["signals"][0], "source": {"kind": "judge", "ref": name(f"f{i}")}}
        flow = {"id": "brief", "arm": ("base", "alt")[i % 2], "plan": name("plan-1")}
        out.document({**doc, "run": {**run, "acceptance_rule": QUALITY, "flow": flow, "signals": [verdict, *scores]}})
    out.common(flow=True)
    return out


WORLDS = {"live": live, "experiment": experiment, "crossed": crossed, "priors": priors, "flows": flows}


# The log of a world, and what is read of it.


def put(world, monkeypatch, copy=False, order=None, home=None):
    """An application whose log holds a world, with an exact copy of a run's document attached again (`World.again`),
    in an order, or on a home folder."""
    monkeypatch.setattr(main_fit, "bundle_entries", lambda: iter(world.shipped))

    class Source:
        def __init__(self, log=None, home=None):
            pass

        def documents(self, experiment=None):
            return list(world.shared)

    app = build({"prior_source": Source}) if home is None else a_home(*home, prior_source=Source)
    for data in world.files:
        app.log.attach(data)
    lines = [attached(app, line[1]) if isinstance(line, tuple) else line for line in world.lines]
    if order is not None:
        lines = [lines[i] for i in np.random.default_rng(order).permutation(len(lines))]
        lines = [line for line in lines if line.get("event") == "define"] + \
                [line for line in lines if line.get("event") != "define"]
    add(app, *lines)
    if copy:
        label, called = world.again
        called = None if called is None else world.name(called)
        (doc,) = [d for d in app.store.runs(called) if d["run"]["ext"][LOG_KEY]["run"] == world.name(label)]
        add(app, attached(app, doc))
    return app


def attached(app, doc):
    """The line that attaches a document as it is, under the id it holds."""
    run = doc["run"]
    return {"schema": ROW, "id": run["id"], "task_id": run["task"]["id"], "started_at": run["started_at"],
            "ended_at": doc["attempts"][-1]["ended_at"],
            "document": {"sha256": app.log.attach(canonical(doc).encode())}}


def seen(app, back=plain):
    """Every public read of the belief of everything, with its draws, and of the live belief on each key and task,
    with its draws, as bytes or text. A key is read under the name it has in a log of plain names (`back`), and the
    keys in the order of those names."""
    engine, live_one = everything(app), live_belief(app)
    keys, tasks = sorted(engine.keys, key=lambda k: unnamed(k, back)), list(engine.tasks)
    held = engine._reads()
    numbers = {"q": engine.q(keys), "normal": engine.normal(keys), "by_task": engine.by_task(keys, tasks),
               "draws": engine.draws(keys, 200, np.random.default_rng(3)), "c": engine.c(keys),
               "c_interval": engine.c_interval(keys, 0.8), "lookahead": [engine.lookahead(k, tasks) for k in keys],
               "plan_price": np.array(engine.plan_price(keys), float)}
    out = {name: flat(value).tobytes() for name, value in numbers.items()}
    effects = engine.effects()
    out.update(keys=repr([unnamed(k, back) for k in keys]), tasks=repr(tasks),
               support=repr([engine.support(k) for k in keys]), effects=repr(effects),
               of=repr([{k: v for k, v in e.items() if not isinstance(v, float)} for e in effects]),
               sizes=flat([[v for v in e.values() if isinstance(v, float)] for e in effects]).tobytes())
    meta = live_one.state.meta
    out["meta"] = repr({k: meta.get(k) for k in ("runs_by_source", "shipped_overlap")})
    out["seed"] = meta.get("seed_key")
    out["live"] = repr([(said.to_dict(), {k: bits(v) for k, v in draws.items()})
                        for key in keys for task in tasks
                        for said, draws in live_one.predict_with_draws(held.task_of(key, task),
                                                                       [held.subjects[key].config])])
    return out


def unnamed(key, back):
    """A key under the plain name of its experiment: the keys of an experiment are named `<experiment>/<arm>`."""
    called, _, arm = key.partition("/")
    return f"{back(called)}/{arm}" if arm else key


def flat(value):
    if isinstance(value, (tuple, list)):
        return np.concatenate([flat(v) for v in value]) if value else np.zeros(0)
    return np.ravel(np.asarray(value, float))


def bits(value):
    """Draws as bytes, through records and maps of them."""
    if isinstance(value, dict):
        return {repr(k): bits(v) for k, v in value.items()}
    if hasattr(value, "__dataclass_fields__"):
        return {k: bits(getattr(value, k)) for k in value.__dataclass_fields__}
    held = np.asarray(value)
    return held.tobytes() if held.dtype.kind in "biufc" else repr(value)


def differ(one, two):
    return [name for name in one if one[name] != two[name]]


NOT_DRAWN = ("q", "normal", "by_task", "c", "c_interval", "plan_price", "sizes")  # what the effects say, by `sizes`


def apart(one, two):
    """The reads that differ under other names of experiments: one not drawn by more than 1e-7, or the keys, tasks,
    support, runs or what the effects are of."""
    far = [name for name in NOT_DRAWN
           if not np.allclose(np.frombuffer(one[name]), np.frombuffer(two[name]), rtol=0, atol=1e-7, equal_nan=True)]
    return far + [name for name in ("keys", "tasks", "support", "meta", "of") if one[name] != two[name]]


class Clock(datetime):
    """The wall clock, at a time a test sets."""

    at = datetime(2026, 11, 21, tzinfo=timezone.utc)

    @classmethod
    def now(cls, tz=None):
        return cls.at if tz is None else cls.at.astimezone(tz)


# The test.


@pytest.mark.parametrize("which", sorted(WORLDS))
def test_names_a_copy_the_order_and_a_restart_change_no_read(which, monkeypatch, tmp_path):
    app = put(WORLDS[which](plain), monkeypatch)
    want, meta = seen(app), live_belief(app).state.meta
    assert meta["runs_by_source"]["user"] >= 8 and len(eval(want["support"])) >= 2
    assert (want["effects"] != "[]") == (which in ("experiment", "crossed"))
    if which == "priors":
        assert meta["shipped_overlap"] == {"sweep": 1} and meta["runs_by_source"]["shared"] == 1
    found = {"renamed": seen(put(WORLDS[which](other), monkeypatch)),
             "copied": seen(put(WORLDS[which](plain), monkeypatch, copy=True)),
             "shuffled": seen(put(WORLDS[which](plain), monkeypatch, order=7)),
             "all three": seen(put(WORLDS[which](other), monkeypatch, copy=True, order=11))}
    back = {OTHER[k]: k for k in EXPERIMENTS}
    named = seen(put(WORLDS[which](renamed), monkeypatch), lambda k: back.get(k, k))
    monkeypatch.setattr(design, "datetime", Clock)
    monkeypatch.setattr(Clock, "at", datetime(2026, 11, 21, 0, 59, tzinfo=timezone.utc))
    kept = put(WORLDS[which](plain), monkeypatch, home=(tmp_path, "kept"))
    found["kept before the event"] = seen(kept)
    monkeypatch.setattr(Clock, "at", datetime(2026, 11, 21, 1, 1, tzinfo=timezone.utc))
    found["kept, read after it"] = seen(kept)
    found["made after it"] = seen(put(WORLDS[which](plain), monkeypatch, home=(tmp_path, "fresh")))
    assert {name: differ(want, got) for name, got in found.items()} == {name: [] for name in found}
    assert apart(want, named) == []


def test_only_the_winning_reading_of_a_call_contributes_to_the_fit(monkeypatch):
    def fitted(competitor_id, value):
        world = experiment(plain)
        competitor = next(line for line in world.lines if isinstance(line, dict) and line.get("id") == "first_e0")
        competitor.update(id=competitor_id, value=value)
        state, held = main_fit._read(put(world, monkeypatch), full=False)
        return state.meta["seed_key"], held.scores["exp-1"].quality["e0"][0]

    world = experiment(plain)
    calls = {line["call"]: line["value"] for line in world.lines if isinstance(line, dict)
             and line.get("run") == "e0" and line["id"].startswith("s_")}
    assert set(calls) == {"1", "2", "3"}
    seed, score = fitted("first_e0", 1.0)
    assert score == pytest.approx(sum(calls.values()) / 3)
    assert fitted("first_e0", 0.0) == (seed, score)
    changed_seed, changed_score = fitted("zz_e0", 1.0)
    assert changed_score == pytest.approx((1.0 + calls["2"] + calls["3"]) / 3)
    assert changed_seed != seed
