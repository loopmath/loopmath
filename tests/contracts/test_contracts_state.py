"""Which runs count and as what, and what `next` reads from it."""

import random

import pytest

from loopmath.contracts import state as st
from loopmath.contracts import testing
from loopmath.contracts.testing import an_experiment

EXP = an_experiment(tasks={"ids": ["t1", "t2", "t3"], "held_back": ["t3"]})
NO_TAKES = st.Takes()


def run(ident, arm="old", task="t1", pair="t1#1", minute=0, by="plan", **more):
    chosen = {"by": by} if by else None
    return st.Run(ident, arm, task, pair, f"2026-11-02T00:{minute:02d}:00+00:00", more.pop("status", "done"), chosen, **more)


def counts(*runs, takes=NO_TAKES):
    seen = None
    given = list(runs)
    for i in range(6):
        random.Random(i).shuffle(given)
        got = {k: (v.used, set(v.counts), v.block) for k, v in st.classify(given, EXP, takes).items()}
        assert seen in (None, got), "the order of the runs must not matter"
        seen = got
    return seen


def taken(**held):
    """A take that handed out run `held[ident] = key` of each."""
    out = st.Takes()
    for ident, key in held.items():
        out.ever.add(key)
        out.held.setdefault(key, []).append(ident.replace("_", "-"))
    return out


def test_a_run_that_was_asked_for():
    for by in ("plan", "draw"):
        assert counts(run("r-1", by=by)) == {"r-1": (True, {st.OWN}, "t1#1")}
    for by in (None, "person"):
        takes = taken(r_1=("old", "t1", "t1#1"))
        assert counts(run("r-1", by=by), takes=takes) == {"r-1": (True, {st.OWN}, "t1#1")}


def test_a_run_nobody_asked_for():
    for by in (None, "person"):
        assert counts(run("r-1", by=by)) == {"r-1": (True, {st.OWN, st.NOT_ASKED}, "t1#1")}


def test_a_run_with_no_block_is_a_block_of_its_own():
    got = counts(run("r-1", pair=None, by=None), run("r-2", pair=None, by=None))
    assert got == {i: (True, {st.OWN, st.NOT_ASKED}, f"t1@{i}") for i in ("r-1", "r-2")}


def test_a_further_run_on_a_key():
    got = counts(run("r-1", minute=0), run("r-2", minute=1))
    assert got == {"r-1": (True, {st.OWN}, "t1#1"), "r-2": (True, {st.EXTRA, st.NOT_ASKED}, None)}


def test_the_run_that_was_asked_for_fills_the_key_though_it_came_later():
    got = counts(run("r-1", by=None, minute=0), run("r-2", minute=5))
    assert got["r-2"] == (True, {st.OWN}, "t1#1") and got["r-1"] == (True, {st.EXTRA, st.NOT_ASKED}, None)


def test_the_run_a_take_handed_out_fills_the_key():
    takes = taken(r_2=("old", "t1", "t1#1"))
    got = counts(run("r-1", minute=0), run("r-2", minute=5), takes=takes)
    assert got["r-2"][1] == {st.OWN} and st.EXTRA in got["r-1"][1]


def test_a_candidate_and_a_task_that_are_not_listed():
    got = counts(run("r-1", arm="stray"), run("r-2", task="t9", pair="t9#1", minute=1),
                 run("r-3", arm="stray", task="t9", minute=2))
    assert got["r-1"] == (True, {st.UNDECLARED, st.NOT_ASKED}, None)
    assert got["r-2"] == (False, {st.UNKNOWN_TASK}, None)
    assert got["r-3"] == (False, {st.UNKNOWN_TASK, st.UNDECLARED, st.NOT_ASKED}, None)


def test_a_held_back_task_is_a_task():
    assert counts(run("r-1", task="t3", pair="t3#1")) == {"r-1": (True, {st.OWN}, "t3#1")}


def test_a_failed_run_and_the_one_that_replaces_it():
    got = counts(run("r-1", status="failed"), run("r-2", minute=1, replaces="r-1"))
    assert got == {"r-1": (False, {st.REPLACED}, None), "r-2": (True, {st.OWN}, "t1#1")}
    assert counts(run("r-1", status="failed")) == {"r-1": (False, {st.FAILED}, None)}
    got = counts(run("r-1", status="failed"), run("r-2", minute=1))
    assert got["r-2"] == (True, {st.OWN}, "t1#1") and got["r-1"][1] == {st.FAILED}


def test_a_replaced_run_is_not_used_whatever_it_gave():
    got = counts(run("r-1"), run("r-2", minute=1, replaces="r-1"))
    assert got["r-1"] == (False, {st.REPLACED}, None) and got["r-2"] == (True, {st.OWN}, "t1#1")


def test_a_run_that_replaces_one_that_is_not_here():
    assert counts(run("r-2", replaces="r-0"))["r-2"] == (True, {st.OWN}, "t1#1")


@pytest.mark.parametrize("seed", range(20))
def test_every_run_has_one_place(seed):
    rng = random.Random(seed)
    runs = [run(f"r-{i}", rng.choice(["old", "new", "stray"]), rng.choice(["t1", "t2", "t9"]),
                rng.choice(["b#1", "b#2", None]), rng.randrange(50), rng.choice([None, "plan", "draw", "person"]),
                status=rng.choice(["done", "done", "failed"])) for i in range(40)]
    got = counts(*runs)
    assert set(got) == {r.id for r in runs}
    blocks = [(r.arm, r.task, got[r.id][2]) for r in runs if got[r.id][2] is not None]
    assert len(blocks) == len(set(blocks)), "a key has one run in its block"
    for r in runs:
        used, words, block = got[r.id]
        assert (r.arm == "stray") == (st.UNDECLARED in words) and (r.arm != "stray" or st.NOT_ASKED in words)
        place = words - {st.NOT_ASKED, st.UNDECLARED}
        assert len(place) == 1 or (place == set() and r.arm == "stray"), words
        assert (block is not None) == (place == {st.OWN})
        assert used == (place <= {st.OWN, st.EXTRA})


def test_a_take_that_was_overruled_holds_nothing_and_its_runs_were_still_asked_for():
    def take(ident, at, *runs):
        return {"id": ident, "experiment": "exp-1", "did": "take", "at": at, "by": "x", "runs":
                [{"id": r, "task_id": "t1", "arm": "old", "pair": "t1#1", **more} for r, more in runs]}

    one = take("d-1", "2026-11-02T00:00:00+00:00", ("r-1", {}))
    two = take("d-2", "2026-11-02T00:01:00+00:00", ("r-2", {}))
    key = ("old", "t1", "t1#1")
    assert st.takes_of([one]).held == {key: ["r-1"]}
    both = st.takes_of([two, one])
    assert both.held == {key: ["r-1"]} and both.twice == [(key, "d-1", "d-2")]
    over = {"id": "d-3", "experiment": "exp-1", "did": "overrule", "target": "d-1", "at": "2026-11-02T00:02:00+00:00"}
    freed = st.takes_of([one, over])
    assert freed.held == {} and freed.ever == {key}
    assert st.takes_of([one, two, over]).held == {key: ["r-2"]}
    again = take("d-4", "2026-11-02T00:03:00+00:00", ("r-3", {"replaces": "r-1"}))
    assert st.takes_of([one, again]).held == {key: ["r-1", "r-3"]} and not st.takes_of([one, again]).twice


def test_the_id_of_a_run_that_is_handed_out():
    key = ("new", "t1", "t1#1")
    ids = {st.handout_id("exp-1", key, 1), st.handout_id("exp-1", key, 2), st.handout_id("exp-2", key, 1),
           st.handout_id("exp-1", key, 1, "d-1"), st.handout_id("exp-1", ("old", "t1", "t1#1"), 1)}
    assert len(ids) == 5
    for ident in ids:
        assert len(ident) == 16 and ident.startswith("run_") and all(c in "0123456789abcdef" for c in ident[4:])


def test_what_judging_cost():
    from loopmath.contracts import pipeline
    from test_contracts_readings import _app

    app = _app()
    assert app.log.append([
        testing.a_row("r-1", experiment="exp-1", arm="old", pair="t1#1", cost={"usd": 1.0}),
        testing.a_score("s-1", "r-1", cost={"usd": 0.1}), testing.a_score("s-2", "r-1", cost={"usd": 0.2}, call="2"),
        testing.a_score("s-3", "r-1", cost={"usd": 0.4}, replaces="s-2", at="2026-11-03T00:00:00+00:00", call="2"),
        testing.a_score("s-4", "r-1", cost={"usd": 8}, study="st-1"),
        testing.a_score("s-5", "r-1", judge="ana", by="person", cost={"minutes": 3})]).ok
    spent = pipeline.look(app, "exp-1").state.spent
    assert spent.runs_usd == 1.0 and spent.judging_usd == pytest.approx(0.7) and spent.unknown == 0


def test_a_look_leaves_the_scored_runs_in_the_state_for_the_describer():
    from loopmath.contracts import pipeline
    from test_contracts_readings import _app

    app = _app()
    assert app.log.append([
        testing.a_row("r-1", experiment="exp-1", arm="old", pair="t1#1"),
        testing.a_row("r-2", experiment="exp-1", arm="new", pair="t1#1"),
        testing.a_row("r-3", experiment="exp-1", arm="new", pair="t2#1", task_id="t2"),
        testing.a_score("s-1", "r-1", value=0.2), testing.a_score("s-2", "r-1", value=0.6, judge="ana", by="person"),
        testing.a_score("s-3", "r-2", value=0.9)]).ok
    seen = pipeline.look(app, "exp-1")
    assert seen.state.rows == st.run_rows(seen.state, seen.scores, seen.design, seen.experiment)
    held = {row.run: row for row in seen.state.rows}
    assert set(held) == {"r-1", "r-2"}  # a run with no score has no row
    assert all(held[r].quality == seen.scores.quality[r][0] for r in held)  # the scorer's, one for each run
    assert held["r-2"].key == seen.design.key_of("new") and held["r-2"].task == "t1"
    assert st.loop_state(app.store, seen.experiment).rows is None  # a state that nothing scored says so

    got, real = [], app.describer

    class Spy:
        def describe(self, experiment, engine, state):
            got.append(state.rows)
            return real.describe(experiment, engine, state)

    app._made["describer"] = Spy()
    pipeline.describe_answer(app, "exp-1")
    assert got == [seen.state.rows]


def test_a_row_says_when_its_run_was_and_where_its_dollars_come_from():
    """An engine takes the time of a run, whether its dollars were paid or worked out from tokens, and with which
    price table they were worked out."""
    from loopmath.contracts import pipeline, prices
    from test_contracts_readings import _app

    app, at = _app(), "2026-11-02T10:00:00+00:00"
    assert app.log.append([
        testing.a_row("r-1", experiment="exp-1", arm="old", pair="t1#1", cost={"usd": 1.5}, ended_at=at),
        testing.a_row("r-2", experiment="exp-1", arm="new", pair="t1#1", model="claude-sonnet-5",
                      cost={"tokens": {"input": 1000, "output": 100}}),
        testing.a_row("r-3", experiment="exp-1", arm="new", pair="t2#1", task_id="t2"),
        *(testing.a_score(f"s-{i}", f"r-{i}", value=0.5) for i in (1, 2, 3))]).ok
    seen = pipeline.look(app, "exp-1")
    held = {row.run: row for row in seen.state.rows}
    assert (held["r-1"].usd, held["r-1"].usd_source, held["r-1"].usd_prices) == (1.5, "paid", None)
    assert held["r-2"].usd > 0 and held["r-2"].usd_source == "worked_out"
    assert held["r-2"].usd_prices == prices.digest(prices.load(app.prices))
    assert (held["r-3"].usd, held["r-3"].usd_source, held["r-3"].usd_prices) == (None, None, None)
    assert [held[run].at for run in ("r-1", "r-2", "r-3")] == [at, None, None]  # a run with no time has none
    assert st.RunRow("x", "old", "t1", 0.5, 0.0, None, None, True).at is None  # a row made by hand may leave them out


def test_an_engine_takes_the_stated_priors_in_the_order_of_what_they_say():
    """The id of a line holds the time it was written at, so the order of two lines of one command is not the same
    in two logs. An engine that takes statements one after the other must not answer by that order."""
    from types import SimpleNamespace

    from loopmath.contracts import pipeline
    from test_contracts_readings import _app

    given = (("old", 0.4, "p_2"), ("new", 0.7, "p_1"), ("new", 0.7, "p_3"), ("new", 0.6, "p_0"))
    said = [{"about": "quality", "candidate": name, "versus": None, "value": value, "sd": 0.2, "line": line}
            for name, value, line in given]
    one, turned = (SimpleNamespace(prior_source=SimpleNamespace(statements=lambda found, given=given: list(given)))
                   for given in (said, said[::-1]))
    def said_by(app):
        return [{**statement, "line": None} for statement in pipeline.stated(app, None)]

    assert [s["line"] for s in pipeline.stated(one, None)] == ["p_0", "p_1", "p_3", "p_2"]
    assert said_by(turned) == said_by(one)  # two that say the same may change places: nothing tells them apart

    app, got = _app(), []
    assert app.log.append([testing.a_row("r-1", experiment="exp-1", arm="old", pair="t1#1"), testing.a_score()]).ok
    app._made["prior_source"] = SimpleNamespace(statements=lambda found: said[::-1])
    made = app.use["engine"]
    app.use["engine"] = lambda found, design, statements, table: (got.append(list(statements)),
                                                                   made(found, design, statements, table))[1]
    pipeline.look(app, "exp-1")
    assert [[{**statement, "line": None} for statement in taken] for taken in got] == [said_by(one)]


def test_a_report_on_everything_gets_each_experiment_as_a_look_leaves_it():
    from loopmath.contracts import builders, pipeline, prices, warnings
    from test_contracts_readings import _app

    app = _app()
    testing.define(app, testing.a_truth(), builders.Plan(id="exp-2"))
    assert app.log.append([
        testing.a_row("r-1", experiment="exp-1", arm="old", pair="t1#1"),
        testing.a_row("r-2", experiment="exp-1", arm="new", pair="t1#1"),
        testing.a_row("r-3", experiment="exp-2", arm="new"), testing.a_row("r-4", experiment="exp-2", arm="old"),
        testing.a_row("r-5"),
        testing.a_score("s-1", "r-1", value=0.2), testing.a_score("s-2", "r-1", value=0.6, judge="ana", by="person"),
        testing.a_score("s-2b", "r-2", value=0.9), testing.a_score("s-3", "r-3", value=0.4)]).ok
    got, real = [], app.describer

    class Spy:
        def describe(self, experiment, engine, state):
            got.append((experiment, engine, state))
            return real.describe(experiment, engine, state)

    app._made["describer"] = Spy()
    pipeline.describe_answer(app, None)
    (experiment, engine, seen), = got
    assert experiment is None and engine is None and sorted(seen.states) == ["exp-1", "exp-2"]
    looks = {ident: pipeline.look(app, ident) for ident in seen.states}
    for ident, look in looks.items():  # a run reads the same in the report on everything and in its experiment's
        assert seen.states[ident].rows == look.state.rows and seen.states[ident].warnings == look.state.warnings
    assert [row.run for row in seen.states["exp-1"].rows] == ["r-1", "r-2"]
    assert [row.run for row in seen.states["exp-2"].rows] == ["r-3"]  # a run with no score has no row
    told = [w for look in looks.values() for w in look.state.warnings]
    assert seen.warnings == warnings.unique([*app.store.report(), *told]) and told
    assert len(seen.others) == 1 and seen.spent == st.overview(app.store).spent

    table = prices.load(app.prices)
    state, design, scores = pipeline.scored(app, app.store.experiment("exp-1"), table)
    whole = looks["exp-1"]  # a look is this, and a belief that took the rows
    assert (state.rows, scores.quality, design.keys) == (whole.state.rows, whole.scores.quality, whole.design.keys)
    assert state.warnings == whole.state.warnings
    assert st.overview(app.store).states["exp-1"].rows is None  # an overview that nothing scored says so


def test_a_report_on_everything_gets_the_engine_of_everything_that_the_application_has():
    """With no experiment the describer is handed the application's `everything()`: none from the fake, and the engine
    of an application that has one."""
    from loopmath.app import INTERFACES, build
    from loopmath.contracts import fakes, pipeline

    def one_engine(app):
        return marker

    marker = object()
    assert fakes.no_everything(None) is None
    for use, want in (({}, None), ({"everything": one_engine}, marker)):
        app, got = build({**dict.fromkeys(INTERFACES, "fake"), **use}), []
        assert app.everything() is want

        class Spy:
            def describe(self, experiment, engine, state):
                got.append((experiment, engine))
                return {}

        app._made["describer"] = Spy()
        assert pipeline.describe_answer(app, None) == {}
        assert got == [(None, want)]
