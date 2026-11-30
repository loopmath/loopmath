"""The main belief of everything in the log: what it is made of, when it is made, and what it says."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from main_world import AT, Imported, a_home, a_run, a_share, add, attached_run, import_line, put, remove_line

from loopmath.app import build
from loopmath.belief import fit as beliefs
from loopmath.contracts import answers, builders, pipeline
from loopmath.contracts.builders import Arm, Truth
from loopmath.contracts.interfaces import ScoreResult
from loopmath.contracts.state import overview
from loopmath.contracts.testing import a_truth, define
from loopmath.engines import main_fit
from loopmath.engines.main import Everything
from loopmath.engines.main_fit import everything, live_belief, newest, state_of
from loopmath.share import import_

sys.path.append(str(Path(__file__).resolve().parents[1] / "belief"))
import simdata  # noqa: E402

KEPT = "store/belief/quick.npz"


def same(one, two):
    """Whether two states are the same, to the last bit."""
    if set(one.heads) != set(two.heads):
        return False
    return all(a.nodes == b.nodes and a.meta == b.meta and np.array_equal(a.mean, b.mean) and np.array_equal(a.U, b.U)
               for a, b in ((one.heads[n], two.heads[n]) for n in one.heads))


@pytest.fixture
def fits(monkeypatch):
    """The documents of each fit that is made."""
    made, plain = [], beliefs.assemble

    def counted(documents, **more):
        documents = list(documents)
        made.append(documents)
        return plain(documents, **more)

    monkeypatch.setattr(beliefs, "assemble", counted)
    return made


# What it says.


def test_it_is_of_every_candidate_and_of_every_other_configuration():
    app = build()
    put(app, blocks=6, seed=3)
    add(app, *(a_run(i, task=f"x{i % 2}", accepted=i % 4 != 0, usd=0.5 + i / 10) for i in range(8)),
        a_run(8, model="made-up-2", usd=None))
    engine = everything(app)
    experiment, others = engine.keys[:2], engine.keys[2:]
    assert experiment == ["exp-1/old", "exp-1/new"] and len(others) == 2 and engine.fit_kind == "quick"
    q, c = engine.q(engine.keys), engine.c(engine.keys)
    assert abs(q[0] - 0.5) < 0.1 and abs(q[1] - 0.7) < 0.1 and np.all((q > 0) & (q < 1))
    assert c[0] == pytest.approx(1.0, rel=0.2) and c[1] == pytest.approx(0.6, rel=0.2)
    assert c[2] == pytest.approx(0.85, rel=0.3) and math.isnan(c[3])
    assert [engine.support(k)["own_runs"] for k in engine.keys] == [18, 18, 8, 1]
    assert [engine.support(k)["own_priced_runs"] for k in engine.keys] == [18, 18, 8, 0]
    lo, hi = engine.c_interval(engine.keys, 0.9)
    assert np.all((lo <= c)[:3] & (c <= hi)[:3])
    mean, cov = engine.normal(engine.keys)
    assert np.allclose(mean, q) and np.linalg.eigvalsh(cov).min() > -1e-12 and cov[0, 2] == 0  # of two heads
    draws, dollars = engine.draws(engine.keys, 4000, np.random.default_rng(1))
    assert np.allclose(draws.mean(axis=0), q, atol=0.02) and np.isnan(dollars[:, 3]).all()
    assert engine.misfit("exp-1/new") == "not checked" and engine.notes() == []
    assert engine.runs("exp-1/new", "t1") == 6 and engine.runs(others[0], "x1") == 4
    with pytest.raises(ValueError, match="takes no more runs"):
        engine.add([])


def test_it_says_of_a_configuration_what_the_live_belief_predicts():
    """Of an agent alone, of two with gates and of three at once, all from documents that were attached."""
    app, at = build(), simdata.SETTINGS
    configs = [simdata.config(simdata.SOLO, at[0]), simdata.config(simdata.IR, at[1], at[4]),
               simdata.config(simdata.SWEEP, at[0], at[5]), simdata.config(simdata.BON, at[3])]
    docs, _ = simdata.simulate(120, seed=4, source="live", n_tasks=12, configs=configs)
    add(app, *(attached_run(app, d) for d in docs))
    engine, state = everything(app), live_belief(app).state
    tasks = ["tsk_sim0001", "tsk_sim0002"]
    (q, sd), c = engine.by_task(engine.keys, tasks), engine.c_by_task(engine.keys, tasks)
    assert set(engine.keys) == {g.id for g in configs} and engine.notes() == []
    for i, key in enumerate(engine.keys):
        for j, task in enumerate(tasks):
            said = state.predict(engine._reads().task_of(key, task), engine._reads().subjects[key].config)
            assert q[i, j] == pytest.approx(said.p_success.mean, abs=0.01) and 0 < sd[i, j] < 0.5
            assert c[i, j] == pytest.approx(said.cost.usd.mean, rel=0.03)


def test_the_report_on_everything_takes_it():
    app = build()
    put(app, blocks=4)
    define(app, a_truth(), builders.Plan(id="exp-2", start="2026-11-02T00:00:00+00:00"))
    add(app, *(a_run(i) for i in range(3)))
    engine = everything(app)
    says = answers.engine_says(engine, engine.keys)
    assert {w["candidate"] for w in says if w["code"] == "prior_only"} == {"exp-2/old", "exp-2/new"}
    report = answers.describe_answer(None, engine, overview(app.store), warn=says)
    assert report["fit"] == {"engine": "main", "kind": "quick"} and answers.answer_problems(report) == []
    assert [engine.design.names_of(k) for k in engine.keys[:2]] == [("exp-1/old",), ("exp-1/new",)]


def test_a_run_the_belief_cannot_read_is_said():
    app = build()
    (doc,), _ = simdata.simulate(1, seed=4, source="live")
    del doc["run"]["configuration"]
    add(app, attached_run(app, doc), a_run(1))
    (note,) = everything(app).notes()
    assert note.startswith("this belief does not read every run: dropped 1")


def test_a_candidate_with_no_run_is_there_and_rests_on_the_prior():
    app = build()
    truth = Truth(arms={"old": Arm(0.5, 1.0, base=True), "new": Arm(0.7, 0.6)}, tasks={"t1": 0.0})
    define(app, truth, builders.Plan())
    pipeline.refresh(app)
    engine = everything(app)
    assert engine.keys == ["exp-1/old", "exp-1/new"] and all(engine.support(k)["prior_only"] for k in engine.keys)
    assert np.isfinite(engine.q(engine.keys)).all() and np.isnan(engine.c(engine.keys)).all()


def test_with_nothing_in_the_log_there_is_no_key():
    app = build()
    pipeline.refresh(app)
    engine = everything(app)
    assert engine.keys == [] and engine.q([]).shape == (0,) and engine.normal([])[1].shape == (0, 0)


def test_the_quality_of_an_experiment_is_over_its_own_tasks_and_weights():
    app = build()
    put(app, blocks=4, goal={"kind": "best_under_cost", "cost_cap_usd": 5.0})
    engine = everything(app)
    keys = ["exp-1/old", "exp-1/new"]
    weighted = engine.by_task(keys, list(app.store.experiment("exp-1").tasks))[0].mean(axis=1)
    assert np.allclose(engine.q(keys), weighted)


def test_two_experiments_do_not_share_a_name():
    app = build()
    put(app, blocks=6)
    other = a_truth(arms={"old": Arm(0.8, 2.0, base=True), "new": Arm(0.3, 0.2, {"prompt": "v9"})})
    put(app, other, seed=5, id="exp-2", blocks=6, start="2026-11-05T00:00:00+00:00")
    engine = everything(app)
    q = dict(zip(engine.keys, engine.q(engine.keys)))
    assert q["exp-2/old"] - q["exp-1/old"] > 0.15 and q["exp-1/new"] - q["exp-2/new"] > 0.2
    nodes = set(engine._reads().state.heads["score:quality"].nodes)
    assert {"candidate:exp-1/old", "candidate:exp-2/old"} <= nodes and "candidate:old" not in nodes


def test_a_goal_of_accepted_runs_is_read_from_what_is_accepted():
    app = build()
    put(app, blocks=10, seed=2, goal={"kind": "cost_per_accepted", "accept_at": 0.6})
    engine = everything(app)
    rows = {k: [r.quality for r in engine._rows.values() if r.key == k] for k in engine.keys}
    assert all(set(v) <= {0.0, 1.0} for v in rows.values())
    q = engine.q(["exp-1/old", "exp-1/new"])
    assert q[1] - q[0] > 0.2 and not any(h.startswith("score:") for h in engine._reads().state.heads)


# One quality per run.


class Turned:
    """A scorer that says the opposite of every reading."""

    def score(self, given):
        return ScoreResult({r["run"]: (1.0 - min(1.0, max(0.0, r["value"])), 0.0) for r in given.readings})


def test_a_runs_quality_is_the_scorers(monkeypatch):
    from loopmath.flows import judges

    monkeypatch.setattr(judges, "quality_map", lambda *a, **k: pytest.fail("the fit makes a judge fit of its own"))
    plain, turned = build(), build({"scorer": Turned})
    for app in (plain, turned):
        put(app, blocks=8)
    q, t = (dict(zip(e.keys, e.q(e.keys))) for e in (everything(plain), everything(turned)))
    assert q["exp-1/new"] > q["exp-1/old"] + 0.1 and t["exp-1/new"] < t["exp-1/old"] - 0.1


def test_a_run_with_no_quality_is_in_no_fit(fits):
    class Silent:
        def score(self, given):
            return ScoreResult({})

    app = build({"scorer": Silent})
    put(app, blocks=4)
    engine = everything(app)
    assert len(app.store.runs("exp-1")) == 24 and not any(s == "user" for given in fits for s, _ in given)
    assert "score:quality" not in state_of(app).heads and np.all(np.isnan(engine.c(engine.keys)))
    assert all(engine.support(k)["prior_only"] for k in engine.keys)


# What it is made of.


def test_every_source_is_passed_under_its_own_name(fits, monkeypatch):
    other = build()
    add(other, a_run(20))
    shipped = [("sweep", doc) for doc in other.store.runs(None)]
    monkeypatch.setattr(main_fit, "bundle_entries", lambda: iter(shipped))
    app = build({"prior_source": Imported})
    put(app, blocks=2)
    add(app, import_line(app.log.attach(a_share([a_run(i) for i in range(4)]))))
    everything(app)
    sources = [source for source, _ in fits[0]]
    assert sources.count("user") == 12 and sources.count("sweep") == 1
    assert sum(s.startswith("shared:") for s in sources) == 4 and len(sources) == 17


def test_a_shared_prior_is_used_between_its_import_and_its_removal(tmp_path, fits):
    app = a_home(tmp_path, prior_source=Imported)
    add(app, *(a_run(i, accepted=False) for i in range(3)))
    sha = app.log.attach(a_share([a_run(i, accepted=True, model="made-up-1") for i in range(12)]))

    def seen():
        state = live_belief(app).state
        return state, state.meta["runs_by_source"], float(everything(app).q(everything(app).keys)[0])

    before, sources, q0 = seen()
    assert not any(s.startswith("shared:") for s in sources)
    add(app, import_line(sha))
    between, sources, q1 = seen()
    (org,) = [s for s in sources if s.startswith("shared:")]
    assert sources[org] == 12 and q1 > q0 + 0.02
    rebuilt = a_home(tmp_path, home="again", logs=[tmp_path / "home" / "log"], prior_source=Imported)
    assert same(live_belief(rebuilt).state, between)  # the store is gone, and the log is all there is
    add(app, remove_line())
    after, sources, q2 = seen()
    assert not any(s.startswith("shared:") for s in sources) and q2 == pytest.approx(q0) and same(after, before)


def test_no_prior_file_under_the_home_is_read(tmp_path, monkeypatch):
    """Today's folder of shared priors may be there, and is not looked at."""
    app = a_home(tmp_path)
    add(app, a_run(1))
    path = import_.priors_path(app.home, "0123456789abcdef")
    path.parent.mkdir(parents=True)
    path.write_bytes(a_share([a_run(i) for i in range(4)]))
    assert not any(s.startswith("shared") for s in live_belief(app).state.meta["runs_by_source"])


def test_a_source_with_no_shared_priors_gives_none():
    app = build()  # its fake knows statements alone
    assert main_fit.shared(app) == []


# When it is made.


def test_it_is_made_once_for_each_state_of_the_log(tmp_path, fits):
    app = a_home(tmp_path)
    put(app, blocks=3)
    one = everything(app)
    assert len(fits) == 1 and (app.home / KEPT).is_file()
    two, live = everything(app), live_belief(app)
    assert len(fits) == 1 and same(one._reads().state, live.state)
    assert np.array_equal(one.q(one.keys), two.q(two.keys))
    again = a_home(tmp_path)
    assert same(live_belief(again).state, live.state) and len(fits) == 1
    add(app, a_run(1))
    assert len(everything(app).keys) == 3 and len(fits) == 2
    live_belief(app)
    assert len(fits) == 2


def test_a_setting_of_the_belief_makes_it_again(tmp_path, fits):
    app = a_home(tmp_path)
    add(app, *(a_run(i) for i in range(4)))
    live_belief(app)
    (app.home / "config.toml").write_text('[belief]\nlevel = "shared"\n', "utf-8")
    state = live_belief(a_home(tmp_path)).state
    assert len(fits) == 2 and "recipe" not in state.heads["cost"].meta


def test_what_is_kept_and_cannot_be_read_is_made_again(tmp_path, fits):
    app = a_home(tmp_path)
    put(app, blocks=2)
    one = live_belief(app).state
    for bad in (b"", b"no file", (app.home / KEPT).read_bytes()[:-200]):
        (app.home / KEPT).write_bytes(bad)
        assert same(live_belief(app).state, one)
    assert len(fits) == 4


def test_a_folder_that_cannot_be_written_to_is_no_reason_to_fail(tmp_path, fits):
    app = a_home(tmp_path)
    put(app, blocks=2)
    (app.home / "store").mkdir(exist_ok=True)
    (app.home / "store" / "belief").write_text("a file", "utf-8")
    one = live_belief(app).state
    assert same(live_belief(app).state, one) and len(fits) == 2


def test_with_no_home_it_is_in_memory(fits):
    app = build()
    put(app, blocks=2)
    assert same(live_belief(app).state, live_belief(app).state) and len(fits) == 2


def test_a_store_that_was_thrown_away_changes_nothing(tmp_path, fits):
    app = a_home(tmp_path)
    put(app, blocks=3)
    add(app, *(a_run(i) for i in range(3)))
    one, engine = live_belief(app).state, everything(app)
    other = a_home(tmp_path, home="other", logs=[tmp_path / "home" / "log"])
    assert same(live_belief(other).state, one) and len(fits) == 2
    again = everything(other)
    assert again.keys == engine.keys and np.array_equal(again.q(again.keys), engine.q(engine.keys))
    app.store.rebuild(app.log, pipeline.price_tables.load(app.prices))
    assert same(live_belief(app).state, one)


def test_the_clock_is_not_read():
    app = build()
    put(app, blocks=2)
    docs = app.store.runs(None)
    newer = newest(docs)
    assert newer.isoformat() <= AT and state_of(app).meta["created_at"] == newer.isoformat(timespec="seconds")
    assert newest([]).year == 1970


def test_the_store_keeps_out_of_what_is_kept(tmp_path):
    """The store deletes the generations it made, and the belief beside them stays."""
    app = a_home(tmp_path)
    put(app, blocks=2)
    live_belief(app)
    add(app, a_run(1))
    app.store.rebuild(app.log, pipeline.price_tables.load(app.prices))
    assert (app.home / KEPT).is_file() and app.store.left == []


def test_the_full_fit_samples_and_is_kept_apart(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(beliefs, "integrate_success", lambda h, seed, parents: asked.append(seed) or {})
    app = a_home(tmp_path)
    add(app, *(a_run(i, accepted=i % 2 == 0) for i in range(4)))
    assert everything(app).fit_kind == "quick" and asked == []
    full = everything(app, full=True)
    assert isinstance(full, Everything) and full.fit_kind == "full" and len(asked) == 1
    everything(app, full=True)
    live_belief(app)
    assert len(asked) == 1 and (app.home / "store/belief/full.npz").is_file()


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("previous", ["JudgeScorer", "RunScorer", "OutcomeScorer"])
def test_a_fit_saved_by_the_previous_scorer_is_rebuilt_on_the_same_log(tmp_path, monkeypatch, full, previous):
    from loopmath.score import JudgeScorer

    app = a_home(tmp_path, scorer=JudgeScorer)
    put(app, blocks=1, form="accepted")
    as_of = dict(app.store.as_of)
    name_of = app.name_of
    with monkeypatch.context() as old:
        old_scorer = f"loopmath.score.scorer.{previous}"
        old.setattr(app, "name_of", lambda name: old_scorer if name == "scorer" else name_of(name))
        old_key = main_fit._key(app, full, as_of, main_fit.settings(app))
    path = main_fit._path(app, full)
    main_fit._keep(path, old_key, main_fit.Kept(None, {}, {}))
    assert main_fit._load(path, old_key) is not None
    # Count assembly without running a full sampler. Reading it a second time must reuse the new fit.
    calls = []
    monkeypatch.setattr(main_fit, "_assembled", lambda *args: calls.append(True))
    state_of(app, full)
    state_of(app, full)
    assert calls == [True]
    assert app.store.as_of == as_of and main_fit._load(path, old_key) is None
