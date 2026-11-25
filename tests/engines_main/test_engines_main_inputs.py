"""What of the log enters the main belief of everything: the scorer's verdict, the dollars that were paid, the runs that
have a quality, and one state of the log."""

import pytest
from main_world import Imported, a_home, a_run, a_share, add, import_line, put

from loopmath.app import build
from loopmath.belief import fit as beliefs
from loopmath.belief.design import parse_run
from loopmath.contracts import builders, pipeline
from loopmath.contracts import prices as price_tables
from loopmath.contracts.builders import Arm, Plan, Truth
from loopmath.contracts.canon import canonical
from loopmath.contracts.cost import run_usd
from loopmath.contracts.interfaces import ScoreResult
from loopmath.contracts.project import project_run
from loopmath.engines import main_fit
from loopmath.engines.main_fit import everything, live_belief, paid_for, state_of

MODEL = "claude-sonnet-5"  # the price table has it
KEYS = ["exp-1/old", "exp-1/new"]


def is_run(line):
    return "arm" in line and "task_id" in line


def in_the_log(lines, files, change=lambda app, line: line):
    """An application whose log holds some lines of what was built, each changed."""
    app = build()
    for _, data in sorted(files.items()):
        app.log.attach(data)
    add(app, *(made for line in lines if (made := change(app, line)) is not None))
    return app


# A run is accepted when the experiment says so, whatever a document that is attached to it says.


def far_apart(blocks=12, **plan):
    """Runs of which the base's are all bad and the other's all good."""
    truth = Truth(arms={"old": Arm(0.0, 1.0, base=True), "new": Arm(1.0, 1.0)}, tasks={"t1": 0.0}, run_sd=0.0,
                  judges={"j1": builders.Reader()})
    return builders.build_log(truth, Plan(blocks=blocks, goal={"kind": "cost_per_accepted", "accept_at": 0.5},
                                          **plan), 0)


def the_opposite(rule=None):
    """Attach to each run a document whose own verdict is the opposite of its score."""
    def change(app, line):
        if not is_run(line):
            return line
        row = {**{k: line[k] for k in ("schema", "id", "task_id", "started_at", "ended_at", "cost")},
               "agent": "a-tool", "model": "made-up-1", "outcome": {"accepted": line["arm"] == "old"}}
        doc = project_run(row, None, (), price_tables.load())
        doc["run"].update(id=line["id"], ext={})
        if rule is not None:
            doc["run"]["acceptance_rule"] = rule
        return {**{k: line[k] for k in ("schema", "id", "experiment", "task_id", "arm", "pair", "started_at",
                                        "ended_at")},
                "document": {"sha256": app.log.attach(canonical(doc).encode())}}
    return change


@pytest.mark.parametrize("rule", [None, {"name": "r", "definition": "d", "requires": ["tests"]}])
def test_an_attached_document_does_not_turn_the_verdict(rule):
    built = far_apart()
    plain = everything(in_the_log(built.lines, built.files))
    turned = everything(in_the_log(built.lines, built.files, the_opposite(rule)))
    for engine in (plain, turned):
        assert engine.keys == KEYS and [engine.support(k)["own_runs"] for k in KEYS] == [12, 12]
        q = engine.q(KEYS)
        assert q[0] < 0.2 and q[1] > 0.8
        assert {r.key: r.quality for r in engine._rows.values()} == {KEYS[0]: 0.0, KEYS[1]: 1.0}


# The dollars are those of the store: what was paid stays as paid.


def priced(tokens, usd=10.0, n=12):
    """Runs that cost the same, with the tokens they used."""
    def change(app, line):
        if not is_run(line):
            return line
        return {**line, "model": MODEL, "cost": {"usd": usd, **({"tokens": tokens} if tokens else {})}}
    built = builders.build_log(Truth(arms={"old": Arm(0.5, 1.0, base=True)}, tasks={"t1": 0.0}), Plan(blocks=n), 0)
    return in_the_log(built.lines, built.files, change)


def read(doc):
    """A document as the belief of everything reads it."""
    return parse_run(doc, origin="user", paid=paid_for(doc, price_tables.load()))


def test_dollars_that_were_paid_stay_when_the_tokens_are_known():
    costs = []
    for tokens in (None, {"input": 1000, "output": 200}):
        app = priced(tokens)
        assert {run_usd(d) for d in app.store.runs("exp-1")} == {(10.0, "paid")}
        assert {a.usd for d in app.store.runs("exp-1") for a in read(d).attempts} == {10.0}
        costs.append(float(everything(app).c(KEYS[:1])[0]))
    assert costs[0] == pytest.approx(10.0, rel=0.1) and costs[1] == pytest.approx(costs[0], rel=1e-6)


def test_dollars_that_were_worked_out_are_the_stores():
    app = build()
    add(app, {**a_run(1, model=MODEL), "cost": {"tokens": {"input": 1_000_000, "output": 10_000}}})
    (doc,) = app.store.runs(None)
    usd, source = run_usd(doc)
    doc["run"]["ext"]["dev.loopmath.cost"]["usd"] = usd * 2  # at some other price table
    (attempt,) = read(doc).attempts
    assert source == "worked_out" and attempt.usd == usd * 2 and attempt.repriced


def test_the_dollars_of_several_stages_sum_to_the_runs():
    stages = [{"piece": f"p{i}", "role": "worker", "agent": "a-tool", "model": MODEL,
               "cost": {"usd": usd, "tokens": {"input": 1000, "output": 200}}} for i, usd in enumerate((2.0, 3.0))]
    row = {**a_run(1, model=MODEL), "stages": stages}
    del row["cost"]
    app = build()
    add(app, row)
    (doc,) = app.store.runs(None)
    assert [a.usd for a in read(doc).attempts] == [2.0, 3.0] and run_usd(doc) == (5.0, "paid")
    doc["run"]["ext"]["dev.loopmath.cost"]["usd"] = 10.0
    assert [a.usd for a in read(doc).attempts] == [4.0, 6.0]


def test_a_document_that_was_not_folded_is_priced_as_before():
    app = build()
    add(app, {**a_run(1, model=MODEL), "cost": {"usd": 10.0, "tokens": {"input": 1_000_000, "output": 10_000}}})
    (doc,) = app.store.runs(None)
    del doc["run"]["ext"]["dev.loopmath.cost"]
    (attempt,) = read(doc).attempts
    assert attempt.repriced and attempt.usd != 10.0


# A run with no quality is not in the belief of its experiment, with its cost neither.


def test_a_run_that_is_not_scored_does_not_move_the_cost():
    truth = Truth(arms={"old": Arm(0.5, 1.0, base=True)}, tasks={"t1": 0.0}, cost_sd=0.0)
    built = builders.build_log(truth, Plan(blocks=14), 0)
    runs = [line["id"] for line in built.lines if is_run(line)]

    def change(app, line):
        if is_run(line) and line["id"] in runs[2:]:
            return {**line, "cost": {"usd": 100.0}}
        return None if line.get("run") in runs[2:] else line

    scored = in_the_log([x for x in built.lines if x.get("run", x["id"]) not in runs[2:]], built.files)
    more = in_the_log(built.lines, built.files, change)
    one, two = everything(scored), everything(more)
    assert two.support(KEYS[0])["own_runs"] == 2 and len(more.store.runs("exp-1")) == 14
    assert two.c(KEYS[:1])[0] == pytest.approx(one.c(KEYS[:1])[0], rel=1e-9) and one.c(KEYS[:1])[0] < 2.0


# The quick fit is the quick one.


def test_a_setting_for_the_sampler_does_not_make_a_quick_fit_a_full_one(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(beliefs, "integrate_success", lambda h, seed, parents: asked.append(seed) or {})
    app = a_home(tmp_path)
    app.home.mkdir()
    (app.home / "config.toml").write_text('[belief]\nsuccess_head = "sampled"\n', "utf-8")
    add(app, *(a_run(i, accepted=i % 2 == 0) for i in range(4)))
    assert everything(app).fit_kind == "quick" and asked == []
    live_belief(app)
    assert asked == [] and everything(app, full=True).fit_kind == "full" and len(asked) == 1


# One state of the log.


def test_a_log_that_moves_while_it_is_read_is_read_again(tmp_path, monkeypatch):
    """Another call brings the store up to a newer log after the runs were read and before the fit is kept."""
    app, moved = a_home(tmp_path), []
    add(app, *(a_run(i) for i in range(3)))
    plain = main_fit.gather

    def slow(*given, **more):
        out = plain(*given, **more)
        if not moved:
            moved.append(True)
            add(app, a_run(9, model="made-up-9"))
        return out

    monkeypatch.setattr(main_fit, "gather", slow)
    engine = everything(app)
    assert len(engine.keys) == 2 and engine._reads().state.meta["runs_by_source"]["user"] == 4
    monkeypatch.setattr(main_fit, "gather", plain)
    again = everything(a_home(tmp_path))
    assert again.keys == engine.keys and state_of(app).meta["runs_by_source"]["user"] == 4


def test_a_prior_that_is_taken_while_the_log_is_read_waits_for_the_next_state(tmp_path, monkeypatch):
    """The source of the priors reads the log itself, which may be newer than the store."""
    app, moved = a_home(tmp_path, prior_source=Imported), []
    add(app, *(a_run(i, accepted=False) for i in range(3)))
    sha = app.log.attach(a_share([a_run(i) for i in range(12)]))
    plain = main_fit.gather

    def slow(*given, **more):
        out = plain(*given, **more)
        if not moved:
            moved.append(True)
            assert app.log.append([import_line(sha)]).ok  # and the store is not refreshed
        return out

    monkeypatch.setattr(main_fit, "gather", slow)
    state = live_belief(app).state
    assert app.store.as_of["log"] == app.log.snapshot().stamp  # it is of the log with the import
    assert sum(n for s, n in state.meta["runs_by_source"].items() if s.startswith("shared:")) == 12
    monkeypatch.setattr(main_fit, "gather", plain)
    assert live_belief(app).state.meta["runs_by_source"] == state.meta["runs_by_source"]


def test_a_log_that_never_rests_gives_no_belief(tmp_path, monkeypatch):
    app, n = a_home(tmp_path), iter(range(10, 30))
    add(app, *(a_run(i) for i in range(3)))
    plain = main_fit.gather

    def slow(*given, **more):
        out = plain(*given, **more)
        add(app, {**a_run(1), "id": f"run_more{next(n)}"})
        return out

    monkeypatch.setattr(main_fit, "gather", slow)
    with pytest.raises(pipeline.Moved):
        everything(app)
    assert next(n) == 10 + pipeline.TRIES and not (app.home / "store/belief").exists()


class Counted:
    """A scorer that counts how often it is asked, and that warns."""

    def __init__(self):
        self.asked = 0

    def score(self, given):
        self.asked += 1
        return ScoreResult({r["run"]: (min(1.0, max(0.0, r["value"])), 0.0) for r in given.readings},
                           warnings=({"code": "quality_cut", "text": "cut", "count": 1},))


def test_the_judge_fit_is_made_once_for_each_state_of_the_log(tmp_path):
    app = a_home(tmp_path, scorer=Counted)
    put(app, blocks=4)
    one, two = everything(app), everything(app)
    assert app.scorer.asked == 1 and one.q(one.keys).tolist() == two.q(two.keys).tolist()
    assert one._rows == two._rows and one.design.warnings == two.design.warnings and one.notes() == two.notes()
    live_belief(app)
    other = a_home(tmp_path, scorer=Counted)
    assert everything(other).q(one.keys).tolist() == one.q(one.keys).tolist() and other.scorer.asked == 0
    add(app, a_run(1))
    everything(app)
    assert app.scorer.asked == 2


def test_two_that_keep_a_belief_do_not_write_into_one_file(tmp_path, monkeypatch):
    """Each writes a file of its own beside it, and the last one that is renamed is the one that is there."""
    app, seen = a_home(tmp_path), []
    add(app, *(a_run(i) for i in range(3)))
    plain = main_fit.os.replace
    monkeypatch.setattr(main_fit.os, "replace", lambda a, b: (seen.append(str(a)), plain(a, b)))
    for _ in range(2):
        state_of(app)
        (app.home / "store/belief/quick.npz").write_bytes(b"")
    assert len(set(seen)) == 2
