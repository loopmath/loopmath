"""The dollars that the store folded for a run are in the cost fit, also where its document does not say what each
attempt cost, and only a run whose dollars the fit took counts as priced."""

import math

import numpy as np
import pytest
from main_world import a_home, add, in_the_log, is_run

from loopmath.belief import cost_recipe
from loopmath.belief.design import parse_run
from loopmath.belief.fit import HeadRows
from loopmath.belief.forest import Forest
from loopmath.contracts import builders
from loopmath.contracts import prices as price_tables
from loopmath.contracts.builders import Arm, Plan, Truth
from loopmath.contracts.canon import canonical
from loopmath.contracts.cost import run_usd
from loopmath.contracts.project import project_run
from loopmath.engines.main_fit import everything, paid_for

MODEL = "claude-sonnet-5"
KEYS = ["exp-1/old", "exp-1/new"]


def a_document(line, models, costs=None, change=None):
    """The document of a run with an attempt for each model, with the cost objects of its attempts."""
    row = {**{k: line[k] for k in ("schema", "id", "task_id", "started_at", "ended_at")}, "agent": "a-tool",
           "model": models[0]}
    if len(models) > 1:
        row["stages"] = [{"piece": f"p{i}", "role": "worker", "agent": "a-tool", "model": m}
                         for i, m in enumerate(models)]
    doc = project_run(row, None, (), price_tables.load())
    doc["run"].update(id=line["id"], ext={})
    for attempt, cost in zip(doc["attempts"], costs or [None] * len(models), strict=True):
        attempt.pop("cost", None)
        if cost is not None:
            attempt["cost"] = cost
    if change is not None:
        change(doc)
    return doc


def attached(usd, models=(MODEL,), costs=None, change=None, n=12):
    """A log of two candidates, whose runs have attached documents and lines that say what was paid for the run."""
    def the_line(app, line):
        if not is_run(line):
            return line
        doc = a_document(line, models, costs, change)
        return {**{k: line[k] for k in ("schema", "id", "experiment", "task_id", "arm", "pair", "started_at",
                                        "ended_at")},
                **({} if usd is None else {"cost": {"usd": usd}}),
                "document": {"sha256": app.log.attach(canonical(doc).encode())}}

    truth = Truth(arms={"old": Arm(0.5, 1.0, base=True), "new": Arm(0.7, 1.0)}, tasks={"t1": 0.0})
    built = builders.build_log(truth, Plan(blocks=n), 0)
    return in_the_log(built.lines, built.files, the_line)


def measured(usd):
    return {"usd": usd, "basis": "measured"}


def priced_runs(engine):
    return [engine.support(k)["own_priced_runs"] for k in engine.keys]


@pytest.mark.parametrize("usd", [1.0, 10.0])
def test_a_payment_is_in_the_fit_when_its_one_attempt_says_no_cost(usd):
    app = attached(usd)
    assert {run_usd(d) for d in app.store.runs("exp-1")} == {(usd, "paid")}
    engine, said = everything(app), everything(attached(usd, costs=[measured(usd)]))
    assert engine.c(KEYS) == pytest.approx([usd, usd], rel=0.1)
    assert engine.c(KEYS).tolist() == said.c(KEYS).tolist() and priced_runs(engine) == [12, 12]


@pytest.mark.parametrize("models", [(MODEL, MODEL), (MODEL, MODEL, MODEL), ("claude-opus-4.5", "made-up-1"),
                                    ("made-up-1", "made-up-2", "claude-haiku-4.5")])
@pytest.mark.parametrize("usd", [0.01, 1.0, 10.0])
def test_a_payment_for_several_attempts_is_one_observation_of_the_run(usd, models):
    app = attached(usd, models)
    engine = everything(app)
    assert engine.c(KEYS) == pytest.approx([usd, usd], rel=0.2) and priced_runs(engine) == [12, 12]
    head = engine._reads().state.meta["heads"]["cost"]
    assert (head["n_rows"], head["n_runs"]) == (24, 24)
    for doc in app.store.runs("exp-1"):
        parsed = parse_run(doc, origin="user", paid=paid_for(doc, price_tables.load()))
        assert parsed.attempts == [] and parsed.whole.usd == usd and not parsed.dropped
        assert [(piece, k) for piece, k, _ in parsed.whole.attempts] == [(f"p{i}", 1) for i in range(len(models))]


def test_more_runs_of_one_sum_tell_more():
    sds = []
    for n in (3, 12, 48):
        engine = everything(attached(2.0, ("claude-opus-4.5", "made-up-1"), n=n))
        sds.append(abs(engine.c(KEYS[:1])[0] / 2.0 - 1.0))
    assert sds[0] > sds[1] > sds[2] and sds[2] < 0.04


@pytest.mark.parametrize("costs", [[measured(0.25), None], [None, measured(0.25)], [measured(0.0), measured(0.0)],
                                   [{"input_tokens": 1000, "basis": "measured"}, None]])
def test_a_payment_whose_attempts_are_not_all_known_is_one_sum(costs):
    """The dollars that some attempts say are in the sum, and are not counted beside it."""
    models = ("made-up-1", "made-up-1")
    found = [everything(attached(10.0, models, given)).c(KEYS) for given in (costs, None)]
    assert found[0] == pytest.approx([10.0, 10.0], rel=0.2) and found[0].tolist() == found[1].tolist()


def test_a_payment_with_a_breakdown_enters_by_its_attempts():
    app = attached(10.0, (MODEL, MODEL), [measured(0.25), measured(0.75)])
    (doc, *_) = app.store.runs("exp-1")
    parsed = parse_run(doc, origin="user", paid=paid_for(doc, price_tables.load()))
    assert [a.usd for a in parsed.attempts] == [2.5, 7.5] and parsed.whole is None
    assert everything(app).c(KEYS) == pytest.approx([10.0, 10.0], rel=0.1)


def test_runs_with_a_breakdown_and_runs_without_are_one_fit():
    """Each run is told of once, by its attempts or by its sum."""
    def half(doc):
        if int(doc["run"]["id"].removeprefix("run_"), 16) % 2:
            for attempt in doc["attempts"]:
                del attempt["cost"]

    app = attached(10.0, (MODEL, "made-up-1"), [measured(9.0), measured(1.0)], half)
    docs = app.store.runs("exp-1")
    whole = sum(all("cost" not in a for a in d["attempts"]) for d in docs)
    assert 0 < whole < len(docs) == 24
    engine = everything(app)
    head = engine._reads().state.meta["heads"]["cost"]
    assert (head["n_rows"], head["n_runs"]) == (2 * (24 - whole) + whole, 24)
    assert engine.c(KEYS) == pytest.approx([10.0, 10.0], rel=0.15) and priced_runs(engine) == [12, 12]


def test_a_run_with_no_attempt_has_its_payment_in_the_fit():
    app = attached(10.0, change=lambda doc: doc.update(attempts=[]))
    engine = everything(app)
    assert engine.c(KEYS) == pytest.approx([10.0, 10.0], rel=0.2) and priced_runs(engine) == [12, 12]


def asserted(usd):
    return {"usd": usd, "basis": "measured", "ext": {"dev.loopmath.logmatch": {"tier": "asserted"}}}


def elsewhere(doc):
    """Its attempt is in no piece of its workflow."""
    for item in [*doc["attempts"], *doc["nodes"]]:
        item.pop("vertex", None)
    doc["attempts"][0]["node"] = doc["nodes"][0]["id"] = "somewhere"


@pytest.mark.parametrize("more", [{"costs": [asserted(1.0)]}, {"change": elsewhere}])
def test_a_run_whose_dollars_the_fit_does_not_take_is_not_priced(more):
    app = attached(1.0, **more)
    assert {run_usd(d) for d in app.store.runs("exp-1")} == {(1.0, "paid")}
    engine = everything(app)
    assert engine.support(KEYS[0])["own_runs"] == 12 and priced_runs(engine) == [0, 0]
    assert np.isnan(engine.c(KEYS)).all()


def test_a_free_run_counts_as_free():
    engine = everything(attached(0.0))
    assert priced_runs(engine) == [12, 12] and engine.c(KEYS).tolist() == [0.0, 0.0]


@pytest.mark.parametrize("models", [(MODEL,), (MODEL, MODEL)])
def test_a_payment_is_in_the_fit_under_the_shared_cost_level_too(tmp_path, models):
    found = []
    for i, usd in enumerate((1.0, 10.0)):
        app = a_home(tmp_path, f"home{i}")
        app.home.mkdir()
        (app.home / "config.toml").write_text('[belief]\nlevel = "shared"\n', "utf-8")
        for n in range(12):
            line = {"schema": "loopmath.harness-runs/0.1", "id": f"run_own{n}", "task_id": "x1",
                    "started_at": f"2026-10-{n + 1:02d}T00:00:00+00:00",
                    "ended_at": f"2026-10-{n + 1:02d}T00:10:00+00:00"}
            sha = app.log.attach(canonical(a_document(line, models)).encode())
            add(app, {**line, "cost": {"usd": usd}, "document": {"sha256": sha}})
        engine = everything(app)
        assert engine._reads().state.heads["cost"].recipe is None and priced_runs(engine) == [12]
        found.append(float(engine.c(engine.keys)[0]))
    assert 5.0 < found[1] / found[0] < 12.0 and found[0] == pytest.approx(1.0, rel=0.5)


# The sum of several attempts, in the cost law itself.


def a_row(model, effort, piece):
    return [(f"model:{model}", None, 1.0), (f"effort:{effort}", None, 1.0), (f"step:{piece}", None, 1.0)]


def law(whole=(), single=()):
    """The cost law of some runs: the rows of the attempts of each and its dollars, and runs of one attempt."""
    hr, sums = HeadRows("cost", "gaussian", "cost"), HeadRows("cost", "gaussian", "cost")
    for i, (terms, usd) in enumerate(single):
        hr.add(terms, math.log(usd), 1.0, f"s{i}", "user", None)
    for i, (rows, usd) in enumerate(whole):
        for terms in rows:
            sums.add(terms, math.log(usd), 1.0, f"w{i}", "user", None)
    hr.whole = sums if sums.rows else None
    return cost_recipe.fit_recipe(hr, Forest(), eb=True)


def expected(held, rows):
    """What a run of some attempts is expected to cost."""
    at = {n: i for i, n in enumerate(held["node_ids"])}
    cov, out = np.linalg.inv(held["fit"].precision.toarray()[1:, 1:]), 0.0
    for terms in rows:
        z = np.zeros(len(at))
        for node, _, value in cost_recipe.row_terms(held["recipe"], terms):
            z[at[node]] += value
        noise = cost_recipe.noise_variance(held["recipe"], terms)
        out += math.exp(z @ held["fit"].mean + (z[1:] @ cov @ z[1:] + noise) / 2)
    return out


@pytest.mark.parametrize("usd", [1e-4, 0.01, 1.0, 100.0, 1e4])
def test_a_run_is_expected_to_cost_what_the_sums_say(usd):
    rows = [a_row("claude-opus-4.5", "max", "a"), a_row("made-up-1", "low", "b"), a_row("gpt-5", "high", "c")]
    assert expected(law([(rows, usd)] * 400), rows) == pytest.approx(usd, rel=0.02)
    turned = law([(rows[::-1], usd)] * 400)
    assert expected(turned, rows) == pytest.approx(expected(law([(rows, usd)] * 400), rows), rel=1e-9)


def test_sums_and_single_attempts_agree():
    """Where each attempt's dollars are known from other runs, the sum of them moves nothing."""
    one, two = a_row("claude-opus-4.5", "max", "a"), a_row("made-up-1", "low", "b")
    rng = np.random.default_rng(0)
    single = [(t, usd * math.exp(x)) for t, usd in ((one, 5.0), (two, 0.2)) for x in rng.normal(-0.02, 0.2, 200)]
    sums = [([one, two], 5.2 * math.exp(x)) for x in rng.normal(-0.02, 0.2, 200)]
    plain, both = law(single=single), law(sums, single)
    for rows, usd in (([one], 5.0), ([two], 0.2), ([one, two], 5.2)):
        assert expected(plain, rows) == pytest.approx(usd, rel=0.05)
        assert expected(both, rows) == pytest.approx(usd, rel=0.05)


def test_a_law_with_no_sum_is_as_it_was():
    single = [(a_row(MODEL, "high", "a"), 1.0), (a_row("made-up-1", "low", "b"), 3.0)]
    held = law(single=single)
    assert held["n_rows"] == 2 and set(held["recipe"]["run_variance"]) == {
        cost_recipe.describe(t)[0] for t, _ in single}
