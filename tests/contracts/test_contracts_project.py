"""From a row to an OCP document: one way, and the same bytes every time."""

import builtins
import copy
import json
import sys
import time

import pytest

from loopmath.contracts import builders, cost, ext, fakes, fold, lines, prices, project, testing
from loopmath.contracts import experiment as experiments
from loopmath.contracts import readings as rd
from loopmath.contracts.canon import canonical, sha256
from loopmath.contracts.testing import a_row, a_score, an_experiment
from loopmath.harness_runs import rows, to_ocp
from loopmath.ocp import conformance

TABLE = testing.table()
EXP = an_experiment()


def made(row, scores=(), experiment=EXP, table=TABLE, **more):
    found = experiment if row.get("experiment") else None
    return project.project_run(row, found, rd.of_run(row, found, scores), table, **more)


def good(doc):
    assert [f for f in conformance.validate_doc(doc) if f.level == "error"] == []
    assert ext.check_ext(doc) == []
    return doc


def ours(**more):
    return a_row(**{"experiment": "exp-1", "arm": "new", "pair": "t1#1", **more})


def test_the_same_row_a_second_apart():
    plain = {"schema": rows.SCHEMA, "task_id": "t1", "outcome": {"score": 0.5}}
    given = (plain, {**plain, "experiment": "exp-1", "arm": "new"}, ours(), ours(ended_at=testing.AT))
    before = [canonical(made(row)) for row in given]
    time.sleep(1.05)
    assert [canonical(made(row)) for row in given] == before


def test_a_row_with_no_time_gets_the_time_of_its_experiment():
    doc = made({"schema": rows.SCHEMA, "task_id": "t1", "experiment": "exp-1", "arm": "new", "outcome": {"score": 0.5}})
    assert {s["observed_at"] for s in doc["run"]["signals"]} == {EXP.at}
    doc = made({"schema": rows.SCHEMA, "task_id": "t1", "outcome": {"score": 0.5}})
    assert {s["observed_at"] for s in doc["run"]["signals"]} == {"1970-01-01T00:00:00+00:00"}


def test_a_row_of_an_experiment():
    row = ours(outcome={"score": 0.4, "judge": "j1"}, ended_at=testing.AT,
               chosen={"by": "plan", "p": None, "predicted": 0.6})
    score = {k: v for k, v in a_score("s-1", "r-1", sd=0.1, judge="ana", by="person").items()}
    doc = good(made(row, [score], asked={"used": True, "counts": ["own"]}))
    run = doc["run"]
    assert doc["ocp"] == "0.4" and run["flow"] == {"id": "exp-1", "version": 1, "digest": EXP.digest, "arm": "new"}
    assert run["acceptance_rule"] == EXP.acceptance_rule and run["labels"]["arm"] == "new"
    assert [s["id"] for s in run["signals"]] == ["r-1#outcome/j1/quality", "s-1"]
    assert run["ext"]["dev.loopmath.log"] == {"run": "r-1", "lines": ["r-1", "s-1"], "at": testing.AT, "status": "done",
                                              "experiment": "exp-1", "arm": "new", "task": "t1", "pair": "t1#1"}
    assert run["ext"]["dev.loopmath.chosen"] == row["chosen"]
    assert run["ext"]["dev.loopmath.asked"] == {"used": True, "counts": ["own"]}
    assert run["id"] != "r-1" and row["outcome"], "the row is not changed, and the document has an id of its own"


def test_its_flow_and_its_runs_agree():
    doc = made(ours(outcome={"score": 0.4}))
    flow = experiments.from_input(testing.an_input())
    assert [f for of in conformance.validate_many([flow, doc]) for f in of if f.level == "error"] == []
    assert doc["run"]["flow"]["digest"] == flow["flow"]["digest"]


def test_a_row_of_no_experiment_is_what_it_was():
    row = a_row("r-1", outcome={"accepted": True, "by": "tests"}, ended_at=testing.AT, model="gpt-5.4",
                cost={"tokens": {"input": 1000, "output": 200}}, harness_config={"a": 1})
    doc, old = good(made(row)), to_ocp(row, observed_default=testing.AT, prices=TABLE)
    for member in ("ocp", "producer", "task", "attempts"):
        assert doc.get(member) == old.get(member)
    rest = {k: v for k, v in doc["run"].items() if k != "ext"}
    assert rest == {k: v for k, v in old["run"].items() if k != "ext"}
    for key, value in old["run"].get("ext", {}).items():
        assert doc["run"]["ext"][key] == value


def test_a_member_of_the_row_that_the_log_added_is_not_in_the_document():
    doc = made(ours(chosen={"by": "plan"}, replaces="r-0"))
    held = json.dumps({k: v for k, v in doc["run"].items() if k != "ext"})
    assert "replaces" not in held and '"chosen"' not in held
    assert doc["run"]["ext"]["dev.loopmath.log"]["replaces"] == "r-0"


def test_a_harness_given_as_text():
    row = ours(harness="/no/such/folder", outcome={"score": 0.4})
    doc = good(made(row))
    assert doc["run"]["ext"]["dev.loopmath.log"]["harness"] == "/no/such/folder"
    assert canonical({**doc, "run": {**doc["run"], "ext": {}}}) == \
        canonical({**(other := made({k: v for k, v in row.items() if k != "harness"})),
                   "run": {**other["run"], "ext": {}}})


@pytest.mark.parametrize("more", [{}, {"harness": "/no/such/folder"}, {"outcome": {"score": 0.4}},
                                  {"experiment": None, "arm": None, "pair": None, "outcome": {"accepted": True}}])
def test_a_row_projects_with_the_harness_record_package_blocked(more, monkeypatch):
    for name in [n for n in sys.modules if n == "loopmath.harness_record" or n.startswith("loopmath.harness_record.")]:
        monkeypatch.delitem(sys.modules, name)
    real = builtins.__import__

    def blocked(name, globals=None, locals=None, fromlist=(), level=0):
        package = (globals or {}).get("__package__") or ""
        whole = ".".join([*package.split(".")[:len(package.split(".")) - level + 1], *([name] if name else [])]) \
            if level else name
        parts = [whole, *(f"{whole}.{f}" for f in fromlist or ())]
        if any(p == "loopmath.harness_record" or p.startswith("loopmath.harness_record.") for p in parts):
            raise ImportError(f"blocked: {whole}")
        return real(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(ImportError, match="blocked"):
        import loopmath.harness_record  # noqa: F401
    made({k: v for k, v in ours(**more).items() if v is not None})


# Dollars.


@pytest.mark.parametrize("usd", [0.0000004, 0, 0.1 + 0.2, 12, 1e-12, 123456.789012345])
def test_paid_dollars_are_read_back_exactly(usd):
    assert cost.run_usd(made(ours(cost={"usd": usd}))) == (usd, "paid")


@pytest.mark.parametrize("held", [None, {}, {"usd": None}, {"usd": None, "complete": False},
                                  {"tokens": {"input": 10}, "complete": False}])
def test_unknown_dollars_are_null(held):
    doc = made(ours(cost=held) if held is not None else {k: v for k, v in ours().items() if k != "cost"})
    assert cost.run_usd(doc) == (None, None)
    assert doc["run"]["ext"]["dev.loopmath.cost"] == {"usd": None, "source": None, "prices": None}


def test_a_run_with_no_tokens_and_no_dollars_is_free_only_when_it_says_so():
    assert cost.run_usd(made(ours(cost={"usd": 0}))) == (0, "paid")


def test_worked_out_dollars_name_their_table_and_change_with_it(tmp_path):
    other = prices.load(testing.dearer(tmp_path))
    row = ours(model="gpt-5.4", cost={"tokens": {"input": 1000, "output": 200}})
    (usd, source), (more, _) = cost.run_usd(made(row)), cost.run_usd(made(row, table=other))
    assert source == "worked_out" and more == pytest.approx(3 * usd)
    assert made(row)["run"]["ext"]["dev.loopmath.cost"]["prices"] == prices.digest(TABLE) != prices.digest(other)
    paid = ours(model="gpt-5.4", cost={"usd": 0.25, "tokens": {"input": 1000, "output": 200}})
    assert cost.run_usd(made(paid)) == cost.run_usd(made(paid, table=other)) == (0.25, "paid")


def test_stages_are_summed_only_when_each_has_dollars():
    stages = [{"role": "a", "cost": {"usd": 0.1}}, {"role": "b", "cost": {"usd": 0.2}}]
    row = {k: v for k, v in ours(stages=stages).items() if k != "cost"}
    assert cost.run_usd(made(row))[0] == pytest.approx(0.3)
    stages[1] = {"role": "b", "cost": {"usd": None}}
    assert cost.run_usd(made({**row, "stages": stages})) == (None, None)


# An attached document.


def attached(ident="run_a"):
    doc = copy.deepcopy(made(ours(id=ident, outcome={"score": 0.4})))
    doc["run"]["id"] = ident
    return doc


def test_a_line_with_a_document():
    doc = attached()
    row = ours(id="run_a", document={"sha256": "a" * 64}, cost={"usd": 0.0000004})
    got = good(made(row, [a_score("s-1", "run_a")], document=doc))
    assert got["run"]["id"] == "run_a" and cost.run_usd(got) == (0.0000004, "paid")
    assert "s-1" in [s["id"] for s in got["run"]["signals"]] and doc == attached(), "what was given is not changed"


def again(doc, table=TABLE, ident="run_a", **row):
    """A document as it is after it was attached and folded in."""
    doc = copy.deepcopy(doc)
    doc["run"]["id"] = ident
    line = plain(id=ident, document={"sha256": "a" * 64}, **row)
    return good(made(line, document=doc, table=table))


def plain(**row):
    return {k: v for k, v in ours(**row).items() if k != "cost" or "cost" in row}


@pytest.mark.parametrize("usd", [0.0000004, 0, 0.1 + 0.2, 123456.789012345])
def test_a_document_keeps_the_dollars_that_were_paid(usd, tmp_path):
    other = prices.load(testing.dearer(tmp_path))
    for row in (ours(cost={"usd": usd}), a_row("r-1", cost={"usd": usd})):
        assert cost.run_usd(again(made(row))) == cost.run_usd(again(made(row), other)) == (usd, "paid")
    assert cost.run_usd(again(made(plain()))) == (None, None)


def test_a_document_keeps_the_word_that_dollars_were_worked_out(tmp_path):
    other = prices.load(testing.dearer(tmp_path))
    doc = made(ours(model="gpt-5.4", cost={"tokens": {"input": 1000, "output": 200}}))
    usd, source = cost.run_usd(doc)
    assert source == "worked_out" and cost.run_usd(again(doc)) == (usd, "worked_out")
    dear = again(doc, other)
    assert cost.run_usd(dear) == (pytest.approx(3 * usd), "worked_out")
    assert dear["run"]["ext"][cost.COST_KEY]["prices"] == prices.digest(other)
    unknown = copy.deepcopy(doc)
    for attempt in unknown["attempts"]:
        attempt["model"] = {"raw": "no-such-model"}
    kept = again(unknown, other)
    assert cost.run_usd(kept) == (usd, "worked_out")
    assert kept["run"]["ext"][cost.COST_KEY]["prices"] == prices.digest(TABLE), "the table it was worked out with"


def test_dollars_that_were_not_known_are_worked_out_when_the_model_has_a_price(tmp_path):
    path = tmp_path / "none.toml"
    path.write_text('as_of = "2026-01-01"\n', "utf-8")
    nothing = prices.load(path)
    row = plain(model="gpt-5.4", cost={"tokens": {"input": 1000, "output": 200}})
    doc = made(row, table=nothing)
    assert cost.run_usd(doc) == (None, None) == cost.run_usd(again(doc, nothing))
    assert cost.run_usd(again(doc)) == cost.run_usd(made(row)) == (pytest.approx(0.0055), "worked_out")
    some = {"tokens": {"input": 1000, "output": 200}, "complete": False}
    part = made(plain(model="gpt-5.4", cost=some), table=nothing)
    assert cost.run_usd(again(part)) == (None, None), "some of its tokens are not all of them"
    stages = [{"role": "a", "model": "gpt-5.4", "cost": {"tokens": {"input": 1000, "output": 200}}}, {"role": "b"}]
    for last, usd in (({"usd": 0.5}, 0.5055), ({"usd": None}, None)):
        stages[1] = {"role": "b", "cost": last}
        found = cost.run_usd(again(made(plain(stages=stages), table=nothing)))[0]
        assert found == (None if usd is None else pytest.approx(usd))


def test_a_document_of_another_program(tmp_path):
    other = prices.load(testing.dearer(tmp_path))
    worked = to_ocp(a_row("r-1", model="gpt-5.4", cost={"tokens": {"input": 1000, "output": 200}}),
                    observed_default=testing.AT, prices=TABLE)
    usd = cost.run_usd(made(ours(model="gpt-5.4", cost={"tokens": {"input": 1000, "output": 200}})))[0]
    assert cost.run_usd(again(worked)) == (pytest.approx(usd), "worked_out")
    assert cost.run_usd(again(worked, other)) == (pytest.approx(3 * usd), "worked_out")
    paid = to_ocp(a_row("r-1", cost={"usd": 0.25}), observed_default=testing.AT, prices=TABLE)
    assert cost.run_usd(again(paid)) == cost.run_usd(again(paid, other)) == (0.25, "paid")
    settled = copy.deepcopy(paid)
    settled["attempts"][0]["cost"]["tariff"] = {"id": "t", "date": "2026-01-01", "source": "x"}
    assert cost.run_usd(again(settled)) == (0.25, "worked_out")
    for held in ({"usd": -1, "source": "paid"}, {"usd": 1, "source": "guess"}, 3, {}):
        odd = copy.deepcopy(paid)
        odd["run"].setdefault("ext", {})[cost.COST_KEY] = held
        assert cost.run_usd(again(odd)) == (0.25, "paid"), held


def test_the_judges_scores_of_a_document_are_read():
    from loopmath.app import build
    from loopmath.contracts import pipeline

    app = build()
    testing.define(app, testing.a_truth(), builders.Plan())
    score = {"score": 0.8, "judge": "j1", "scale": "fraction"}
    given = (ours(id="r-1", outcome=score), a_row("r-2", outcome={**score, "name": "quality"}))
    for i, held in enumerate(given):
        doc, ident = copy.deepcopy(made(held)), f"run_{i}"
        doc["run"]["id"] = ident
        sha = app.log.attach(json.dumps(doc).encode())
        line = a_row(ident, experiment="exp-1", arm="new", pair=f"t1#{i + 1}", document={"sha256": sha})
        assert app.log.append([line]).ok
        seen = pipeline.look(app, "exp-1")
        assert ident in seen.state.scored and not seen.state.waiting()
        assert seen.scores.quality[ident][0] == 0.8
    late = a_score("s-9", "run_0", value=0.2, at="2026-12-01T00:00:00+00:00")
    assert app.log.append([late]).ok
    assert pipeline.look(app, "exp-1").scores.quality["run_0"][0] == 0.2, "a newer reading of the judge is used"


def with_a_score(ident="s-original", judge="j1", value=0.8):
    """A run's document as another program wrote it, with one judge's score."""
    doc = to_ocp(a_row("r-1", outcome={"score": value, "judge": judge, "scale": "fraction", "name": "quality"}),
                 observed_default=testing.AT, prices=TABLE)
    doc["run"]["id"] = "r-1"
    doc["run"]["signals"][0]["id"] = ident
    return doc


def test_an_attached_judge_signal_cannot_claim_a_direct_outcome():
    from loopmath.app import build
    from loopmath.contracts import pipeline

    app = build()
    testing.define(app, testing.a_truth(), builders.Plan())
    doc = with_a_score(value=1)
    signal = doc["run"]["signals"][0]
    signal.setdefault("ext", {})[rd.READING_KEY] = {"run": "r-1", "origin": "direct_outcome"}
    sha = app.log.attach(json.dumps(doc).encode())
    row = a_row("r-1", experiment="exp-1", arm="new", pair="t1#1", document={"sha256": sha})
    assert app.log.append([row]).ok
    look = pipeline.look(app, "exp-1")
    assert [r["origin"] for r in look.state.used] == ["judge"]
    assert look.scores.quality["r-1"][1] > 0


@pytest.mark.parametrize("more, says", [
    ({}, None), ({"judge": "j2"}, "another run, judge or name"), ({"name": "speed"}, "another run, judge or name"),
    ({"at": "2026-11-01T00:00:00+00:00"}, "not an earlier one"),
    ({"replaces": "s-none"}, "there is no earlier reading"),
])
def test_a_score_in_a_document_is_corrected_by_its_id(more, says):
    from loopmath.app import build
    from loopmath.contracts import pipeline

    line = {**a_score("s-2", "r-1", value=0.2, replaces="s-original", at="2026-12-01T00:00:00+00:00"), **more}
    for score_first in (False, True):
        app = build()
        testing.define(app, testing.a_truth(), builders.Plan())
        sha = app.log.attach(json.dumps(with_a_score()).encode())
        row = a_row("r-1", experiment="exp-1", arm="new", pair="t1#1", document={"sha256": sha})
        reports = [app.log.append([x]) for x in ([line, row] if score_first else [row, line])]
        assert reports[0].ok and reports[1].ok is (score_first or says is None)
        seen = pipeline.look(app, "exp-1")
        assert seen.scores.quality["r-1"][0] == (0.2 if says is None else 0.8)
        if says is None:
            assert [(s["id"], s["why"]) for s in seen.state.skipped] == [("s-original", rd.REPLACED)]
        else:
            named = " ".join([*(i.reason or "" for i in reports[1].items), *(w["text"] for w in seen.state.warnings)])
            assert says in named


@pytest.mark.parametrize("change", [
    lambda d: d.pop("ocp"), lambda d: d["run"].update(signals=1), lambda d: d["run"].update(signals=True),
    lambda d: d["run"]["signals"][0].update(id=[]), lambda d: d["run"]["signals"][0].pop("id"),
    lambda d: d["run"]["signals"][0].pop("name"), lambda d: d["run"]["signals"][0].update(value="x"),
    lambda d: d["run"]["signals"][0].update(ext={rd.READING_KEY: {"run": "r-1", "cost": {"usd": ["a"]}}}),
    lambda d: d["run"]["signals"][0].update(ext={rd.READING_KEY: {"run": "r-1", "cost": {"usd": 10 ** 400}}}),
    lambda d: d["run"]["signals"][0].update(ext={rd.READING_KEY: {"run": "r-1", "cost": {"minutes": 1e308}}}),
    lambda d: d["run"]["signals"][0].update(ext={rd.READING_KEY: {"run": "r-1", "sd": "x"}}),
    lambda d: d["run"]["signals"][0].update(ext={rd.READING_KEY: 3}),
])
def test_a_document_that_cannot_be_read_is_refused_with_its_line(change, tmp_path):
    """The check at append and the check at read are one, so what is written can be read by every step."""
    doc = with_a_score()
    change(doc)
    data = json.dumps(doc).encode()
    row = a_row("r-1", experiment="exp-1", arm="new", pair="t1#1", document={"sha256": sha256(data)})
    log = fakes.FakeLog()
    log.attach(data)
    report = log.append([row, a_row("r-2"), a_score("s-2", "r-1", replaces="s-original")])
    assert [i.status for i in report.items] == ["refused", "written", "written"]
    assert report.items[0].reason.startswith("document: ")
    by_hand = fakes.FakeLog()
    by_hand.attach(data)
    by_hand.files["theirs.jsonl"] = lines.to_bytes(row) + lines.to_bytes(a_row("r-2"))
    assert [lines.line_id(x) for x in by_hand.read()] == ["r-2"]
    assert list(fold.fold(by_hand.snapshot(), by_hand.attached, TABLE).documents) == ["r-2"]


@pytest.mark.parametrize("ident", ["s-original", "s" * 200])
def test_two_scores_of_one_id_in_a_document_are_two_readings(ident):
    from loopmath.app import build
    from loopmath.contracts import pipeline

    first = with_a_score(ident)["run"]["signals"][0]
    newer = {**first, "value": 0.2, "observed_at": "2026-12-01T00:00:00+00:00"}
    other = {**first, "source": {**first["source"], "ref": "j2"}, "value": 0.4}
    for signals in ([first, newer, other], [newer, other, first], [other, first, newer]):
        doc = with_a_score()
        doc["run"]["signals"] = signals
        app = build()
        testing.define(app, testing.a_truth(), builders.Plan())
        sha = app.log.attach(json.dumps(doc).encode())
        assert app.log.append([a_row("r-1", experiment="exp-1", arm="new", pair="t1#1", document={"sha256": sha})]).ok
        seen = pipeline.look(app, "exp-1")
        held = app.store.run("r-1")
        assert len({s["id"] for s in good(held)["run"]["signals"]}) == 3
        assert seen.scores.quality["r-1"][0] == 0.2
        assert sorted(s["why"] for s in seen.state.skipped) == sorted([rd.REPEAT, rd.JUDGE])
        at = signals.index(newer)
        target = held["run"]["signals"][at]["id"]
        assert target.startswith(ident[:190]) and len(target) <= 200
        late = a_score("s-9", "r-1", value=0.6, replaces=target, at="2026-12-02T00:00:00+00:00")
        assert app.log.append([late]).ok
        seen = pipeline.look(app, "exp-1")
        assert seen.scores.quality["r-1"][0] == 0.6
        assert (target, rd.REPLACED) in [(s["id"], s["why"]) for s in seen.state.skipped]


def test_what_a_signal_keeps_of_a_reading_does_not_change_what_it_is():
    doc = with_a_score()
    signal = doc["run"]["signals"][0]
    signal["ext"] = {rd.READING_KEY: {"run": "r-0", "id": "s-other", "judge": "j9", "value": 0.1, "name": "speed",
                                      "colour": "blue"}, rd.JUDGE_KEY: {"range": ["a", None]}}
    found = rd.from_signal(signal, "r-1")
    assert [found[m] for m in ("id", "run", "judge", "name", "value")] == ["s-original", "r-1", "j1", "quality", 0.8]
    assert found["colour"] == "blue" and "range" not in found
    long = a_score("s" * 300)
    assert rd.from_signal(rd.to_signal(rd.from_line(long))) == rd.from_line(long)


def test_a_score_line_does_not_take_the_id_of_a_score_in_the_document():
    from loopmath.app import build
    from loopmath.contracts import pipeline

    for order in (0, 1):
        app = build()
        testing.define(app, testing.a_truth(), builders.Plan())
        sha = app.log.attach(json.dumps(with_a_score("s-9")).encode())
        row = a_row("r-1", experiment="exp-1", arm="new", pair="t1#1", document={"sha256": sha})
        other = a_score("s-9", "r-1", judge="j2", value=0.1)
        for line in ((row, other), (other, row))[order]:
            app.log.append([line])
        assert pipeline.look(app, "exp-1").scores.quality["r-1"][0] == 0.8
        assert [lines.line_id(x) for x in app.log.read(["run"])] == ["r-1"]
        again_ = a_score("s-9", "r-1", value=0.8)
        assert app.log.append([again_]).ok is (order == 0), "the same reading, written as a line, is one reading"
        assert pipeline.look(app, "exp-1").scores.quality["r-1"][0] == 0.8


def test_the_line_says_how_a_run_was_chosen_and_not_its_document():
    doc = made(ours(chosen={"by": "draw", "p": 0.5, "predicted": 0.6}, replaces="r-0"),
               asked={"used": True, "counts": ["own"]})
    ext_ = again(doc)["run"]["ext"]
    assert "dev.loopmath.chosen" not in ext_ and "dev.loopmath.asked" not in ext_
    assert ext_["dev.loopmath.log"]["run"] == "run_a" and "replaces" not in ext_["dev.loopmath.log"]


@pytest.mark.parametrize("change, says", [
    (lambda d: d["run"].update(id="run_b"), "another id"), (lambda d: d.pop("run"), "document|id"),
    (lambda d: d.update(ocp="9.9"), "document"),
])
def test_a_document_that_does_not_fit(change, says):
    doc = attached()
    change(doc)
    with pytest.raises(ValueError, match=says):
        made(ours(id="run_a", document={"sha256": "a" * 64}), document=doc)
    with pytest.raises(ValueError, match="is not there"):
        made(ours(id="run_a", document={"sha256": "a" * 64}))


def test_a_run_that_cannot_be_a_document_is_named_and_the_rest_goes_on(monkeypatch):
    def refuses(row, **more):
        if row.get("id") == "r-2":
            raise ValueError("no such harness")
        return to_ocp(row, **more)

    monkeypatch.setattr(project, "to_ocp", refuses)
    log = fakes.FakeLog()
    assert log.append([a_row("r-1"), a_row("r-2"), a_row("r-3")]).ok
    found = fold.fold(log.snapshot(), log.attached, TABLE)
    assert list(found.documents) == ["r-1", "r-3"]
    assert [(w["code"], w["run"]) for w in found.report] == [("not_projected", "r-2")]


# Every document of a drawn log.


def test_every_document_of_a_drawn_log_passes_both_checks():
    for more in ({}, {"form": "outcome"}, {"form": "accepted", "goal": {"kind": "cost_per_accepted", "accept_at": 1}},
                 {"range": (1, 5), "better": "lower"}):
        truth = testing.a_truth(late=0.3, failed=0.1, no_usd=0.2)
        docs = builders.to_documents(builders.build_log(truth, builders.Plan(blocks=2, **more), 3))
        assert len(docs) > 8
        for doc in docs:
            good(doc)


def test_a_misspelled_key_is_named():
    doc = made(ours())
    doc["run"]["ext"]["dev.loopmath.chosn"] = {}
    found = ext.check_ext(doc)
    assert [w["code"] for w in found] == ["unknown_ext_key"] and "dev.loopmath.chosen" in found[0]["text"]
    doc = made(ours())
    doc["run"]["ext"]["dev.loopmath.cost"] = {"usd": "1"}
    assert {w["code"] for w in ext.check_ext(doc)} == {"bad_ext_value"}
    doc["run"]["ext"] = {"com.example.x": 1, "dev.loopmath.adapter.x": 1}
    assert ext.check_ext(doc) == []


def test_a_key_in_the_wrong_place_is_named():
    doc = made(ours())
    doc["ext"] = {"dev.loopmath.chosen": {"by": "plan"}}
    assert ext.check_ext(doc), "the key belongs on the run"


def test_the_id_of_the_line_finds_the_run_though_the_document_has_another():
    log, store = fakes.FakeLog(), fakes.FakeStore()
    log.append([a_row("r-1"), a_score("s-1", "r-1")])
    store.refresh(log, TABLE)
    doc = store.run("r-1")
    assert doc["run"]["id"] != "r-1" and doc["run"]["ext"]["dev.loopmath.log"]["lines"] == ["r-1", "s-1"]
    assert lines.line_id(a_row("r-1")) == "r-1"


def test_an_attached_score_reserves_its_setup_with_its_id():
    from loopmath.app import build
    from loopmath.contracts import pipeline

    app = build()
    testing.define(app, testing.a_truth(), builders.Plan())
    doc = with_a_score()
    original = {"model": "A", "options": [True]}
    doc["run"]["signals"][0]["ext"] = {rd.READING_KEY: {"run": "r-1", "setup": original}}
    sha = app.log.attach(json.dumps(doc).encode())
    assert app.log.append([a_row("r-1", experiment="exp-1", arm="old", document={"sha256": sha})]).ok
    score = a_score("s-original", "r-1", value=0.8)
    for changed in ({"setup": {**original, "model": "B"}}, {}, {"setup": {}},
                    {"setup": {**original, "options": [1]}}):
        item, = app.log.append([{**score, **changed}]).items
        assert item.status == "refused" and "different content" in item.reason
        assert not app.log.read(["score"])
        pipeline.refresh(app)
        signal, = app.store.run("r-1")["run"]["signals"]
        assert signal["ext"][rd.READING_KEY]["setup"] == original
    assert app.log.append([{**score, "setup": original}]).count("written") == 1
    pipeline.refresh(app)
    signal, = app.store.run("r-1")["run"]["signals"]
    assert signal["ext"][rd.READING_KEY]["setup"] == original
