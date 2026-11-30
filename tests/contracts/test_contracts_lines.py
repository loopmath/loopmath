"""One line, appending, reading and linking."""

import itertools
import json
import random

import pytest

from loopmath.contracts import answers, builders, fakes, lines, testing
from loopmath.contracts.canon import canonical, sha256
from loopmath.contracts.testing import a_row, a_score

NONE = lambda sha: None  # noqa: E731  no attached file is there
AS_OF = {"log": "sha256:1", "prices": "2", "software": "3"}


def decision(**more):
    return {"schema": "loopmath.log/0.1", "kind": "decision", "id": "d-1", "experiment": "exp-1", "did": "overrule",
            "target": "d-0", "by": "ana", "at": testing.AT, "as_of": AS_OF, **more}


def setup(event="candidate", **more):
    held = {"candidate": {"candidate": {"name": "newer"}}, "define": {"document": {"sha256": "a" * 64}, "as_of": AS_OF},
            "prior": {"statement": {"about": "quality", "candidate": "new", "value": 0.5, "sd": 0.1}},
            "prior_import": {"document": {"sha256": "a" * 64}}, "prior_remove": {"target": "e-0"},
            "study": {"study": "s-1", "document": {"sha256": "a" * 64}}}[event]
    return {"schema": "loopmath.log/0.1", "kind": "experiment", "event": event, "experiment": "exp-1", "id": "e-1",
            "at": testing.AT, **held, **more}


def mem(app_log=None, *given):
    log = app_log or fakes.FakeLog()
    report = log.append(list(given))
    assert report.ok, report.to_dict()
    return log


def defined():
    log = fakes.FakeLog()
    line, data = builders.define_line(testing.an_input())
    log.attach(data)
    return mem(log, line)


# One line.


def test_a_run_with_the_members_it_needs():
    assert lines.check_line(a_row()) == []
    assert lines.check_line(a_row(experiment="exp-1", arm="new")) == []
    assert lines.check_line({"schema": "loopmath.harness-runs/0.1", "task_id": "t", "colour": "blue"}) == []


@pytest.mark.parametrize("more, says", [
    ({"arm": None}, "arm"), ({"arm": ""}, "arm"), ({"arm": "a\nb"}, "arm"), ({"chosen": {"by": "luck"}}, "chosen.by"),
    ({"chosen": 3}, "chosen"), ({"chosen": {"by": "draw", "p": 0}}, "chosen.p"),
    ({"chosen": {"by": "draw", "p": True}}, "chosen.p"), ({"chosen": {"by": "plan", "predicted": "x"}}, "predicted"),
    ({"document": "x"}, "document"), ({"document": {"sha256": "A" * 64}}, "document"), ({"replaces": "r-1"}, "replaces"),
    ({"replaces": 3}, "replaces"), ({"task_id": ""}, "task_id"), ({"cost": {"usd": -1}}, "cost"),
    ({"cost": {"usd": 1, "complete": False}}, "complete"), ({"started_at": "2026-13-01T00:00:00Z"}, "started_at"),
    ({"flow": {"id": "f", "version": 1}, "stages": [{"role": "x"}]}, "flow"), ({"experiment": "a/b"}, "experiment"),
])
def test_a_run_of_an_experiment_that_is_refused(more, says):
    found = lines.check_line(a_row(**{"experiment": "exp-1", "arm": "new", **more}))
    assert found and says in " ".join(found), found


def test_a_run_of_no_experiment_gets_the_check_of_today_and_no_other():
    for more in ({"chosen": 3}, {"document": "x"}, {"replaces": "r-1"}, {"chosen": {"by": "luck"}}):
        assert lines.check_line(a_row(**more)) == []


@pytest.mark.parametrize("more, says", [
    ({"id": ""}, "id"), ({"id": None}, "id"), ({"run": None}, "run"), ({"judge": 3}, "judge"), ({"name": ""}, "name"),
    ({"value": "0.5"}, "value"), ({"value": True}, "value"), ({"value": 1.5}, "value"), ({"scale": None}, "scale"),
    ({"scale": "log"}, "scale"), ({"scale": "linear"}, "range"), ({"scale": "linear", "range": [1, 1]}, "range"),
    ({"scale": "linear", "range": [5, 1]}, "range"), ({"scale": "linear", "range": [0, 0.4]}, "value"),
    ({"scale": "fraction", "range": [0, 10]}, "range"), ({"better": "more"}, "better"), ({"by": "robot"}, "by"),
    ({"sd": -0.1}, "sd"), ({"sd": "x"}, "sd"), ({"cost": 3}, "cost"), ({"cost": {"usd": -1}}, "cost.usd"),
    ({"cost": {"minutes": "x"}}, "cost.minutes"), ({"replaces": "s-1"}, "replaces"), ({"raw": "x"}, "raw"),
    ({"at": "2026-11-02"}, "at"), ({"at": "2026-11-02T00:00:00"}, "at"), ({"at": None}, "at"), ({"ext": []}, "ext"),
    ({"criterion": ""}, "criterion"), ({"study": 3}, "study"),
    ({"setup": []}, "setup"), ({"setup": None}, "setup"),
])
def test_a_score_that_is_refused(more, says):
    found = lines.check_line(a_score(**more))
    assert found and says in " ".join(found), found


def test_a_score_must_have_a_value_that_may_be_null():
    assert lines.check_line(a_score(value=None)) == []
    assert "value" in " ".join(lines.check_line({k: v for k, v in a_score().items() if k != "value"}))
    assert lines.check_line(a_score(scale="linear", range=[1, 5], value=3, better="lower", call="2", sd=0,
                                    criterion="tone", cost={"usd": 0, "minutes": 2})) == []


@pytest.mark.parametrize("line, says", [
    (decision(did="sell"), "did"), (decision(experiment=None), "experiment"), (decision(by=None), "by"),
    (decision(as_of=None), "as_of"), (decision(as_of={"log": "x"}), "as_of"), (decision(target=None), "target"),
    (decision(did="adopt"), "candidate"), (decision(did="adopt", candidate="new"), "answer"),
    (decision(did="keep"), "answer"), (decision(did="take"), "runs"),
    (decision(did="keep", answer={"id": "ans_1"}), "answer"),
    (setup(event="candidate", candidate={}), "name"), (setup(candidate={"name": "x", "base": True}), "base"),
    (setup(candidate={"name": "x", "prts": {}}), "prts"), (setup(experiment=None), "experiment"),
    (setup(event="define", as_of=None), "as_of"), (setup(event="define", document=None), "document"),
    (setup(event="prior", statement={"about": "speed", "value": 1, "sd": 1, "candidate": "x"}), "about"),
    (setup(event="prior", statement={"about": "cost", "value": 1, "sd": 0, "candidate": "x"}), "sd"),
    (setup(event="prior", statement={"about": "cost", "value": 1, "sd": 1}), "candidate"),
    (setup(event="prior_remove", target=None), "target"), (setup(event="study", study=None), "study"),
])
def test_another_line_that_is_refused(line, says):
    found = lines.check_line(line)
    assert found and says in " ".join(found), found


def test_the_events_and_a_pick():
    for event in lines.EVENTS:
        assert lines.check_line(setup(event)) == []
    assert lines.check_line(setup("prior_import", experiment=None)) == []
    assert lines.check_line(decision(did="pick", experiment=None, target=None, answer=None)) == []


def test_what_is_no_line():
    for value in (None, 3, "x", [], {}, {"schema": "other/1"}, {"schema": "loopmath.log/0.1", "kind": "run"},
                  a_score(value=float("nan")), a_score(judge="\ud800")):
        assert lines.check_line(value)


# Appending.


def test_what_an_append_says_about_each_line():
    log = defined()
    given = [a_row("r-1", experiment="exp-1", arm="old", chosen={"by": "plan"}), a_row("r-2", experiment="exp-1", arm="new"),
             a_row("r-3", experiment="exp-1", arm="stray"), a_row("r-4", experiment="exp-1", arm="old", task_id="t9"),
             a_score("s-1", "r-1"), a_score("s-2", "r-9"), a_row("r-5", experiment="exp-9", arm="x"),
             a_score("s-3", "r-1", colour="blue")]
    report = log.append(given)
    assert report.ok and report.count("written") == len(given)
    notes = {i.id: " ".join(i.notes) for i in report.items}
    assert notes["r-1"] == notes["s-1"] == ""
    assert "not asked for" in notes["r-2"] and "'stray' is not in experiment" in notes["r-3"]
    assert "'t9' is not in experiment" in notes["r-4"]
    assert "waiting for run 'r-9'" in notes["s-2"] and "waiting for experiment 'exp-9'" in notes["r-5"]
    assert report.to_dict()["unknown_members"] == 1


def test_two_lines_of_one_append():
    log = fakes.FakeLog()
    report = log.append([a_row("r-1"), a_row("r-1"), a_row("r-1", arm="x"), "text", 3, None])
    assert [i.status for i in report.items] == ["written", "unchanged", "refused", "refused", "refused", "refused"]
    assert len(log.read()) == 1


def test_an_id_names_one_line_whatever_its_kind():
    run, score = a_row("x", ended_at="2026-11-03T00:00:00+00:00"), a_score("x", "x")
    for given in ([run, score], [score, run]):
        report = fakes.FakeLog().append(given)
        assert [i.status for i in report.items] == ["written", "refused"] and "is the id of a" in report.items[1].reason
    for order in ([run, score], [score, run]):
        log = fakes.FakeLog()
        log.files["a.jsonl"] = b"".join(map(lines.to_bytes, order))
        assert log.read() == [score], "the earlier holds, in any order"
        assert [w["code"] for w in log.diagnostics()] == ["duplicate_id"]


def test_several_judges_on_a_row():
    """A row of an experiment may hold its scores by judge alone."""
    log = defined()
    held = {"judges": [{"id": "j1", "score": 0.8, "observed_at": testing.AT}]}
    row = a_row("r-1", experiment="exp-1", arm="new", outcome=held)
    assert lines.check_line(row) == [] and log.append([row]).ok
    for bad, says in (({"judges": []}, "non-empty list"), ({"judges": [{"id": "j1"}]}, "score"),
                      ({"judges": [{"id": "", "score": 1}]}, "judge id"), ({"judges": [3]}, "an object"),
                      ({"judges": [{"id": "j1", "score": 1, "observed_at": "now"}]}, "observed_at"),
                      ({}, "exactly one")):
        assert says in " ".join(lines.check_line({**row, "outcome": bad})), bad
    both = {**held, "score": 0.7, "judge": "j2"}
    assert lines.check_line({**row, "outcome": both}) == []
    assert lines.check_line({k: v for k, v in row.items() if k != "experiment"}), "a row of no experiment is as it was"


def test_a_score_on_another_scale_is_kept_and_says_so():
    log = mem(defined(), a_row("r-1", experiment="exp-1", arm="new"))
    report = log.append([a_score("s-1", "r-1", scale="linear", range=[1, 5], value=3), a_score("s-2", "r-1"),
                         a_score("s-3", "r-1", better="lower"), a_score("s-4", "r-1", name="speed")])
    assert report.ok
    assert [bool(i.notes) for i in report.items] == [True, False, True, False]
    assert "scale" in report.items[0].notes[0] and "direction" in report.items[2].notes[0]


def test_the_id_of_a_row_that_states_none():
    from loopmath.harness_runs import rows

    row = {"schema": rows.SCHEMA, "task_id": "t1", "tool": {"name": "t", "run_id": "7"}, "experiment": "e", "arm": "a"}
    assert lines.line_id(row) == rows.row_id(row) == "t:e:7"
    assert lines.line_id({**row, "id": "r-1"}) == "r-1"


def test_a_torn_rest_is_closed_off_before_the_next_line():
    log = fakes.FakeLog()
    log.append([a_row("r-1")])
    name = f"{log.writer}.jsonl"
    log.files[name] += b'{"schema": "loopma'
    assert log.append([a_row("r-2")]).ok and log.append([a_row("r-3")]).ok
    assert [lines.line_id(x) for x in log.read()] == ["r-1", "r-2", "r-3"]


def test_a_last_line_with_no_newline_is_a_line():
    log = fakes.FakeLog()
    log.files["a.jsonl"] = json.dumps(a_row("r-1")).encode()
    assert len(log.read()) == 1 and not log.diagnostics()


def test_lines_end_at_a_newline_alone():
    line = a_row("r-1", note="a b\u0085c")
    log = fakes.FakeLog()
    log.files["a.jsonl"] = json.dumps(line, ensure_ascii=False).encode() + b"\n\n  \n"
    assert log.read() == [line] and not log.diagnostics()


def test_bytes_that_are_not_text():
    log = fakes.FakeLog()
    log.files["a.jsonl"] = b"\xff\xfe\n" + lines.to_bytes(a_row("r-1")) + b'{"id": 1, "id": 2}\n{"a": NaN}\n'
    assert len(log.read()) == 1 and [w["code"] for w in log.diagnostics()] == ["line_refused"] * 3


def nested(levels, inside=1):
    for _ in range(levels):
        inside = [inside]
    return inside


def test_a_line_may_be_nested_100_deep_and_no_deeper():
    """The row is one level and `ext` is one more. The same line is good or refused on every version of Python."""
    good, deep = a_row("r-1", ext={"x": nested(98)}), a_row("r-2", ext={"x": nested(99)})
    assert not lines.check_line(good) and lines.check_line(deep) == ["line: nested deeper than 100"]
    log = fakes.FakeLog()
    report = log.append([good, deep])
    assert [i.status for i in report.items] == ["written", "refused"]
    log.files["b.jsonl"] = json.dumps(deep).encode() + b"\n" + lines.to_bytes(a_row("r-3"))
    assert [lines.line_id(x) for x in log.read()] == ["r-1", "r-3"]
    refused, = log.diagnostics()
    assert refused["code"] == "line_refused" and "nested deeper than 100" in refused["text"]


@pytest.mark.parametrize("levels", [5_000, 400_000])
def test_a_line_nested_deeper_than_python_can_read_is_one_refused_line(levels):
    """Wherever it stands: among the lines, or as the last text of a file with no newline, where it is no torn rest."""
    text = b'{"x": ' + b"[" * levels + b"]" * levels + b"}"
    assert lines.check_line(nested(levels, {})) == ["line: a JSON object"]
    for files in ({"a.jsonl": text + b"\n" + lines.to_bytes(a_row("r-1"))},
                  {"a.jsonl": lines.to_bytes(a_row("r-1")) + text}):
        log = fakes.FakeLog()
        log.files.update(files)
        assert [lines.line_id(x) for x in log.read()] == ["r-1"]
        assert [w["code"] for w in log.diagnostics()] == ["line_refused"]
    assert lines.split(text) == ([(1, text.decode())], b"")
    assert lines.check_line({**a_row("r-1"), "ext": {"x": nested(levels)}}) == ["line: nested deeper than 100"]


def test_a_document_nested_too_deep_is_not_read():
    row = a_row("r-1", experiment="exp-1", arm="new")
    for levels in (150, 400_000):
        found = lines.check_attached(row, b"[" * levels + b"]" * levels)
        assert found == ["document: not JSON: nested deeper than 100"]


# Linking.


def test_a_line_links_in_any_order():
    log = defined()
    given = [a_row("r-1", experiment="exp-1", arm="old", status="failed", pair="t1#1", ended_at=testing.AT),
             a_row("r-2", experiment="exp-1", arm="old", pair="t1#1", replaces="r-1"),
             a_score("s-1", "r-2"), a_score("s-2", "r-2", replaces="s-1", at="2026-11-03T00:00:00+00:00"),
             a_score("s-3", "r-9"), setup(id="e-5"), decision(id="d-9")]
    every = log.read() + given
    want = None
    rng = random.Random(0)
    for _ in range(20):
        rng.shuffle(every)
        got = lines.resolve(every, log.attached)
        shown = (sorted(got.runs), {k: [x["id"] for x in v] for k, v in got.scores.items()}, got.replaced,
                 sorted(got.waiting), got.refused, [x["id"] for x in got.setup], got.experiments["exp-1"].names)
        want = want or shown
        assert shown == want
    assert want[2] == {"r-1": "r-2"} and want[1] == {"r-2": ["s-1", "s-2"]}
    assert want[3] == [("decision", "d-9"), ("score", "s-3")] and want[6] == ("old", "new", "newer")


@pytest.mark.parametrize("more, says", [
    ({"task_id": "t2"}, "another key"), ({"arm": "new"}, "another key"), ({"pair": "t1#2"}, "another key"),
])
def test_a_run_replaces_one_of_its_own_key(more, says):
    log = defined()
    mem(log, a_row("r-1", experiment="exp-1", arm="old", status="failed", pair="t1#1"))
    report = log.append([{**a_row("r-2", experiment="exp-1", arm="old", pair="t1#1", replaces="r-1"), **more}])
    assert not report.ok and says in report.items[0].reason


def test_a_run_that_did_not_fail_is_not_replaced():
    from loopmath.contracts import pipeline

    key = {"experiment": "exp-1", "arm": "old", "pair": "t1#1"}
    good = a_row("r-1", **key, ended_at="2026-11-02T00:00:00+00:00")
    other = a_row("r-2", **key, ended_at="2026-11-03T00:00:00+00:00", replaces="r-1")
    scores = [a_score("s-1", "r-1", value=0.9), a_score("s-2", "r-2", value=0.1)]
    for order in itertools.permutations([good, other, *scores]):
        app = on_fakes()
        for line in order:
            assert app.log.append([line]).ok
        seen = pipeline.look(app, "exp-1")
        assert {r: (c.used, c.counts[0]) for r, c in seen.state.counted.items()} == {
            "r-1": (True, "own"), "r-2": (True, "extra")}
        assert seen.state.scored == {"r-1", "r-2"} and seen.engine.support("old")["own_runs"] == 1
        assert [w["text"] for w in seen.state.warnings if w["code"] == "replaces_not_failed"] == [
            "run r-2 says that it replaces run r-1, which did not fail; it replaces none"]
        assert "replaces" not in app.store.run("r-2")["run"]["ext"]["dev.loopmath.log"]
    assert lines.resolve(app.log.read()).replaced == {}


def test_two_runs_that_replace_each_other():
    log = defined()
    rows = [a_row("r-1", experiment="exp-1", arm="old", pair="t1#1", status="failed", replaces="r-2"),
            a_row("r-2", experiment="exp-1", arm="old", pair="t1#1", status="failed", replaces="r-1")]
    assert lines.resolve(log.read() + rows).refused.keys() == {("run", "r-1"), ("run", "r-2")}
    done = [{**r, "status": "done"} for r in rows]
    got = lines.resolve(log.read() + done)
    assert not got.refused and not got.replaced and got.not_failed == {"r-1": "r-2", "r-2": "r-1"}
    one = lines.resolve([*log.read(), rows[0], done[1]])
    assert not one.refused and one.replaced == {"r-1": "r-2"} and one.not_failed == {"r-1": "r-2"}
    waits = a_row("r-3", experiment="exp-1", arm="old", pair="t1#1", replaces="r-0")
    got = lines.resolve([*log.read(), waits])
    assert "r-3" in got.runs and ("run", "r-3") in got.waiting


@pytest.mark.parametrize("more, says", [
    ({"run": "r-2"}, "another run, judge or name"), ({"judge": "j2"}, "another run, judge or name"),
    ({"name": "speed"}, "another run, judge or name"), ({"replaces": "s-0"}, "there is no earlier reading 's-0'"),
    ({"at": "2026-11-01T00:00:00+00:00"}, "not an earlier one"),
])
def test_a_correction_names_an_earlier_reading_of_the_same(more, says):
    log = mem(None, a_row("r-1"), a_row("r-2"), a_score("s-1", "r-1"))
    line = {**a_score("s-2", "r-1", replaces="s-1", at="2026-11-03T00:00:00+00:00"), **more}
    report = log.append([line])
    assert not report.ok and says in report.items[0].reason


def test_a_correction_loop():
    one = a_score("s-1", "r-1", replaces="s-2")
    two = a_score("s-2", "r-1", replaces="s-1")
    got = lines.resolve([a_row("r-1"), one, two])
    assert got.refused and len(got.scores.get("r-1", [])) < 2


def test_a_correction_of_a_reading_on_the_row():
    log = defined()
    mem(log, a_row("r-1", experiment="exp-1", arm="old", ended_at=testing.AT, outcome={"score": 0.2, "judge": "j1"}))
    good = a_score("s-1", "r-1", replaces="r-1#outcome/j1/quality", at="2026-11-03T00:00:00+00:00")
    assert log.append([good]).ok


def test_a_second_definition_is_refused_and_the_first_holds_in_any_order():
    one, data = builders.define_line(testing.an_input())
    two, other = builders.define_line({**testing.an_input(), "sure": 0.9}, "2026-11-02T00:00:00+00:00")
    files = {sha256(data): data, sha256(other): other}
    for order in itertools.permutations([one, two]):
        got = lines.resolve(order, files.get)
        assert got.defines["exp-1"] == one and list(got.refused) == [("experiment", two["id"])]
        assert got.experiments["exp-1"].sure is None


def test_a_joined_candidate_keeps_its_parts():
    log = defined()
    mem(log, setup(id="e-1", candidate={"name": "newer", "parts": {"prompt": "v3"}}))
    report = log.append([setup(id="e-2", candidate={"name": "newer", "parts": {"prompt": "v4"}})])
    assert not report.ok and "newer" in report.items[0].reason
    for name in ("old", "new"):
        assert not log.append([setup(id="e-3", candidate={"name": name, "parts": {"prompt": "v9"}})]).ok
    assert log.append([setup(id="e-4", candidate={"name": "newer", "parts": {"prompt": "v3"}})]).ok
    late = setup(id="e-0", candidate={"name": "newer", "parts": {"prompt": "v5"}}, at="2026-11-09T00:00:00+00:00")
    got = lines.resolve([late, *log.read()], log.attached)
    assert list(got.refused) == [("experiment", "e-0")]
    assert got.experiments["exp-1"].candidate("newer").parts == {"prompt": "v3"}


def test_a_file_that_arrives_while_the_log_is_read():
    """A file is looked at once, so the lines that are read and the stamp are of one moment."""
    line, data = builders.define_line(testing.an_input())
    files = {"1.jsonl": lines.to_bytes(line)}
    before, after = (lines.read([("1.jsonl", files["1.jsonl"])], a).stamp for a in (NONE, lambda sha: data))
    looked = []

    def arrives(sha):
        looked.append(sha)
        return data if len(looked) > 1 else None

    found = lines.read([("1.jsonl", files["1.jsonl"])], arrives)
    assert (found.lines, found.stamp) == ([], before) != ([line], after) and len(looked) == 1


def test_a_document_must_be_the_one_its_line_names():
    log = defined()
    sha = log.attach(b'{"flow": {"id": "other"}}')
    report = log.append([setup("define", experiment="exp-2", id="e-9", document={"sha256": sha})])
    assert not report.ok and "'other'" in report.items[0].reason
    sha = log.attach(b'{"run": {"id": "run_other"}}')
    report = log.append([a_row("r-1", experiment="exp-1", arm="old", document={"sha256": sha})])
    assert not report.ok and "must be the same" in report.items[0].reason
    sha = log.attach(b"not json")
    assert not log.append([a_row("r-1", experiment="exp-1", arm="old", document={"sha256": sha})]).ok


# Decisions.


def test_an_answer_whose_bytes_were_changed_is_refused():
    app = on_fakes()
    answer = next_of(app)
    line = answers.act_line("keep", answer, by="ana", at=testing.AT, now=answer["as_of"])
    assert lines.check_line(line) == []
    changed = {**line, "answer": {**answer, "action": "stop"}}
    assert "do not match its id" in " ".join(lines.check_line(changed))
    report = app.log.append([changed])
    assert not report.ok


@pytest.mark.parametrize("did", ["adopt", "keep"])
def test_an_act_needs_an_answer_of_next(did):
    from loopmath.contracts import pipeline

    app = on_fakes()
    answer, report = next_of(app), pipeline.describe_answer(app, "exp-1")
    line = answers.act_line(did, answer, by="ana", at=testing.AT, now=answer["as_of"],
                            candidate="new" if did == "adopt" else None)
    assert lines.check_line(line) == []
    assert "is not an answer of next" in " ".join(lines.check_line({**line, "answer": report}))
    with pytest.raises(ValueError, match="not an answer of next"):
        answers.act_line(did, report, by="ana", at=testing.AT, now=answer["as_of"], candidate="new")


@pytest.mark.parametrize("value, good", [(None, True), ("r-1", True), ([], False), ({"a": 1}, False), (3, False)])
def test_a_take_names_the_runs_that_its_runs_replace(value, good):
    from loopmath.contracts import pipeline

    app = on_fakes()
    answer = next_of(app)
    line = answers.take_line(answer, by="ana", at=testing.AT, now=answer["as_of"], writer="one")
    line["runs"][0]["replaces"] = value
    report = app.log.append([line, a_row("r-9")])
    assert [i.status for i in report.items] == ["written" if good else "refused", "written"]
    assert pipeline.next_answer(app, "exp-1")


@pytest.mark.parametrize("usd", [1e308, 10 ** 400], ids=["float", "int"])
def test_a_price_that_no_sum_can_hold_is_not_known(usd):
    from loopmath.contracts import pipeline

    app = on_fakes()
    app.log.append([a_row("r-1", experiment="exp-1", arm="new", pair="t1#1", cost={"usd": usd}),
                    a_row("r-2", experiment="exp-1", arm="old", pair="t1#1", cost={"usd": 0.5}),
                    a_score("s-1", "r-1"), a_score("s-2", "r-2"), a_score("s-3", "r-2", cost={"usd": usd}, call="2")])
    answer = next_of(app)
    assert answer["spent"]["runs_usd"] == 0.5 and pipeline.describe_answer(app, "exp-1")
    assert app.log.read(["score"]) and "s-3" not in {x["id"] for x in app.log.read(["score"])}


def test_to_keep_is_to_keep_the_base():
    app = on_fakes()
    answer = next_of(app)
    line = answers.act_line("keep", answer, by="ana", at=testing.AT, now=answer["as_of"])
    assert "names no candidate" in " ".join(lines.check_line({**line, "candidate": "new"}))
    no_base = testing.an_input(candidates=[{"name": "one"}, {"name": "two"}])
    other, data = builders.define_line({**no_base, "id": "exp-2"})
    app.log.attach(data)
    assert app.log.append([other]).ok
    answer = next_of(app, "exp-2")
    line = answers.act_line("keep", answer, by="ana", at=testing.AT, now=answer["as_of"])
    report = app.log.append([line])
    assert not report.ok and "no base to keep" in report.items[0].reason


def on_fakes(**more):
    from loopmath.app import build

    app = build({"log": "fake", "store": "fake", "engine": "fake", "policy": "fake", "scorer": "fake"})
    testing.define(app, testing.a_truth(), builders.Plan(**more))
    return app


def next_of(app, ident="exp-1"):
    from loopmath.contracts import pipeline

    return pipeline.next_answer(app, ident)


def test_the_line_holds_the_answer_that_was_acted_on_and_both_stamps():
    app = on_fakes()
    answer = next_of(app)
    app.log.append([a_row("r-1", experiment="exp-1", arm="old")])
    now = next_of(app)["as_of"]
    line = answers.act_line("adopt", answer, by="ana", at=testing.AT, now=now, candidate="new")
    assert app.log.append([line]).ok
    held = app.log.read(["decision"])[0]
    assert held["answer"] == answer and held["answer"]["as_of"]["log"] != held["as_of"]["log"] == now["log"]


def test_a_decision_line_of_another_experiment_is_not_linked():
    app = on_fakes()
    answer = next_of(app)
    line = answers.act_line("keep", answer, by="ana", at=testing.AT, now=answer["as_of"])
    assert "it is about experiment 'exp-1'" in " ".join(lines.check_line({**line, "experiment": "exp-2"}))
    testing.define(app, testing.a_truth(), builders.Plan(id="exp-2"))
    app.log.append([line])
    other = decision(id="d-2", experiment="exp-2", target=line["id"], at="2027-01-01T00:00:00+00:00")
    assert not app.log.append([other]).ok


def test_two_takes_of_one_key_in_joined_logs():
    from loopmath.contracts import pipeline, state

    one, two = on_fakes(), on_fakes()
    takes = []
    for app, who, at in ((one, "one", "2026-11-02T00:00:00+00:00"), (two, "two", "2026-11-02T00:00:01+00:00")):
        answer = next_of(app)
        takes.append(answers.take_line(answer, by=who, at=at, now=answer["as_of"], writer=who))
    ids = [{r["id"] for r in t["runs"]} for t in takes]
    assert not ids[0] & ids[1], "each machine makes runs of its own"
    truth, plan = testing.a_truth(), builders.Plan()
    rows = []
    for minute, take in ((50, takes[0]), (1, takes[1])):  # the second machine was done first
        for run in take["runs"][:2]:
            rows += builders.draw_run(truth, plan, {**run, "experiment": "exp-1"}, 1, minute).lines
    for app, mixed in ((one, takes + rows), (two, (takes + rows)[::-1])):
        assert app.log.append(mixed).ok
        seen = pipeline.look(app, "exp-1").state
        first = {r["id"] for r in takes[0]["runs"][:2]}
        assert set(seen.filler.values()) == first
        assert seen.count(state.EXTRA) == 2 and all(seen.counted[r].used for r in seen.counted)
        assert "key_taken_twice" in {w["code"] for w in seen.warnings}
        assert seen.made() == len(takes[0]["runs"])


def test_canonical_bytes_are_the_content():
    assert canonical({"b": 1, "a": [1.0, "é"]}) == '{"a":[1.0,"é"],"b":1}'
    log = mem(None, a_row("r-1", note={"a": 1, "b": 2}))
    assert log.append([json.loads(json.dumps(a_row("r-1", note={"b": 2, "a": 1})))]).count("unchanged") == 1


def test_the_chosen_of_a_run_may_hold_more_than_the_contract_names():
    """A policy may add members of its own to `chosen`, and a row that copies them is a good line."""
    block = {"arms": ["old", "new"], "pairs": ["t1#1"], "look": 1}
    assert lines.chosen_problems({"by": "plan", "p": None, "predicted": 0.5, "block": block}) == []
    assert lines.check_line(a_row("r-1", experiment="exp-1", arm="old", chosen={"by": "plan", "block": block})) == []


def test_an_unknown_member_of_a_candidate_that_joins_is_named_with_the_word_that_was_meant():
    said = lines.candidate_problems({"name": "x", "prats": {}, "zz": 1})
    assert said == ["candidate: unknown member 'prats' (did you mean 'parts'?)", "candidate: unknown member 'zz'"]
    assert lines.candidate_problems({"name": "x", "parts": {"a": "b"}, "cost_hint_usd": 0.5}) == []
