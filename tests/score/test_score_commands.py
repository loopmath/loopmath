"""The commands `score add` and `score show`."""

import io
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from loopmath import cmd
from loopmath.app import build
from loopmath.cmd.score.show import MADE_BY, TRIES
from loopmath.contracts import answers, builders, pipeline, readings, testing
from loopmath.contracts.fakes import FakeStore
from loopmath.contracts.state import readings_of
from loopmath.score import JudgeScorer

TRUTH = testing.a_truth(judges={"j1": builders.Reader(noise=0.05), "ana": builders.Reader(noise=0.1, by="person")})
PLAN = builders.Plan(blocks=2)


class Shell:
    """Runs commands in this process and reads what they print."""

    def __init__(self, app, capsys):
        self.app, self.capsys, self.err = app, capsys, ""

    def __call__(self, *argv, code=0):
        self.capsys.readouterr()
        try:
            got = cmd.main([str(a) for a in argv], self.app)
        except SystemExit as exc:
            got = exc.code
        out = self.capsys.readouterr()
        self.err = out.err
        assert got == code, (argv, got, out.out, out.err)
        return out.out

    def json(self, *argv, code=0):
        return json.loads(self(*argv, "--json", code=code))


@pytest.fixture
def shell(tmp_path, capsys):
    return Shell(build(use={"scorer": JudgeScorer}, home=tmp_path / "home"), capsys)


def rows(shell, truth=TRUTH, plan=PLAN):
    """Write an experiment and the rows of its runs, with no score. Gives each run's drawn lines."""
    testing.define(shell.app, truth, plan)
    drawn = [builders.draw_run(truth, plan, r, 0, 3 * i) for i, r in enumerate(builders.planned(truth, plan))]
    assert shell.app.log.append([d.row for d in drawn]).ok
    return drawn


def lines(shell):
    return [dict(x) for x in shell.app.log.read(kinds=["score"])]


def of_run(shown, ident):
    return next(r for r in shown["runs"] if r["id"] == ident)


ONE = ("--judge", "j1", "--name", "quality", "--value", "0.7")


# score add


def test_a_file_and_standard_input(shell, tmp_path, monkeypatch):
    drawn = rows(shell)
    scores = [s for d in drawn for s in d.scores]
    half = len(scores) // 2
    path = tmp_path / "scores.jsonl"
    path.write_text("".join(json.dumps(s) + "\n" for s in scores[:half]))
    assert shell.json("score", "add", path)["written"] == half
    for argv in ((), ("-",)):
        text = "".join(json.dumps(s) + "\n" for s in scores[half:])
        monkeypatch.setattr("sys.stdin", SimpleNamespace(buffer=io.BytesIO(text.encode())))
        report = shell.json("score", "add", *argv)
        assert report["written" if not argv else "unchanged"] == len(scores) - half
    assert sorted(x["id"] for x in lines(shell)) == sorted(s["id"] for s in scores)


def test_one_reading_from_the_options(shell):
    ident = rows(shell)[0].row["id"]
    report = shell.json("score", "add", "--run", ident, *ONE)
    assert report["schema"] == "loopmath.append/1" and report["written"] == 1
    [line] = lines(shell)
    assert {k: line[k] for k in ("run", "judge", "name", "value", "scale")} == {
        "run": ident, "judge": "j1", "name": "quality", "value": 0.7, "scale": "fraction"}
    assert line["id"].startswith("s_") and line["at"] and set(line) == {
        "schema", "kind", "id", "at", "run", "judge", "name", "value", "scale"}, "nothing else is filled in"


def test_scripted_score_alias_is_normalized_before_hashing_and_appending(shell, tmp_path):
    run = rows(shell)[0].row["id"]
    args = ("score", "add", "--run", run, *ONE, "--at", testing.AT)
    report = shell.json(*args, "--by", "command")
    assert report["written"] == 1 and "alias" in report["lines"][0]["notes"][0]
    [line] = lines(shell)
    assert line["by"] == "program" and shell.json(*args, "--by", "program")["unchanged"] == 1

    source = {**line, "id": "file", "by": "command"}
    path = tmp_path / "scores.jsonl"
    path.write_text(json.dumps(source) + "\n")
    assert "alias" in shell("score", "add", path)
    assert shell.json("record", "add", path)["unchanged"] == 1
    assert {s["by"] for s in lines(shell)} == {"program"}
    assert {s["id"] for s in lines(shell)} == {line["id"], "file"}
    path.write_text(json.dumps({**source, "value": 0.5}) + "\n")
    assert shell.json("score", "add", path, code=1)["refused"] == 1


def test_score_add_keeps_the_setup_from_flags_and_from_a_file(shell, tmp_path):
    ident = rows(shell)[0].row["id"]
    setup = {"model": "reader", "config": {"temperature": 0, "labels": [True, None, "pass"]}}
    args = ("score", "add", "--run", ident, *ONE, "--id", "flag", "--at", testing.AT)
    report = shell.json(*args, "--setup", json.dumps(setup))
    assert (report["written"], report["unknown_members"]) == (1, 0)
    [flag] = lines(shell)
    assert flag["setup"] == setup
    source = {**flag, "id": "file", "setup": {}}
    path = tmp_path / "scores.jsonl"
    path.write_text(json.dumps(source) + "\n")
    assert shell.json("score", "add", path)["written"] == 1
    assert source in lines(shell)
    assert shell.json(*args, "--setup", "{}", code=1)["refused"] == 1
    state = pipeline.look(shell.app, "exp-1").state
    document = state.documents[ident]
    assert {r["id"]: r["setup"] for r in readings_of(document)} == {"flag": setup, "file": {}}
    assert all("setup" not in used for used in state.used)
    assert document["privacy"]["profile"] == "full"


def test_every_option_of_one_reading(shell):
    ident = rows(shell)[0].row["id"]
    ana = ("--run", ident, "--judge", "ana", "--name", "marks", "--range", "-5", "5")
    shell("score", "add", *ana, "--value", "4", "--id", "s-old", "--at", "2026-11-01T00:00:00+00:00")
    shell("score", "add", *ana, "--value", "-3", "--better", "lower", "--sd", "0.5", "--by", "person", "--criterion",
          "tone", "--rubric", "r2", "--call", "2", "--replaces", "s-old", "--at", testing.AT, "--id", "s-new")
    assert [x for x in lines(shell) if x["id"] == "s-new"] == [{
        "schema": "loopmath.log/0.1", "kind": "score", "id": "s-new", "run": ident, "judge": "ana", "name": "marks",
        "value": -3, "scale": "linear", "range": [-5, 5], "better": "lower", "sd": 0.5, "by": "person",
        "criterion": "tone", "rubric": "r2", "call": "2", "replaces": "s-old", "at": testing.AT}]


def test_the_same_reading_at_the_same_time_is_one_line(shell):
    ident = rows(shell)[0].row["id"]
    said = ("score", "add", "--run", ident, *ONE, "--at", testing.AT)
    assert shell.json(*said)["written"] == 1 and shell.json(*said)["unchanged"] == 1
    assert len(lines(shell)) == 1


def test_a_direct_pass_and_a_judge_score_at_the_same_instant_survive_renaming(tmp_path, capsys):
    experiment = tmp_path / "experiment.json"
    experiment.write_text(json.dumps(testing.an_input()))
    row = testing.a_row("run1", experiment="exp-1", arm="old", outcome={
        "accepted": True, "by": "j1", "observed_at": testing.AT})
    row_file = tmp_path / "row.jsonl"
    row_file.write_text(json.dumps(row) + "\n")
    evidence = []
    for ident in ("aa", "zz"):
        shell = Shell(build(home=tmp_path / ident), capsys)
        shell.json("experiment", "define", "--file", experiment)
        shell.json("record", "add", row_file)
        shell.json("score", "add", "--id", ident, "--run", "run1", "--judge", "j1",
                   "--name", "quality", "--value", "1", "--at", testing.AT)
        shown = shell.json("score", "show", "--experiment", "exp-1")
        [run] = shown["runs"]
        evidence.append((run["quality"], run["sd"], shown["judges"]))
        assert {r["id"] for r in run["readings"] if r["used"]} == {ident, "run1#outcome/j1/quality"}
        assert not shown["skipped"]
    assert evidence[0] == evidence[1]
    quality, sd, [judge] = evidence[0]
    assert (quality, sd, judge["id"], judge["readings"]) == (1.0, 0.0, "j1", 1)


def test_a_judge_that_gave_no_score(shell):
    ident = rows(shell)[0].row["id"]
    shell("score", "add", "--run", ident, "--judge", "j1", "--name", "quality", "--value", "null")
    assert lines(shell)[0]["value"] is None
    assert of_run(shell.json("score", "show"), ident)["readings"][0]["why"] == readings.NULL


@pytest.mark.parametrize("argv, says", [
    (("--judge", "j1", "--value", "1"), "a reading needs --run, --name"),
    (("--sd", "0.1"), "a reading needs --run, --judge, --name, --value"),
    (("--run", "r", "--judge", "j1", "--name", "quality", "--value", "good"), "--value: 'good' is not a number"),
    (("--run", "r", "--judge", "j1", "--name", "quality", "--value", "NaN"), "--value: 'NaN' is not a number"),
    (("--run", "r", "--judge", "j1", "--name", "quality", "--value", "true"), "--value: 'true' is not a number"),
    (("--run", "r", *ONE, "--range", "0", "top"), "--range: 'top' is not a number"),
    (("--run", "r", *ONE, "--sd", ""), "--sd: '' is not a number"),
    (("--run", "r", *ONE, "--setup", "{"), "--setup needs a JSON object"),
    (("scores.jsonl", "--run", "r", *ONE), "a file or the options"),
])
def test_what_one_reading_refuses(shell, argv, says):
    rows(shell)
    shell("score", "add", *argv, code=1)
    assert says in shell.err and lines(shell) == []


@pytest.mark.parametrize("argv", [
    ("--judge", "j1", "--name", "quality", "--value", "1.5"),  # outside a fraction
    ("--judge", "j1", "--name", "quality", "--value", "3", "--range", "5", "1"),
    ("--judge", "j1", "--name", "quality", "--value", "0.5", "--sd", "-1"),
    ("--judge", "j1", "--name", "quality", "--value", "0.5", "--at", "noon"),
])
def test_the_log_refuses_a_bad_reading(shell, argv):
    ident = rows(shell)[0].row["id"]
    report = shell.json("score", "add", "--run", ident, *argv, code=1)
    assert report["refused"] == 1 and lines(shell) == []


def test_a_broken_line_of_any_kind_is_refused_by_itself(shell, tmp_path):
    drawn = rows(shell)
    before = len(list(shell.app.log.read()))
    given = [testing.a_score("s-one", drawn[0].row["id"]), {"schema": "loopmath.harness-runs/0.1", "id": "r-bad"},
             "not json", testing.a_score("s-two", drawn[1].row["id"]),
             testing.a_score("s-bad", drawn[2].row["id"], value="high")]
    path = tmp_path / "scores.jsonl"
    path.write_text("".join((x if isinstance(x, str) else json.dumps(x)) + "\n" for x in given))
    report = shell.json("score", "add", path, code=1)
    assert (report["written"], report["refused"]) == (2, 3) and report["schema"] == "loopmath.append/1"
    assert [(x["kind"], x["id"], x["status"]) for x in report["lines"]] == [
        ("score", "s-one", "written"), ("run", "r-bad", "refused"), (None, None, "refused"),
        ("score", "s-two", "written"), ("score", "s-bad", "refused")]
    assert all(x["reason"] for x in report["lines"] if x["status"] == "refused")
    assert [x["id"] for x in lines(shell)] == ["s-one", "s-two"] and len(list(shell.app.log.read())) == before + 2
    text = shell("score", "add", path, code=1)
    assert "written 0, unchanged 2, refused 3" in text and "refused  run r-bad: " in text


def test_a_valid_line_of_another_kind_is_named_and_nothing_is_written(shell, tmp_path):
    drawn = rows(shell)
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in (
        testing.a_score("s-one", drawn[0].row["id"]), *(testing.a_row(f"r-{i}") for i in range(6)))))
    shell("score", "add", path, code=1)
    assert "nothing was written: run r-0, run r-1, run r-2, run r-3, run r-4, and more" in shell.err
    assert "record add" in shell.err and lines(shell) == []


# score show


def test_each_run_has_its_readings_and_its_quality(shell):
    drawn = rows(shell)
    shell.app.log.append([s for d in drawn[:-1] for s in d.scores])
    shown = shell.json("score", "show", "--experiment", "exp-1")
    assert shown["schema"] == "loopmath.scores/1" and shown["experiment"] == "exp-1" and shown["score"] == "quality"
    assert shown["as_of"] == shell.app.store.as_of
    assert shown["as_of"]["files"] == [{"name": f["name"], "lines": f["lines"]} for f in shell.app.store.as_of["files"]]
    assert sum(f["lines"] for f in shown["as_of"]["files"]) == len(list(shell.app.log.read()))
    assert [r["id"] for r in shown["runs"]] == sorted(d.row["id"] for d in drawn)
    for d in drawn[:-1]:
        run = of_run(shown, d.row["id"])
        assert (run["arm"], run["task"], run["block"]) == (d.row["arm"], d.row["task_id"], d.row["pair"])
        assert {r["id"]: r["value"] for r in run["readings"]} == {s["id"]: s["value"] for s in d.scores}
        assert all(r["used"] and r["why"] is None for r in run["readings"]) and run["used"]
        assert 0 <= run["quality"] <= 1 and run["sd"] > 0
    last = of_run(shown, drawn[-1].row["id"])
    assert last["readings"] == [] and last["quality"] is None and last["sd"] is None
    held = {j["id"]: j for j in shown["judges"]}
    assert held["ana"]["by"] == "person" and held["j1"]["readings"] == len(drawn) - 1
    assert held["ana"]["bias"] == 0.0 and held["j1"]["noise"] > 0 and shown["skipped"] == []


def test_the_quality_is_the_one_that_next_uses(shell):
    from loopmath.contracts import pipeline

    shell.app.log.append([s for d in rows(shell) for s in d.scores])
    shown = shell.json("score", "show")
    seen = pipeline.look(shell.app, "exp-1")
    assert {r["id"]: (r["quality"], r["sd"]) for r in shown["runs"]} == dict(seen.scores.quality)
    assert tuple(r["id"] for r in shown["runs"] if r["cut"]) == seen.scores.cut


def test_why_a_reading_is_not_used(shell):
    drawn = rows(shell)
    ident = drawn[0].row["id"]
    shell.app.log.append([
        testing.a_score("s-first", ident, value=0.4), testing.a_score("s-second", ident, value=0.5, replaces="s-first"),
        testing.a_score("s-other", ident, judge="zed"), testing.a_score("s-scale", ident, judge="ana", value=4,
                                                                        scale="linear", range=[1, 5]),
        testing.a_score("s-null", ident, judge="ana", value=None)])
    shown = shell.json("score", "show")
    held = {r["id"]: (r["used"], r["why"]) for r in of_run(shown, ident)["readings"]}
    assert held == {"s-first": (False, readings.REPLACED), "s-second": (True, None), "s-other": (False, readings.JUDGE),
                    "s-scale": (False, readings.SCALE), "s-null": (False, readings.NULL)}
    assert {s["id"] for s in shown["skipped"]} == {"s-first", "s-other", "s-scale", "s-null"}
    assert {j["id"]: j["readings"] for j in shown["judges"]} == {"ana": 0, "j1": 1}
    assert next(j for j in shown["judges"] if j["id"] == "ana")["bias"] is None, "missing is not zero"
    text = shell("score", "show")
    assert f"s-first  j1: 0.4 (not used: {readings.REPLACED})" in text and "s-null  ana: no score (not used" in text
    assert "judge       ana (person): bias unknown, noise unknown, 0 readings" in text


def test_the_readings_of_a_failed_run_are_not_used(shell):
    drawn = rows(shell)
    shell.app.log.append([s for d in drawn for s in d.scores])
    run = {**builders.planned(TRUTH, PLAN)[0], "id": "r-failed", "pair": "t1#9"}
    failed = {**builders.draw_run(TRUTH, PLAN, run, 0, 99).row, "status": "failed"}
    shell.app.log.append([failed, testing.a_score("s-failed", "r-failed")])
    run = of_run(shell.json("score", "show"), "r-failed")
    assert run["used"] is False and run["quality"] is None
    [held] = run["readings"]
    assert (held["id"], held["used"], held["why"]) == ("s-failed", False, "the run is not used: failed")
    assert "no quality, not used: failed" in shell("score", "show")


def test_a_cut_quality_is_marked(shell):
    drawn = rows(shell)
    for d in drawn[:-1]:
        shell.app.log.append([testing.a_score(f"s-{judge}-{d.row['id']}", d.row["id"], judge=judge, value=value)
                              for judge, value in (("j1", 0.2), ("ana", 0.8))])
    last = drawn[-1].row["id"]
    shell.app.log.append([testing.a_score("s-last", last, value=1.0)])
    shown = shell.json("score", "show")
    assert of_run(shown, last)["quality"] == 1.0 and of_run(shown, last)["cut"] is True
    assert [w["code"] for w in shown["warnings"]].count("quality_cut") == 1
    assert "cut to the range" in shell("score", "show")


def test_a_held_back_task_shows_no_numbers(shell):
    plan = builders.Plan(blocks=2, held_back=("t3",))
    drawn = rows(shell, plan=plan)
    run = {**builders.planned(TRUTH, plan)[0], "id": "r-held", "task_id": "t3", "pair": "t3#1"}
    held = builders.draw_run(TRUTH, plan, run, 0, 99)
    shell.app.log.append([held.row, *(s for d in (*drawn, held) for s in d.scores)])
    shown = shell.json("score", "show")
    run = of_run(shown, "r-held")
    assert run["held_back"] and run["quality"] is None and run["sd"] is None and run["cut"] is None
    assert run["readings"] and all(r["value"] is None and r["sd"] is None and r["used"] for r in run["readings"])
    others = [r for r in shown["runs"] if r["id"] != "r-held"]
    assert others and not any(r["held_back"] for r in others)
    assert "r-held  old on t3: held back, no numbers" in shell("score", "show")


def test_the_text_is_made_from_what_is_shown(shell):
    from loopmath.cmd.score import show

    shell.app.log.append([s for d in rows(shell) for s in d.scores])
    assert shell("score", "show") == show.as_text(shell.json("score", "show"))


def test_show_writes_nothing_and_needs_a_known_experiment(shell):
    shell("score", "show", code=1)
    rows(shell)
    before = len(list(shell.app.log.read()))
    shell("score", "show")
    assert len(list(shell.app.log.read())) == before
    shell("score", "show", "--experiment", "exp-2", code=2)
    assert "exp-2" in shell.err


class Counted(JudgeScorer):
    """The scorer, and how often it was asked."""

    asked = 0

    def score(self, given):
        Counted.asked += 1
        return super().score(given)


def test_the_same_report_is_not_worked_out_twice(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(Counted, "asked", 0)
    shell = Shell(build(use={"scorer": Counted}, home=tmp_path / "home"), capsys)
    drawn = rows(shell)
    shell.app.log.append([s for d in drawn[:-1] for s in d.scores])
    first = shell.json("score", "show", "--experiment", "exp-1")
    assert Counted.asked == 1
    assert shell.json("score", "show") == first and shell("score", "show") and Counted.asked == 1
    assert shell.app.store.answer(first["id"]) == first
    shell.app.log.append(drawn[-1].scores)
    later = shell.json("score", "show")
    assert Counted.asked == 2 and later["id"] != first["id"] and later["as_of"]["log"] != first["as_of"]["log"]


def test_two_experiments_and_two_scorers_do_not_share_a_report(tmp_path, capsys):
    shell = Shell(build(use={"scorer": JudgeScorer}, home=tmp_path / "home"), capsys)
    shell.app.log.append([s for d in rows(shell) for s in d.scores])
    rows(shell, plan=builders.Plan(id="exp-2", blocks=1))
    one, two = (shell.json("score", "show", "--experiment", e) for e in ("exp-1", "exp-2"))
    assert (one["experiment"], two["experiment"]) == ("exp-1", "exp-2") and one["as_of"] == two["as_of"]
    assert len(one["runs"]) == 2 * len(two["runs"])
    fake = Shell(build(use={"log": lambda folders: shell.app.log, "scorer": "fake"}, home=tmp_path / "home"), capsys)
    other = fake.json("score", "show", "--experiment", "exp-1")
    assert other["as_of"] == one["as_of"] and other["judges"] != one["judges"]


class Slipping(FakeStore):
    """A store that another call of the same application refreshes once, in the middle of this one."""

    slip = None  # where, and what the other call does to the store

    def _slip(self, where):
        if Slipping.slip is not None and Slipping.slip[0] == where:
            (_, other), Slipping.slip = Slipping.slip, None
            other(self)

    def cached(self, key):
        held = super().cached(key)
        self._slip("after the lookup")
        return held

    def experiment(self, id):
        return self._slip_back("while the experiment is read", super().experiment, id)

    def runs(self, experiment):
        return self._slip_back("while the runs are read", super().runs, experiment)

    def _slip_back(self, where, read, given):
        now = self._folded
        self._slip(where)
        out = read(given)
        self._folded = now
        return out

    def decisions(self, experiment):
        self._slip("between the runs and the stamp")
        return super().decisions(experiment)


def corrected(shell, store=FakeStore):
    """An application whose log holds a reading of 0.2 and a run of a candidate that has not joined, the store's state
    then, and the lines that come late: the reading is corrected to 0.8, and the candidate joins."""
    shell.app = build(use={"scorer": JudgeScorer, "store": store}, home=shell.app.home)
    run = rows(shell)[0].row["id"]
    shell.app.log.append([testing.a_score("s-old", run, value=0.2),
                          testing.a_row("r-third", experiment="exp-1", arm="third", pair="t1#1")])
    pipeline.refresh(shell.app)
    at = "2026-12-01T00:00:00+00:00"
    late = [{**testing.a_score("s-new", run, value=0.8, replaces="s-old"), "at": at},
            {"schema": "loopmath.log/0.1", "kind": "experiment", "event": "candidate", "experiment": "exp-1", "id": "e-9",
             "candidate": {"name": "third", "parts": {"v": "v3"}}, "at": at}]
    return run, shell.app.store._folded, late


def anew(shell, home):
    """The report of an application with a store of its own on the same log."""
    app = build(use={"scorer": JudgeScorer, "log": lambda folders: shell.app.log}, home=home)
    return Shell(app, shell.capsys).json("score", "show")


@pytest.mark.parametrize("where, older", [
    ("after the lookup", True), ("while the experiment is read", True), ("while the runs are read", True),
    ("between the runs and the stamp", False)])
def test_a_report_is_of_the_state_it_is_kept_under(shell, tmp_path, monkeypatch, where, older):
    run, before, late = corrected(shell, Slipping)
    if older:  # a refresh that began before the correction ends now
        assert shell.app.log.append(late).ok
        monkeypatch.setattr(Slipping, "slip", (where, lambda store: setattr(store, "_folded", before)))
    else:  # the correction is written and folded now
        monkeypatch.setattr(Slipping, "slip", (where, lambda store: (
            shell.app.log.append(late), pipeline.refresh(shell.app))))
    said = shell.json("score", "show")
    assert Slipping.slip is None and said == shell.json("score", "show") == anew(shell, tmp_path / "anew")
    assert of_run(said, run)["quality"] > 0.7 and len(of_run(said, run)["readings"]) == 2
    assert of_run(said, "r-third")["used"]
    key = answers.key("score show", "exp-1", {}, {m: shell.app.name_of(m) for m in MADE_BY}, shell.app.store.as_of)
    assert shell.app.store._answers == {key: said}


def test_a_kept_report_of_another_state_is_not_used(shell, tmp_path):
    run, _, late = corrected(shell)
    stale = shell.json("score", "show")
    assert shell.app.log.append(late).ok
    pipeline.refresh(shell.app)
    key = answers.key("score show", "exp-1", {}, {m: shell.app.name_of(m) for m in MADE_BY}, shell.app.store.as_of)
    shell.app.store.cache(key, stale)
    said = shell.json("score", "show")
    assert said == anew(shell, tmp_path / "anew") != stale and said["as_of"]["log"] != stale["as_of"]["log"]
    assert shell.app.store.cached(key) == said and of_run(said, run)["quality"] > 0.7


class Restless(FakeStore):
    """A store that is put in another state each time its decisions are read."""

    reads = 0

    def decisions(self, experiment):
        Restless.reads += 1
        self._folded = replace(self._folded, as_of={**self._folded.as_of, "log": f"sha256:{Restless.reads:064d}"})
        return super().decisions(experiment)


def test_a_report_that_is_never_of_one_state_is_not_given(shell, monkeypatch):
    monkeypatch.setattr(Restless, "reads", 0)
    corrected(shell, Restless)
    said = shell.json("score", "show", code=4)
    assert "try again" in said["hint"] and Restless.reads == TRIES and shell.app.store._answers == {}


def test_show_works_with_the_fake_scorer(tmp_path, capsys):
    shell = Shell(build(home=tmp_path / "home"), capsys)
    shell.app.log.append([s for d in rows(shell) for s in d.scores])
    assert all(r["quality"] is not None for r in shell.json("score", "show")["runs"])


def test_legacy_score_setup_replays_and_reserves_its_id(tmp_path, capsys):
    home = tmp_path / "home"
    app = build(home=home)
    testing.define(app, testing.a_truth(judges={"j1": builders.Reader()}), builders.Plan())
    grades = [testing.a_score(f"grade{i}", f"row{i}", value=0.75, setup=setup)
              for i, setup in enumerate((None, "reader-A"))]
    assert app.log.append([testing.a_row(g["run"], experiment="exp-1", arm="old") for g in grades]).ok
    log = home / "log"
    (log / "legacy.jsonl").write_text("".join(json.dumps(g) + "\n" for g in grades))

    def raw():
        return {p.relative_to(log): p.read_bytes() for p in log.rglob("*") if p.is_file()}

    before = raw()
    reopened = Shell(build(home=home), capsys)
    shown = reopened.json("score", "show", "--experiment", "exp-1")
    assert [of_run(shown, g["run"])["quality"] for g in grades] == [0.75, 0.75]
    assert lines(reopened) == grades
    for grade in grades:
        path = tmp_path / "submit.jsonl"
        for line, status in [(grade, "unchanged"), ({**grade, "id": "fresh"}, "refused"),
                             ({**grade, "value": 0.125, "setup": {}}, "refused")]:
            path.write_text(json.dumps(line) + "\n")
            item, = reopened.json("score", "add", path, code=int(status == "refused"))["lines"]
            assert item["status"] == status
            if line["id"] == "fresh":
                assert "setup" in item["reason"]
            elif status == "refused":
                assert "different content" in item["reason"]
    assert raw() == before


def test_replaying_a_legacy_embedded_score_preserves_its_cost_and_sd(tmp_path, capsys):
    from loopmath.harness_runs import to_ocp

    home = tmp_path / "home"
    app = build(home=home)
    testing.define(app, testing.a_truth(judges={"j1": builders.Reader()}), builders.Plan())
    doc = to_ocp(testing.a_row("r", outcome={"score": 0.8, "judge": "j1", "name": "quality", "scale": "fraction"}),
                 observed_default=testing.AT, prices=testing.table())
    doc["run"]["id"] = "r"
    doc["run"]["signals"][0]["id"] = "s"
    sha = app.log.attach(json.dumps(doc).encode())
    assert app.log.append([testing.a_row("r", experiment="exp-1", arm="old", document={"sha256": sha})]).ok

    grade = testing.a_score("s", "r", value=0.8, setup="reader-A", sd=0.01, cost={"usd": 0.20})
    assert app.log.append([grade]).count("refused") == 1
    assert app.log.append([{**grade, "setup": {"model": "B"}}]).count("refused") == 1
    # The old writer accepted this score before setup became a validated member.
    log = home / "log"
    (log / "legacy.jsonl").write_text(json.dumps(grade) + "\n")
    raw = {p: p.read_bytes() for p in log.rglob("*") if p.is_file()}

    reopened = Shell(build(home=home), capsys)
    shown = reopened.json("score", "show", "--experiment", "exp-1")
    run, = shown["runs"]
    state = pipeline.look(reopened.app, "exp-1").state
    assert (run["quality"], run["sd"], state.spent.judging_usd) == pytest.approx((0.8, 0.01, 0.20))
    reading, = readings_of(state.documents["r"])
    assert (reading["id"], reading["setup"]) == ("s", "reader-A")
    assert all(w["code"] != "line_refused" for w in shown["warnings"])
    assert reopened.app.log.append([grade]).count("unchanged") == 1
    assert reopened.app.log.append([{**grade, "setup": {}, "value": 0.25}]).count("refused") == 1
    assert {p: p.read_bytes() for p in log.rglob("*") if p.is_file()} == raw
