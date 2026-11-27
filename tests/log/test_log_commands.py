"""The commands `record add`, `record check` and `record repair`, as text and with --json."""

import io
import json
import os
import sys

import pytest

from loopmath import cmd
from loopmath.app import build
from loopmath.contracts import answers, builders, fakes, lines, pipeline, prices, project, readings, state, testing
from loopmath.contracts.testing import a_row, a_score
from loopmath.log import FolderLog
from loopmath.log.check import _counted

PLAN = builders.Plan(blocks=1)
CHOSEN = {"by": "plan", "p": None, "predicted": None}


class Shell:
    """Runs commands on one root folder, and gives what they said."""

    def __init__(self, root, capsys, log=FolderLog):
        self.root, self.capsys, self.count = root, capsys, 0
        self.app = build({"log": log}, home=root / "home")
        self.folder = root / "home" / "log"

    def __call__(self, *argv, code=0, app=None):
        got = cmd.main([str(a) for a in argv], app=app or self.app)
        self.said = self.capsys.readouterr()
        assert got == code, (argv, got, self.said)
        return self.said.out

    def json(self, *argv, **how):
        return json.loads(self(*argv, "--json", **how))

    def file(self, *given):
        self.count += 1
        path = self.root / f"in-{self.count}"
        path.write_bytes(b"".join(x if isinstance(x, bytes) else lines.to_bytes(x) for x in given))
        return path

    def put(self, name, *given):
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / name).write_bytes(b"".join(x if isinstance(x, bytes) else lines.to_bytes(x) for x in given))

    def define(self, **more):
        self("experiment", "define", "--file", self.file(
            json.dumps(builders.experiment_input(testing.a_truth(), builders.Plan(blocks=1, **more))).encode()))


def a_run(ident="r-1", arm="new", task="t1", pair="t1#1", **more):
    return a_row(ident, **{"experiment": "exp-1", "arm": arm, "task_id": task, "pair": pair, "chosen": CHOSEN, **more})


def named(found, code):
    return [p for p in found["problems"] if p["code"] == code]


@pytest.fixture
def shell(tmp_path, capsys):
    return Shell(tmp_path, capsys)


# record add


def test_add_takes_what_holds_and_says_what_does_not(shell):
    path = shell.file(a_row(), b"{not json\n", a_score(), a_row(arm="other"), b'{"schema": "torn')
    found = shell.json("record", "add", path, code=1)
    assert (found["written"], found["unchanged"], found["refused"]) == (2, 0, 3)
    assert [x["status"] for x in found["lines"]] == ["written", "refused", "written", "refused", "refused"]
    assert shell.json("record", "add", path, code=1)["unchanged"] == 2
    assert {lines.line_id(x) for x in shell.app.log.read()} == {"r-1", "s-1"}
    good = shell.file(a_row(), a_score(), a_row("r-2"))
    assert shell("record", "add", good) == "written 1, unchanged 2, refused 0\n"
    assert "refused 0" in shell("record", "add", good)
    said = shell("record", "add", path, code=1)
    assert said.startswith("written 0, unchanged 2, refused 3") and "r-1" in said


def test_add_reads_standard_input(shell, monkeypatch):
    for argv in (("record", "add"), ("record", "add", "-")):
        monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(lines.to_bytes(a_row(argv[-1])))))
        assert shell.json(*argv)["written"] == 1


def test_add_changes_no_byte_of_a_line(shell):
    """A line that is no UTF-8 is refused. It is not written with other characters in place of its own."""
    bad = lines.to_bytes(a_row("r-bad", note="x")).replace(b'"x"', b'"\xff"')
    found = shell.json("record", "add", shell.file(bad, a_row("r-é", note="\u2028")), code=1)
    assert [x["status"] for x in found["lines"]] == ["refused", "written"]
    assert [x["id"] for x in shell.app.log.read()] == ["r-é"]


@pytest.mark.parametrize("end", [b"", b"\n"])
@pytest.mark.parametrize("bad", [b"\xff", b"\xc3", b"\xed\xa0\x80"])
def test_add_changes_no_byte_of_the_last_line_either(shell, bad, end):
    last = lines.to_bytes(a_row("r-2", note="x")).replace(b'"x"', b'"' + bad + b'"').rstrip(b"\n") + end
    found = shell.json("record", "add", shell.file(a_row(), last), code=1)
    assert [x["status"] for x in found["lines"]] == ["written", "refused"]
    assert (shell.folder / f"{shell.app.log.writer}.jsonl").read_bytes() == lines.to_bytes(a_row())


@pytest.mark.parametrize("flags", [(), ("--json",)])
@pytest.mark.parametrize("end", [b"", b"\n"])
@pytest.mark.parametrize("old, new", [
    (b'"note":"clear"', b'"note":"\xff","note":"clear"'),  # a later member hides it
    (b'"note":"clear"', b'"no\xffte":1,"note":"clear"'), (b'"r-2"', b'"r-\xff"'), (b'"r-2"', b'"r-\\udcff"'),
    (b'"note":"clear"', b'"note":"\\udcff"'), (b'"note":"clear"', b'"no\\udcff":1')])
def test_add_refuses_a_line_that_is_no_utf8_wherever_it_is_not_and_can_print_it(shell, old, new, end, flags):
    """The bytes of a line are read before its JSON is, and what is said of it can be printed. So is half a character
    that is written as an escape."""
    bad = lines.to_bytes(a_row("r-2", note="clear")).rstrip(b"\n")
    assert bad.count(old) == 1
    said = shell("record", "add", shell.file(a_row(), bad.replace(old, new) + (end and end + lines.to_bytes(a_row("r-3")))),
                 *flags, code=1)
    said.encode("utf-8")
    held = [a_row(), a_row("r-3")] if end else [a_row()]
    if flags:
        found = json.loads(said)
        assert [x["status"] for x in found["lines"]] == ["written", "refused", "written"][:len(held) + 1]
        assert found["lines"][1]["reason"]
    else:
        assert said.startswith(f"written {len(held)}, unchanged 0, refused 1\nrefused  ")
    assert (shell.folder / f"{shell.app.log.writer}.jsonl").read_bytes() == b"".join(map(lines.to_bytes, held))


def test_add_takes_a_last_line_with_no_newline_and_line_ends_of_any_kind(shell):
    given = lines.to_bytes(a_row()).replace(b"\n", b"\r\n") + b"\n  \n" + lines.to_bytes(a_row("r-2")).rstrip()
    assert shell.json("record", "add", shell.file(given))["written"] == 2


def test_add_refuses_what_is_nested_too_deep(shell):
    deep = lines.to_bytes(a_row()).rstrip(b"}\n") + b', "note": ' + b"[" * 300000 + b"]" * 300000 + b"}\n"
    found = shell.json("record", "add", shell.file(deep, a_row("r-2"), deep.rstrip()), code=1)
    assert [x["status"] for x in found["lines"]] == ["refused", "written", "refused"]
    assert {lines.line_id(x) for x in shell.app.log.read()} == {"r-2"}


def test_add_with_no_file(shell):
    shell("record", "add", shell.root / "none", code=2)
    assert "there is no file" in shell.said.err


@pytest.mark.skipif(os.geteuid() == 0, reason="root may write everywhere")
def test_add_to_a_log_that_cannot_be_written(shell):
    shell.folder.mkdir(parents=True)
    shell.folder.chmod(0o500)
    try:
        for flags in ((), ("--json",)):
            shell("record", "add", shell.file(a_row()), *flags, code=1)
            assert "the log cannot be written" in shell.said.err + shell.said.out
    finally:
        shell.folder.chmod(0o700)


@pytest.mark.skipif(os.geteuid() == 0, reason="root may read everything")
def test_add_to_a_log_that_cannot_be_read_whole(shell):
    shell.put("theirs.jsonl", a_row())
    (shell.folder / "theirs.jsonl").chmod(0)
    shell("record", "add", shell.file(a_row(cost={"usd": 2.0})), code=1)
    assert str(shell.folder / "theirs.jsonl") in shell.said.err
    (shell.folder / "theirs.jsonl").chmod(0o644)
    assert shell.app.log.read() == [a_row()]


def test_add_writes_to_the_first_log_that_is_named(shell):
    one, two = shell.root / "one", shell.root / "two"
    FolderLog([two]).append([a_row()])
    found = shell.json("record", "add", "--log", one, "--log", two, shell.file(a_row(), a_row("r-2")))
    assert (found["written"], found["unchanged"]) == (1, 1)
    assert {lines.line_id(x) for x in FolderLog([one]).read()} == {"r-2"}


# record check


def test_check_of_a_log_that_is_well(shell):
    assert shell.json("record", "check")["lines"] == {"run": 0, "score": 0, "decision": 0, "experiment": 0}
    assert not shell.folder.exists()  # it changes nothing
    shell.define()
    shell("record", "add", shell.file(a_run(), a_run("r-2", arm="old"), a_score()))
    found = shell.json("record", "check")
    assert found["ok"] and found["problems"] == [] and found["stamp"] == shell.app.log.stamp()
    assert found["lines"] == {"run": 2, "score": 1, "decision": 0, "experiment": 1}
    assert [f["lines"] for f in found["files"]] == [4]
    said = shell("record", "check")
    assert "run 2, score 1, experiment 1" in said and "problems  none" in said


def test_check_names_what_reading_found(shell):
    shell.define()
    shell.put("1.jsonl", a_run(), b"{not json\n", a_run("r-2", chosen={"by": "luck"}), a_run("r-3", arm="old"))
    shell.put("2.jsonl", a_run("r-3", arm="old", ended_at="2026-12-01T00:00:00+00:00"), b'{"torn')
    found = shell.json("record", "check", code=1)
    assert sorted(p["code"] for p in found["problems"]) == ["duplicate_id", "line_refused", "line_refused", "torn_line"]
    said = shell("record", "check", code=1)
    assert "1.jsonl:2" in said and "1.jsonl:3" in said and "2.jsonl" in said and "r-3" in said
    assert "loopmath record repair" in said  # and what to do about it


def test_check_says_what_waits_and_for_what(shell):
    line, _ = builders.define_line(testing.an_input(id="exp-7"))
    shell.put("1.jsonl", a_score("s-1", "ghost-1"), a_run("r-1"), a_run("r-2", experiment="exp-9"), line)
    found = shell.json("record", "check", code=1)
    waits = {(p["code"], p["id"], p["waits"]) for p in found["problems"]}
    assert waits == {("waiting_run", "s-1", "ghost-1"), ("waiting_experiment", "r-1", "exp-1"),
                     ("waiting_experiment", "r-2", "exp-9"),
                     ("waiting_document", line["id"], line["document"]["sha256"])}
    assert found["waiting"] == 3 and found["waiting_for_a_file"] == 1


def test_check_names_a_run_of_a_candidate_or_a_task_that_is_not_listed(shell):
    shell.define()
    shell("record", "add", shell.file(a_run(), a_run("r-2", arm="stray"), a_run("r-3", task="t9", pair="t9#1"),
                                      a_run("r-4", arm="stray", task="t9", pair="t9#1"),
                                      a_run("r-5", arm="old", chosen=None)))
    found = shell.json("record", "check", code=1)
    assert {(p["run"], p["candidate"]) for p in named(found, "candidate_not_listed")} == {("r-2", "stray"),
                                                                                         ("r-4", "stray")}
    assert {(p["run"], p["task"]) for p in named(found, "task_not_listed")} == {("r-3", "t9"), ("r-4", "t9")}
    assert len(found["problems"]) == 4  # a run nobody asked for is kept and used, so it is no problem


@pytest.mark.parametrize("off", [{"scale": "linear", "range": [0, 10], "value": 9}, {"better": "lower"}])
def test_check_names_a_score_that_is_not_on_the_scale_of_its_experiment(shell, off):
    shell.define()
    shell("record", "add", shell.file(a_run(), a_score("good"), a_score("bad-one", **off),
                                      a_score("other-name", name="style", scale="linear", range=[0, 5]),
                                      a_score("no-experiment", "r-2", **off), a_row("r-2")))
    found = shell.json("record", "check", code=1)
    assert [(p["code"], p["id"], p["run"]) for p in found["problems"]] == [("score_off_scale", "bad-one", "r-1")]
    assert "bad-one" in shell("record", "check", code=1)


def test_check_reads_the_scores_on_a_row_too(shell):
    shell.define(range=(0.0, 10.0))
    of = {"judge": "j1", "name": "quality"}
    shell.put("1.jsonl", a_run(outcome={"score": 7.0, "scale": "linear", **of}),
              a_run("r-2", arm="old", outcome={"score": 0.7, "scale": "fraction", **of}),
              a_run("r-3", task="t2", pair="t2#1", outcome={"accepted": True}))  # pass or fail is no score
    found = shell.json("record", "check", code=1)
    assert [(p["code"], p["run"], p["judge"]) for p in found["problems"]] == [("score_off_scale", "r-2", "j1")]


def test_check_names_what_the_selector_does_not_take_for_its_scale(shell):
    """A listed judge's pass or fail on a run whose score has a scale of its own, and scores in a run's document: one
    on another scale, some outside the range."""
    shell.define(range=(1.0, 5.0))
    store, table = shell.app.store, prices.load()
    store.refresh(shell.app.log, table)
    experiment, = store.experiments()
    judge, name = experiment.judges[0].id, experiment.goal.score
    on = {"run": "run_b", "judge": judge, "name": name, "better": "higher", "at": testing.AT}
    document = project.project_run(a_run("run_b", arm="old"), experiment, [
        {**on, "id": "in-doc", "value": 0.5, "scale": "fraction"},
        {**on, "id": "too-high", "value": 6, "scale": "linear", "range": [1.0, 5.0]},
        {**on, "id": "too-low", "value": 0.5, "scale": "linear", "range": [1.0, 5.0], "criterion": "c"},
        {**on, "id": "wrong", "value": 7, "scale": "linear", "range": [1.0, 5.0], "criterion": "d"},
        {**on, "id": "right", "value": 4, "scale": "linear", "range": [1.0, 5.0], "criterion": "d", "replaces": "wrong"},
        {**on, "id": "none", "value": None, "scale": "linear", "range": [1.0, 5.0], "criterion": "e"},
        {**on, "id": "good", "value": 3, "scale": "linear", "range": [1.0, 5.0]}], table)
    document["run"]["id"] = "run_b"
    sha = shell.app.log.attach(json.dumps(document).encode())
    shell("record", "add", shell.file(
        a_run(outcome={"accepted": True, "by": judge}), a_run("run_b", arm="old", document={"sha256": sha}),
        a_run("r-3", task="t2", pair="t2#1", outcome={"accepted": True}),  # no judge of the experiment said it
        a_run("r-4", arm="old", task="t2", pair="t2#1", outcome={"accepted": True, "by": "not-listed"})))
    found = shell.json("record", "check", code=1)
    assert {p["code"] for p in found["problems"]} == {"score_off_scale"}
    named = {(p["run"], p["judge"], p["id"], p["why"]) for p in found["problems"]}
    assert len(named) == 4 and {x[2] for x in named} >= {"in-doc", "too-high", "too-low"}
    store.refresh(shell.app.log, table)
    held = state.loop_state(store, experiment)
    off = (readings.SCALE, readings.DIRECTION, readings.OUTSIDE)
    assert named == {(s["run"], s["judge"], s["id"], s["why"]) for s in held.skipped if s["why"] in off}


def test_check_names_a_score_outside_the_range_of_its_experiment(shell):
    """As in the review: a listed judge, the right scale, and a value that no reading of it can have."""
    shell.define(range=(1.0, 5.0))
    store, table = shell.app.store, prices.load()
    store.refresh(shell.app.log, table)
    experiment, = store.experiments()
    for n, (value, ok) in enumerate(((6, False), (5, True), (1, True), (0.99, False))):
        run = f"run_{n}"
        row = a_run(run, arm=("old", "new")[n % 2], task=f"t{1 + n // 2}", pair=f"t{1 + n // 2}#1")
        document = project.project_run(row, experiment, [
            {"id": f"s-{n}", "run": run, "judge": experiment.judges[0].id, "name": experiment.goal.score, "value": value,
             "better": "higher", "scale": "linear", "range": [1.0, 5.0], "at": testing.AT}], table)
        document["run"]["id"] = run
        sha = shell.app.log.attach(json.dumps(document).encode())
        shell("record", "add", shell.file({**row, "document": {"sha256": sha}}))
    found = shell.json("record", "check", code=1)
    assert [(p["code"], p["id"], p["why"]) for p in found["problems"]] == [
        ("score_off_scale", "s-0", readings.OUTSIDE), ("score_off_scale", "s-3", readings.OUTSIDE)]
    assert readings.OUTSIDE in shell("record", "check", code=1)


def test_check_holds_the_rows_against_each_other_as_rows_check_does(shell):
    shell.define()
    shell("record", "add", shell.file(
        a_run("one", harness="v1"), a_run("two", pair="t1#2", harness="v2"), a_run("three", arm="old"),
        a_run("again", arm="old"), a_run("moved", arm="old", task="t2", pair="t1#2")))
    texts = " / ".join(p["text"] for p in named(shell.json("record", "check", code=1), "rows_disagree"))
    assert "2 harness identities" in texts and "'v1' (row one)" in texts and "'v2' (row two)" in texts
    assert "three" not in texts and "again" not in texts  # the contract keeps the second as an extra run of the key
    assert "on 2 tasks" in texts and "row moved" in texts


def test_two_machines_that_took_the_same_key_and_ran_it_are_no_problem(shell):
    """Found at integration: two machines, each with a log of its own, took the same key and each made a good run of it.
    The contract keeps the second run as an extra run of the key, and `record check` exited 1 for good. An extra run is
    still held against the others in every other check."""
    shell.define()
    answer = pipeline.next_answer(shell.app, "exp-1")
    other = shell.root / "machine-2"
    for n, (folders, who) in enumerate((([other, shell.folder], "machine-2"), ([shell.folder], "machine-1"))):
        take = answers.take_line(answer, by=who, at=f"2026-11-0{n + 1}T00:00:00+00:00", now=answer["as_of"], writer=who)
        handed = take["runs"][0]
        assert FolderLog(folders, writer=who).append([take, a_run(handed["id"], arm=handed["arm"],
                                                                  task=handed["task_id"], pair=handed["pair"])]).ok
    both = ("--log", shell.folder, "--log", other)
    found = shell.json("record", "check", *both)
    assert found["ok"] and found["problems"] == [] and found["lines"]["run"] == 2
    FolderLog([other], writer="machine-2").append([a_run("third", arm=handed["arm"], task=handed["task_id"],
                                                         pair=handed["pair"], harness="v2")])
    texts = [p["text"] for p in named(shell.json("record", "check", *both, code=1), "rows_disagree")]
    assert len(texts) == 1 and "harness 'v2' (row third) and none on rows" in texts[0]


def test_the_pair_of_an_extra_run_is_still_held_to_one_task(shell):
    """From the review: run a names no block, so its block is `t1@a`, and run b, which names that block, is an extra run
    of a's key. Run c names that block on another task: a pair is one task."""
    shell.define()
    alone = {k: v for k, v in a_run("a").items() if k != "pair"}
    shell("record", "add", shell.file(alone, a_run("b", pair="t1@a"), a_run("c", arm="old", task="t2", pair="t1@a")))
    found = shell.json("record", "check", code=1)
    assert {p["code"] for p in found["problems"]} == {"rows_disagree"}
    texts = [p["text"] for p in found["problems"]]
    assert len(texts) == 1 and "pair 't1@a'" in texts[0] and "on 2 tasks" in texts[0]
    assert "'t1' (row b)" in texts[0] and "'t2' (row c)" in texts[0]


def test_a_failed_run_and_the_run_that_replaces_it_are_no_problem(shell):
    shell.define()
    shell("record", "add", shell.file(a_run("one", status="failed"), a_run("two", replaces="one", status="failed"),
                                      a_run("three", replaces="two")))
    assert shell.json("record", "check")["ok"]
    shell("record", "add", shell.file(a_run("four", replaces="three")))
    found = shell.json("record", "check", code=1)
    assert {p["code"] for p in found["problems"]} == {"replaces_not_failed"}  # and four is an extra run of the key


@pytest.mark.parametrize("failing", ["machine-2", "machine-1"])
def test_two_machines_that_took_the_same_key_and_one_failed_are_no_problem(shell, failing):
    """Found in the full drill (two logs meet a failed run): two machines, each with a log of its own, took the same
    key. One made a failed run of it and the other a good run. The contract keeps the first as failed and the second as
    the run that fills the key, and `record check` exited 1 for good, naming them as two runs of one candidate on one
    pair. A failed run gave no result. Either machine may be the one that failed: the earlier take holds the key."""
    shell.define()
    answer = pipeline.next_answer(shell.app, "exp-1")
    other = shell.root / "machine-2"
    made = {}
    for n, (folders, who) in enumerate((([other, shell.folder], "machine-2"), ([shell.folder], "machine-1"))):
        take = answers.take_line(answer, by=who, at=f"2026-11-0{n + 1}T00:00:00+00:00", now=answer["as_of"], writer=who)
        handed = take["runs"][0]
        made[who] = handed["id"]
        run = a_run(handed["id"], arm=handed["arm"], task=handed["task_id"], pair=handed["pair"],
                    **({"status": "failed"} if who == failing else {}))
        assert FolderLog(folders, writer=who).append([take, run]).ok
    both = ("--log", shell.folder, "--log", other)
    found = shell.json("record", "check", *both)
    assert found["ok"] and found["problems"] == [] and found["lines"]["run"] == 2
    log = FolderLog([shell.folder, other])
    how = {run.id: counted.counts for _, run, counted in _counted(lines.resolve(log.snapshot().lines, log.attached))}
    good = "machine-1" if failing == "machine-2" else "machine-2"
    assert how == {made[failing]: (state.FAILED,), made[good]: (state.OWN,)}  # the state of the drill, and no other


def test_two_good_runs_of_one_key_that_the_contract_keeps_both_are_still_two(shell):
    """The control of the one above: the contract keeps the runs of a candidate the experiment does not list under a key
    of their own, neither extra nor replaced, so two good runs of it on one pair are still two results of one key, and
    a failed run of it beside them is still no third."""
    shell.define()
    shell("record", "add", shell.file(a_run("one", arm="other"), a_run("two", arm="other")))
    texts = [p["text"] for p in named(shell.json("record", "check", code=1), "rows_disagree")]
    assert texts == ["rows one and two: arm 'other' 2 times on pair 't1#1' of experiment 'exp-1'; "
                     "a pair holds one run of each arm"]
    shell("record", "add", shell.file(a_run("lost", arm="other", status="failed")))
    assert [p["text"] for p in named(shell.json("record", "check", code=1), "rows_disagree")] == texts


def test_a_failed_run_beside_two_good_runs_of_one_key_of_a_listed_candidate(shell):
    """Of a candidate the experiment lists, the contract keeps the second good run of a key as an extra run, and an
    extra run is no second result, as two machines that took the same key showed. A failed run beside them is none
    either. On another task of the same pair a good run fills a key of its own, and that is a second result."""
    shell.define()
    shell("record", "add", shell.file(a_run("lost", status="failed"), a_run("one"), a_run("two")))
    assert shell.json("record", "check")["ok"]
    shell("record", "add", shell.file(a_run("moved", task="t2")))
    texts = [p["text"] for p in named(shell.json("record", "check", code=1), "rows_disagree")]
    twice = [text for text in texts if "2 times on pair" in text]
    assert len(twice) == 1 and twice[0].startswith(("rows one and moved: ", "rows moved and one: "))
    assert "lost" not in twice[0] and "two" not in twice[0]
    assert any("on 2 tasks" in text and "moved" in text for text in texts)


def test_a_failed_run_is_still_held_against_the_others_in_every_other_check(shell):
    """The control of a failed run: it is left out only where the runs of one candidate on one pair are counted. A pair
    is still one task, the failed run's too, and a candidate still keeps one harness on every run."""
    shell.define()
    shell("record", "add", shell.file(a_run("good", harness="v1"),
                                      a_run("lost", task="t2", status="failed", harness="v2")))
    texts = [p["text"] for p in named(shell.json("record", "check", code=1), "rows_disagree")]
    assert len(texts) == 2 and not any("2 times on pair" in text for text in texts)
    assert texts[0].startswith("arm 'new' of experiment 'exp-1': 2 harness identities, "
                               "'v1' (row good), 'v2' (row lost)")
    assert texts[1] == ("pair 't1#1' of experiment 'exp-1': on 2 tasks, 't1' (row good), 't2' (row lost); "
                        "a pair is one task")


def test_check_names_a_folder_that_is_not_there(shell):
    found = shell.json("record", "check", "--log", shell.root / "a", "--log", shell.root / "gone", code=1)
    assert [p["code"] for p in found["problems"]] == ["log_unreadable"] and "gone" in found["problems"][0]["text"]
    assert not (shell.root / "a").exists()


def test_check_changes_nothing(shell):
    shell.define()
    shell.put("1.jsonl", a_run(), b"{bad\n", b'{"torn')
    before = {p: (p.read_bytes() if p.is_file() else None, p.stat().st_mtime_ns) for p in shell.folder.rglob("*")}
    shell("record", "check", code=1)
    assert before == {p: (p.read_bytes() if p.is_file() else None, p.stat().st_mtime_ns)
                      for p in shell.folder.rglob("*")}


def test_check_gives_the_same_on_the_fake_log(tmp_path, capsys):
    """It asks the log what every log gives, and looks into no file."""
    found = []
    for name, log in (("a", FolderLog), ("b", fakes.FakeLog)):
        shell = Shell(tmp_path / name, capsys, log)
        (tmp_path / name).mkdir()
        shell.define()
        shell("record", "add", shell.file(a_run(), a_run("r-2", arm="stray"), a_score("s-1", "ghost")))
        found.append({k: v for k, v in shell.json("record", "check", code=1).items() if k not in ("files", "stamp")})
        assert shell.json("record", "repair") == {**shell.json("record", "repair"), "cut": [], "left": []}
    assert found[0] == found[1]


# record repair


def test_repair_cuts_a_torn_line_and_says_what(shell):
    assert shell("record", "repair") == "nothing to cut\n" and not shell.folder.exists()
    mine = f"{shell.app.log.writer}.jsonl"
    shell.put(mine, a_row(), b'{"schema": "loopm')
    assert named(shell.json("record", "check", code=1), "torn_line")
    assert shell.json("record", "repair") | {"loopmath": None} == {
        "schema": "loopmath.record_repair/1", "loopmath": None, "left": [],
        "cut": [{"file": mine, "text": '{"schema": "loopm'}]}
    assert (shell.folder / mine).read_bytes() == lines.to_bytes(a_row())
    assert shell.json("record", "check")["ok"] and shell.json("record", "repair")["cut"] == []
    shell.put(mine, a_row(), b'{"half \xff')
    assert shell("record", "repair") == f'cut   {mine}: {{"half \\xff\n'


def test_repair_says_what_it_leaves_to_another_writer(shell):
    two = shell.root / "two"
    two.mkdir()
    shell.put("runner.jsonl", a_row(), b"{torn")
    (two / "theirs.jsonl").write_bytes(b"{torn")
    argv = ("record", "repair", "--log", shell.folder, "--log", two)
    found = shell.json(*argv)
    assert (found["cut"], found["left"]) == ([], ["runner.jsonl", "theirs.jsonl"])
    said = shell(*argv)
    assert "left  runner.jsonl" in said and "left  theirs.jsonl" in said
    assert (two / "theirs.jsonl").read_bytes() == b"{torn"
    assert (shell.folder / "runner.jsonl").read_bytes().endswith(b"{torn")


def test_repair_leaves_the_file_of_a_writer_whose_name_differs_only_in_case(shell):
    shell.put("rack.jsonl", a_row(), b"{torn")
    other = build({"log": lambda folders: FolderLog(folders, writer="Rack")}, home=shell.root / "home")
    found = shell.json("record", "repair", app=other)
    assert (found["cut"], found["left"]) == ([], ["rack.jsonl"])
    assert "left  rack.jsonl" in shell("record", "repair", app=other)
    assert (shell.folder / "rack.jsonl").read_bytes().endswith(b"{torn")


@pytest.mark.skipif(os.geteuid() == 0, reason="root may write everywhere")
def test_repair_of_a_file_that_cannot_be_written(shell):
    mine = f"{shell.app.log.writer}.jsonl"
    shell.put(mine, b"{torn")
    (shell.folder / mine).chmod(0o444)
    shell("record", "repair", code=1)
    assert "the log cannot be repaired" in shell.said.err
