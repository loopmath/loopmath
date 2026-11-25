"""The commands: what they print as text and as JSON, what `--add` writes, and what they refuse."""

import argparse
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from loopmath.app import build
from loopmath.cmd import generate as shared
from loopmath.contracts import lines, pipeline, prices
from loopmath.contracts.experiment import Candidate
from loopmath.generate import Edits, Proposal

ROOT = Path(__file__).resolve().parents[2]
FLOW = ROOT / "examples/flows/lit-brief/flow.ocp.json"
WAYS = ["grid", "edits", "screen"]
OLD = ("old", {"prompt": "v1", "tool": "t1"})
PARTS = ["--part", "tool", "t1", "t2", "--part", "model", "m1", "m2"]


def names(got):
    return [c["name"] for c in got["candidates"]]


# What they print.


@pytest.mark.parametrize("way, many", [("grid", 4), ("edits", 3), ("screen", 3)])  # a screen takes one model
def test_it_prints_the_candidates_and_writes_nothing(shell, way, many):
    shell.define(OLD)
    before = shell.app.log.snapshot().stamp
    got = shell.json("generate", way, *PARTS)
    assert list(got) == ["schema", "experiment", "how", "candidates", "warnings", "added"]
    assert (got["schema"], got["experiment"], got["how"], got["added"]) == ("loopmath.generate/1", "exp-1", way, None)
    assert len(got["candidates"]) == many and all(set(c) == {"name", "parts"} for c in got["candidates"])
    text = shell("generate", way, *PARTS)
    for one in got["candidates"]:
        parts = ", ".join(f"{k}={one['parts'][k]}" for k in sorted(one["parts"]))
        assert f"candidate   {one['name']}\n  parts     {parts}\n" in text
    assert text.endswith("added       none; add them with --add\n")
    assert text.startswith(f"experiment  exp-1\n{way:<11} {many} candidates\n")
    assert shell.app.log.snapshot().stamp == before


def test_a_warning_is_printed_with_its_hint(shell):
    shell.define(OLD)
    args = ("generate", "screen", *PARTS)
    assert [w["code"] for w in shell.json(*args)["warnings"]] == ["edit_not_screened"]
    assert "warning     model=m2 is left out of the screen" in shell(*args)
    assert "  hint      Try it in another screen" in shell(*args)
    assert "warning" not in shell("generate", "grid", *PARTS)
    text = shell("generate", "grid", *PARTS, "--count", 1)
    assert "warning     grid gives 1 of the candidates, and there are more\n  hint      Ask for more with" in text


def test_nothing_new(shell):
    shell.define(OLD)
    text = shell("generate", "grid", "--part", "tool", "t1", "--add")
    assert text == "experiment  exp-1\ngrid        no candidate that is new\n"
    assert shell.json("generate", "edits", "--part", "tool", "t1", "--add")["added"] is None


# What --add writes.


@pytest.mark.parametrize("way", WAYS)
def test_every_candidate_passes_the_checks_of_the_experiment(shell, way):
    shell.define(OLD, ("new", {"prompt": "v2"}))
    more = [] if way == "grid" else ["--flow", FLOW]
    got = shell.json("generate", way, *PARTS, *more, "--add")
    assert got["added"]["written"] == len(got["candidates"]) > 2 and got["added"]["refused"] == 0
    assert not any(lines.check_line(line) for line in shell.app.log.read())
    found = shell.experiment()
    assert found.problems == () and found.refused == {}
    assert list(found.names) == ["old", "new", *names(got)]
    assert [(c.name, c.parts) for c in found.candidates[2:]] == [(c["name"], c["parts"]) for c in got["candidates"]]
    assert all(c.joined and not c.base for c in found.candidates[2:])
    report = shell.json("describe", "--experiment", "exp-1")
    assert [c["name"] for c in report["candidates"]] == list(found.names) and not shell.app.log.diagnostics()


@pytest.mark.parametrize("way", WAYS)
def test_adding_again_adds_nothing(shell, way):
    shell.define(OLD)
    args = ("generate", way, *PARTS, "--add")
    first = shell.json(*args)
    stamp = shell.app.log.snapshot().stamp
    again = shell.json(*args)
    assert first["candidates"] and again["candidates"] == [] and again["added"] is None
    assert shell.app.log.snapshot().stamp == stamp


def test_the_text_says_how_many_were_added(shell):
    shell.define(OLD)
    assert shell("generate", "edits", "--part", "tool", "t2", "t3", "--add").endswith("added       2\n")


def test_the_candidates_can_be_run(shell):
    shell.define(OLD)
    got = shell.json("generate", "edits", "--part", "tool", "t2", "--add")
    asked = shell.json("next")
    assert asked["action"] == "run" and {r["arm"] for r in asked["runs"]} == {"old", *names(got)}


def test_a_name_that_was_run_before_it_was_declared_is_not_taken(shell):
    shell.define(OLD)
    row = {"schema": "loopmath.harness-runs/0.1", "run_id": "r-1", "experiment": "exp-1", "task_id": "t1",
           "arm": "tool=t2", "usd": 1.0, "ts": "2026-11-02T00:00:00+00:00"}
    shell("record", "add", shell.file(json.dumps(row) + "\n"), code=0)
    assert names(shell.json("generate", "edits", "--part", "tool", "t2")) == ["tool=t2-2"]


def test_a_log_that_moves_is_read_again(shell, monkeypatch):
    shell.define(OLD)
    real, seen = shell.app.log.append, []

    def moving(new, expect=None):
        if not seen:
            seen.append(expect)
            line = {"schema": "loopmath.log/0.1", "kind": "experiment", "event": "candidate", "experiment": "exp-1",
                    "id": "e_1", "candidate": {"name": "theirs", "parts": {"tool": "t2"}},
                    "at": "2026-11-02T00:00:00+00:00"}
            assert real([line]).ok
        return real(new, expect=expect)

    monkeypatch.setattr(shell.app.log, "append", moving)
    got = shell.json("generate", "edits", "--part", "tool", "t2", "t3", "--add")
    assert names(got) == ["tool=t3"] and shell.experiment().names == ("old", "theirs", "tool=t3")


@pytest.mark.parametrize("folder", [True, False])
def test_a_refresh_that_ends_late_does_not_hide_a_candidate(shell, tmp_path, monkeypatch, folder):
    """A refresh of the same application reads the log before a candidate is added, and ends after the report is made.
    The store then holds the older state again, in which the candidate is not there."""
    shell.define(OLD)
    if not folder:
        shell.app = build(home=None, logs=(tmp_path / "home" / "log",))
    log, real = shell.app.log, pipeline.describe_answer
    before = log.snapshot()
    table = prices.load(shell.app.prices)
    reads, goes = threading.Event(), threading.Event()

    def read():
        reads.set()
        assert goes.wait(30)
        return before

    late = threading.Thread(target=lambda: shell.app.store.refresh(
        SimpleNamespace(snapshot=read, attached=log.attached), table))
    late.start()
    assert reads.wait(30)
    assert log.append([{"schema": "loopmath.log/0.1", "kind": "experiment", "event": "candidate", "id": "e_1",
                        "experiment": "exp-1", "candidate": {"name": "theirs", "parts": {**OLD[1], "tool": "t2"}},
                        "at": "2026-11-02T00:00:00+00:00"}]).ok

    def then_the_late_one_ends(app, *given):
        answer = real(app, *given)
        goes.set()
        late.join(30)
        assert app.store.experiment("exp-1").names == ("old",)
        return answer

    monkeypatch.setattr(pipeline, "describe_answer", then_the_late_one_ends)
    got = shell.json("generate", "edits", "--part", "tool", "t2", "--add")
    assert got["candidates"] == [] and got["added"] is None
    assert shell.experiment().names == ("old", "theirs")


def test_a_log_that_moves_after_the_report_is_read_again(shell, monkeypatch):
    shell.define(OLD)
    real, calls = pipeline.describe_answer, []

    def then_it_moves(app, *given):
        answer = real(app, *given)
        calls.append(answer["as_of"]["log"])
        if len(calls) == 1:
            assert app.log.append([{"schema": "loopmath.log/0.1", "kind": "experiment", "event": "candidate",
                                    "id": "e_1", "experiment": "exp-1", "at": "2026-11-02T00:00:00+00:00",
                                    "candidate": {"name": "theirs", "parts": {**OLD[1], "tool": "t2"}}}]).ok
        return answer

    monkeypatch.setattr(pipeline, "describe_answer", then_it_moves)
    got = shell.json("generate", "edits", "--part", "tool", "t2", "t3")
    assert names(got) == ["tool=t3"] and len(set(calls)) == len(calls) == 2


def test_a_generator_is_given_the_experiment_and_the_report_of_one_stamp(shell, monkeypatch):
    shell.define(OLD, ("new", {"prompt": "v2"}))
    shell.json("generate", "edits", "--part", "tool", "t2", "--add")
    seen = []
    monkeypatch.setattr(Edits, "proposal", lambda self, *given: seen.append(given) or Proposal())
    shell.json("generate", "edits", "--part", "tool", "t3", "--add")
    [(found, report, _)] = seen
    assert found == shell.experiment() and found.names == ("old", "new", "tool=t2")
    assert report["as_of"]["log"] == shell.app.log.snapshot().stamp


def test_a_log_that_never_stands_still(shell, monkeypatch):
    shell.define(OLD)
    real = shell.app.log.append
    monkeypatch.setattr(shell.app.log, "append", lambda new, expect=None: real(new, expect="another"))
    shell("generate", "edits", "--part", "tool", "t2", "--add", code=4)
    assert "nothing was written" in shell.err and shell.experiment().names == ("old",)


# The options.


@pytest.mark.parametrize("typed, value", [
    ("gpt-5.4", "gpt-5.4"), ("1", 1), ("1.5", 1.5), ("1.10", "1.10"), ("1e5", "1e5"), ("true", True), ("null", None),
    ("NaN", "NaN"), ('"1"', "1"), ('"-x"', "-x"), ('{"a": 1}', {"a": 1}), ("[1, 2]", [1, 2]), ("{a", "{a"), ("", ""),
    ("-1", -1), ("two words", "two words")])
def test_a_value_as_it_is_typed(shell, typed, value):
    shell.define(OLD)
    got = shell.json("generate", "edits", "--part", "x", typed)
    assert [c["parts"]["x"] for c in got["candidates"]] == [value]
    assert type(got["candidates"][0]["parts"]["x"]) is type(value)


def test_a_value_that_reads_like_one_of_a_candidate_is_that_one(shell):
    shell.define(("old", {"version": "5.4", "cfg": {"b": 1, "a": 2}}))
    assert shell.json("generate", "edits", "--part", "version", "5.4", "--part", "cfg", '{"a": 2, "b": 1}')[
        "candidates"] == []
    assert [c["parts"]["version"] for c in shell.json("generate", "edits", "--part", "version", "5.5")["candidates"]] \
        == [5.5]


def test_a_part_given_twice_takes_both_lists(shell):
    shell.define(OLD)
    got = shell.json("generate", "grid", "--part", "tool", "t2", "--part", "tool", "t3", "t2")
    assert [c["parts"]["tool"] for c in got["candidates"]] == ["t2", "t3"]


def test_with_no_part_stated_it_takes_the_values_of_the_candidates(shell):
    shell.define(OLD, ("new", {"prompt": "v2"}), ("other", {"tool": "t2"}))
    got = shell.json("generate", "grid")
    assert [c["parts"] for c in got["candidates"]] == [{"prompt": "v2", "tool": "t2"}]


def test_the_seed_and_the_count(shell):
    shell.define(("old", {f"e{i}": "off" for i in range(9)}))
    parts = [x for i in range(9) for x in ("--part", f"e{i}", "on")]
    one, two = (shell.json("generate", "screen", *parts, "--seed", s)["candidates"] for s in (1, 2))
    assert one != two and one == shell.json("generate", "screen", *parts, "--seed", 1)["candidates"]
    small = shell.json("generate", "screen", *parts, "--count", 8)
    assert len(small["candidates"]) <= 8 and [w["code"] for w in small["warnings"]] == ["screen_leans"]


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("options, says", [
    (["--part", "tool"], "name its values"), (["--count", "0"], "count"), (["--experiment", "exp-2"], "exp-2"),
    (["--part", "a\nb", "t1"], "name of a part")])
def test_what_it_refuses(shell, way, options, says):
    shell.define(OLD)
    shell("generate", way, *options, code=2 if "exp-2" in options else 1)
    assert says in shell.err and shell.experiment().names == ("old",)


@pytest.mark.parametrize("way", ["edits", "screen"])
def test_a_flow_that_cannot_be_read(shell, way):
    shell.define(OLD)
    shell("generate", way, "--flow", shell.folder / "none.json", code=2)
    assert "there is no file" in shell.err
    shell("generate", way, "--flow", shell.file("{"), code=1)
    assert "is not JSON" in shell.err
    shell("generate", way, "--flow", shell.file({"kind": "run"}), code=1)
    assert "kind flow" in shell.err
    shell("generate", way, "--flow", shell.file(FLOW.read_text("utf-8").replace('"budgets"', '"budgetz"')), code=1)
    assert "E212" in shell.err


def test_the_seed_is_no_option_of_the_others(shell):
    shell.define(OLD)
    shell("generate", "grid", "--seed", 1, code=2)
    shell("generate", "grid", "--flow", FLOW, code=2)


def test_an_experiment_with_no_base(shell):
    shell.define(("one", {"model": "m1"}), ("two", {"model": "m2"}),
                 candidates=[{"name": "one", "parts": {"model": "m1"}}, {"name": "two", "parts": {"model": "m2"}}],
                 goal={"kind": "best_under_cost", "score": "quality"})
    assert shell.json("generate", "grid", "--part", "model", "m3")["candidates"] == [
        {"name": "model=m3", "parts": {"model": "m3"}}]
    got = shell.json("generate", "edits", "--part", "model", "m3")
    assert got["candidates"] == [] and [w["code"] for w in got["warnings"]] == ["generate_no_base"]


def test_with_no_experiment(shell):
    shell("generate", "grid", code=1)
    assert "define one first" in shell.err


# A generator from outside, with a command of its own.


class Outside:
    def propose(self, experiment, report, options):
        assert options == {"count": 3} and [c["name"] for c in report["candidates"]] == list(experiment.names)
        return [Candidate("theirs", {**experiment.candidate(experiment.base).parts, "tool": "t9"}, cost_hint_usd=0.5)]


def test_a_generator_from_outside_can_have_a_command(shell, capsys):
    shell.define(OLD)
    parser = argparse.ArgumentParser()
    shared.options(parser)
    parser.set_defaults(json=True)
    capsys.readouterr()
    assert shared.give(parser.parse_args(["--add", "--count", "3"]), shell.app, "outside", Outside(), {}) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["how"] == "outside" and got["added"]["written"] == 1 and got["warnings"] == []
    joined = shell.experiment().candidate("theirs")
    assert joined.parts == {"prompt": "v1", "tool": "t9"} and joined.cost_hint_usd == 0.5
