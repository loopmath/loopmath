"""`experiment add`: a candidate joins, is there already, or is refused."""

import json

import pytest

from loopmath.contracts import pipeline, testing
from loopmath.contracts import experiment as experiments
from loopmath.contracts import lines as log_lines

LATE = {"name": "late", "parts": {"prompt": "v4", "tools": ["a"]}, "cost_hint_usd": 0.5}


def add(shell, given, *more, code=0):
    return shell.json("experiment", "add", "--file", shell.file(given), *more, code=code)


def found(shell):
    pipeline.refresh(shell.app)
    return shell.app.store.experiment("exp-1")


def joined_lines(shell):
    return [x for x in shell.app.log.read(["experiment"]) if x["event"] == "candidate"]


def test_a_candidate_joins(shell):
    shell.define(testing.an_input())
    said = add(shell, LATE)
    line, = joined_lines(shell)
    assert said == {"schema": "loopmath.experiment_add/1", "experiment": "exp-1", "candidate": "late",
                    "line": line["id"], "written": True, "notes": []}
    assert line["candidate"] == LATE and not log_lines.check_line(line) and line["id"].startswith("e_")
    late = found(shell).candidate("late")
    assert (late.parts, late.cost_hint_usd, late.base, late.joined) == (LATE["parts"], 0.5, False, True)
    assert found(shell).names == ("old", "new", "late")
    assert "late" in {r["arm"] for r in shell.json("next", "--experiment", "exp-1")["runs"]}


def test_the_text_says_what_to_do_next(shell):
    shell.define(testing.an_input(id="tone 1"))
    out = shell("experiment", "add", "--file", shell.file(LATE), "--experiment", "tone 1")
    assert out == "late joined tone 1; ask what to run with: next --experiment 'tone 1'\n"
    out = shell("experiment", "add", "--file", shell.file({**LATE, "cost_hint_usd": 2}))
    assert out == ("late is in tone 1 already, with these parts; its cost hint is not changed; ask what to run with: "
                   "next --experiment 'tone 1'\n")


@pytest.mark.parametrize("again", [
    LATE, {**LATE, "cost_hint_usd": 0.50}, {"parts": {"tools": ["a"], "prompt": "v4"}, "name": "late"},
    {**LATE, "cost_hint_usd": None}, {**LATE, "base": False}])
def test_the_same_name_with_the_same_parts_is_unchanged(shell, again):
    shell.define(testing.an_input())
    add(shell, LATE)
    before = shell.in_the_log
    assert add(shell, again) == {"schema": "loopmath.experiment_add/1", "experiment": "exp-1", "candidate": "late",
                                 "line": None, "written": False, "notes": []}
    assert shell.in_the_log == before


@pytest.mark.parametrize("again", [{"name": "new", "parts": {"prompt": "v2"}}, {"name": "old"},
                                   {"name": "old", "parts": {}}, {"name": "old", "parts": None}])
def test_a_candidate_of_the_start_is_unchanged_too(shell, again):
    shell.define(testing.an_input())
    before = shell.in_the_log
    assert add(shell, again)["written"] is False
    assert shell.in_the_log == before


def test_another_cost_hint_is_not_taken_and_that_is_said(shell):
    shell.define(testing.an_input())
    add(shell, LATE)
    said = add(shell, {**LATE, "cost_hint_usd": 3})
    assert not said["written"] and said["notes"] == ["its cost hint is not changed"]
    assert found(shell).candidate("late").cost_hint_usd == 0.5


OTHER = {
    "another value": ({"name": "new", "parts": {"prompt": "v3"}}, 'parts.prompt is "v2" in the log and "v3" here'),
    "one part more": ({"name": "new", "parts": {"prompt": "v2", "tools": 1}},
                      "parts.tools is left out in the log and 1 here"),
    "no parts": ({"name": "new"}, 'parts.prompt is "v2" in the log and left out here'),
    "a truth for a number": ({"name": "late", "parts": {"x": True}}, "parts.x is 1 in the log and true here"),
}


@pytest.mark.parametrize("case", OTHER)
def test_the_same_name_with_other_parts_is_refused(shell, case):
    given, differs = OTHER[case]
    shell.define(testing.an_input())
    add(shell, {"name": "late", "parts": {"x": 1}})
    before = shell.in_the_log
    said = add(shell, given, code=1)
    assert said["error"] == f"candidate {given['name']!r} is in experiment 'exp-1' already, with other parts: {differs}"
    assert said["hint"] == "a candidate keeps its parts; give the new one a name of its own"
    shell("experiment", "add", "--file", shell.file(given), code=1)
    assert differs in shell.err and shell.in_the_log == before


WRONG = {
    "no object": ([LATE], "candidate: an object with name and parts"),
    "no name": ({"parts": {}}, "candidate.name: a name of at most 200 characters is required"),
    "a name of two lines": ({"name": "a\nb"}, "candidate.name: a name"),
    "parts that are a list": ({"name": "x", "parts": ["a"]}, "candidate.parts: an object"),
    "a hint below 0": ({"name": "x", "cost_hint_usd": -1}, "candidate.cost_hint_usd: a number of dollars not below 0"),
    "a base": ({"name": "x", "base": True}, "candidate.base: a candidate that joins cannot be the base"),
    "an unknown member": ({"name": "x", "prats": {}}, "candidate: unknown member 'prats'"),
    "several": ({"name": "", "parts": 1}, "candidate.parts: an object"),
    "half a character": ('{"name": "x", "parts": {"a": "\\ud800"}}', "candidate.parts.a: text with half a character"),
    "half a character in a name": ('{"name": "\\ud800"}', "candidate.name: text with half a character in it"),
    "a member twice": ('{"name": "x", "name": "y"}', "the member 'name' is given twice"),
    "not JSON": ("{", "is not JSON"),
}


@pytest.mark.parametrize("case", WRONG)
def test_what_is_no_candidate_is_refused(shell, case):
    given, message = WRONG[case]
    shell.define(testing.an_input())
    before = shell.in_the_log
    assert message in add(shell, given, code=1)["error"]
    shell("experiment", "add", "--file", shell.file(given), code=1)
    assert shell.err.startswith("error: ") and shell.in_the_log == before


def test_which_experiment(shell):
    assert "define one first" in add(shell, LATE, code=1)["hint"]
    for ident in ("exp-1", "exp-2"):
        shell.define(testing.an_input(id=ident))
    assert "name the experiment" in add(shell, LATE, code=1)["error"]
    assert "did you mean 'exp-" in add(shell, LATE, "--experiment", "exp-3", code=2)["error"]
    assert add(shell, LATE, "--experiment", "exp-2")["experiment"] == "exp-2"
    assert [x["experiment"] for x in joined_lines(shell)] == ["exp-2"]
    assert "there is no file" in shell.json("experiment", "add", "--file", shell.folder / "none", code=2)["error"]
    shell("experiment", "add", code=2)


@pytest.mark.parametrize("parts, code", [(LATE["parts"], 0), ({"prompt": "v9"}, 1)])
def test_somebody_else_adds_it_in_between(shell, monkeypatch, parts, code):
    shell.define(testing.an_input())
    theirs = {"schema": "loopmath.log/0.1", "kind": "experiment", "event": "candidate", "experiment": "exp-1",
              "id": "e-9", "candidate": {"name": "late", "parts": parts}, "at": "2026-11-01T00:00:00+00:00"}
    real = shell.app.log.append

    def append(new, expect=None):
        shell.app.log.files["laptop.jsonl"] = log_lines.to_bytes(theirs)
        return real(new, expect)

    monkeypatch.setattr(shell.app.log, "append", append)
    said = add(shell, LATE, code=code)
    assert said["written"] is False if code == 0 else "already, with other parts" in said["error"]
    late = found(shell).candidate("late")
    assert late.parts == parts and found(shell).refused == {} and late.cost_hint_usd is None


def between(shell, monkeypatch, write, times=1):
    """The log, in which somebody else writes just before each of the first appends of this command."""
    real, left = shell.app.log.append, [times]

    def append(new, expect=None):
        if left[0]:
            left[0] -= 1
            write()
        return real(new, expect)

    monkeypatch.setattr(shell.app.log, "append", append)


def test_the_cost_hint_that_is_recorded_in_between_stays(shell, monkeypatch):
    """Their line has the same name and parts, and comes after the name was checked. Ours has the earlier time."""
    shell.define(testing.an_input())
    theirs = {"schema": "loopmath.log/0.1", "kind": "experiment", "event": "candidate", "experiment": "exp-1",
              "id": "e-9", "candidate": {"name": "late", "parts": {"p": 1}, "cost_hint_usd": 1},
              "at": "2030-01-01T00:00:00+00:00"}
    between(shell, monkeypatch, lambda: shell.app.log.files.update({"laptop.jsonl": log_lines.to_bytes(theirs)}))
    said = add(shell, {"name": "late", "parts": {"p": 1}, "cost_hint_usd": 9})
    assert (said["written"], said["line"], said["notes"]) == (False, None, ["its cost hint is not changed"])
    assert [x["id"] for x in joined_lines(shell)] == ["e-9"] and found(shell).candidate("late").cost_hint_usd == 1


@pytest.mark.parametrize("times, code", [(1, 0), (2, 0), (3, 4)])
def test_a_log_that_keeps_moving(shell, monkeypatch, times, code):
    """Three tries, as the other commands make. Nothing is written after the last."""
    shell.define(testing.an_input())
    count = iter(range(99))
    between(shell, monkeypatch, lambda: shell.app.log.files.update(
        {"laptop.jsonl": log_lines.to_bytes(testing.a_row(f"r-{next(count)}", experiment="exp-1", arm="new"))}), times)
    said = add(shell, LATE, code=code)
    assert len(joined_lines(shell)) == (code == 0)
    if code:
        assert said["error"] == "the log moved 3 times while the line was written, so nothing was written"


BASED = {"candidates": [{"name": "old", "base": True, "parts": {"model": "M"}},
                        {"name": "new", "parts": {"prompt": "v2"}}]}


@pytest.mark.parametrize("again", [
    {"name": "new", "parts": {"prompt": "v2", "model": "M"}}, {"name": "new", "parts": {"prompt": "v2"}},
    {"name": "old", "parts": {"model": "M"}, "base": True}, {"name": "old", "parts": {"model": "M"}, "base": None},
    {"name": "old", "parts": {"model": "M"}}])
def test_the_parts_that_are_inherited_may_be_stated_or_not(shell, again):
    """D3: what a candidate does not mention it has from the base, so both are the same candidate."""
    shell.define(testing.an_input(**BASED))
    before = shell.in_the_log
    assert add(shell, again)["written"] is False and shell.in_the_log == before


@pytest.mark.parametrize("given, message", [
    ({"name": "new", "parts": {"prompt": "v2", "model": "N"}}, 'parts.model is "M" in the log and "N" here'),
    ({"name": "new", "parts": {"prompt": "v2", "model": "M", "x": 1}}, "parts.x is left out in the log and 1 here"),
    ({"name": "new"}, "candidate 'new' is in experiment 'exp-1' already, with other parts"),
    ({"name": "new", "parts": {}}, "candidate 'new' is in experiment 'exp-1' already, with other parts"),
    ({"name": "old", "parts": {"model": "N"}, "base": True}, 'parts.model is "M" in the log and "N" here'),
    ({"name": "new", "parts": {"prompt": "v2"}, "base": True}, "candidate.base: a candidate that joins cannot be the"),
    ({"name": "late", "parts": {"prompt": "v2"}, "base": True}, "candidate.base: a candidate that joins cannot be the"),
])
def test_what_is_not_the_same_candidate_or_not_its_base_is_refused(shell, given, message):
    shell.define(testing.an_input(**BASED))
    before = shell.in_the_log
    assert message in add(shell, given, code=1)["error"] and shell.in_the_log == before


def test_a_line_the_log_refuses_is_told(shell, monkeypatch):
    shell.define(testing.an_input())
    refused = log_lines.AppendReport([log_lines.AppendItem("experiment", "e_1", "refused", "the disk is full")],
                                     False, "s")
    monkeypatch.setattr(shell.app.log, "append", lambda new, expect=None: refused)
    assert add(shell, LATE, code=1)["error"] == "the disk is full"


def test_the_file_of_a_candidate_is_one_of_the_input(shell):
    """What the input lists as a candidate can be added to another experiment, as it is."""
    listed = {"name": "late", "parts": {"prompt": "v4"}, "cost_hint_usd": 1}
    shell.define(testing.an_input(id="exp-2", candidates=[{"name": "old", "base": True}, listed]))
    shell.define(testing.an_input())
    add(shell, listed, "--experiment", "exp-1")
    pipeline.refresh(shell.app)
    one, two = (shell.app.store.experiment(i).candidate("late") for i in ("exp-1", "exp-2"))
    assert (one.parts, one.cost_hint_usd) == (two.parts, two.cost_hint_usd)


def test_it_is_in_show_and_in_the_design(shell):
    shell.define(testing.an_input())
    add(shell, {"name": "late", "parts": {"prompt": "v2"}})
    held = shell.json("experiment", "show", "exp-1")
    assert [(c["name"], c["joined"]) for c in held["candidates"]] == [("old", False), ("new", False), ("late", True)]
    assert held["design"]["pooled"] == [["new", "late"]]
    assert "identical_parts" in {w["code"] for w in held["warnings"]}
    assert "identical_parts" in {w["code"] for w in shell.json("next", "--experiment", "exp-1")["warnings"]}


def test_the_input_of_an_experiment_never_changes(shell):
    given = testing.an_input()
    shell.define(given)
    add(shell, LATE)
    assert found(shell).input == given and shell.define(given)["written"] is False
    assert experiments.read(json.loads(shell.app.log.attached(
        shell.define(given)["document"]))).names == ("old", "new")
