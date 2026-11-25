"""`experiment define --from`: a new experiment made from an old one."""

import copy
import dataclasses

import pytest

from loopmath.contracts import lines as log_lines
from loopmath.contracts import pipeline, prices, testing
from loopmath.contracts import experiment as experiments
from loopmath.contracts.builders import START
from loopmath.experiment import define

FULL = testing.an_input(
    tasks={"ids": ["t1", "t2", "t3"], "held_back": ["t3"], "ref": "set-a"}, held_back_use="last",
    candidates=[{"name": "old", "base": True, "parts": {"model": "m1"}, "cost_hint_usd": 0.5},
                {"name": "new", "parts": {"model": "m2", "tools": ["a"]}}],
    goal={"kind": "cheapest_within_margin", "score": "quality", "margin": 0.05}, budget={"usd": 40, "runs": 61},
    sure=0.9, min_runs=8, criteria={"tone": 2, "facts": 1}, task_weights={"t1": 2}, usd_per_point=3,
    usd_per_minute=1.5, seed=7, note={"who": ["us"]})


def read(shell, ident):
    pipeline.refresh(shell.app)
    return shell.app.store.experiment(ident)


def from_old(shell, changes=None, old="exp-1", new="exp-2", code=0):
    more = () if changes is None else ("--file", shell.file(changes))
    return shell.json("experiment", "define", "--from", old, "--id", new, *more, code=code)


def apart(found):
    """An experiment without what is its own whatever its input."""
    return dataclasses.replace(found, id="", digest="", at="", input={})


@pytest.mark.parametrize("given", [testing.an_input(), FULL], ids=["small", "full"])
def test_it_reads_back_equal_to_the_old_one(shell, given):
    shell.define(given)
    said = from_old(shell)
    old, new = read(shell, "exp-1"), read(shell, "exp-2")
    assert said["experiment"] == "exp-2" and said["written"] and said["from"] == "exp-1"
    assert apart(new) == apart(old) and new.input == {**given, "id": "exp-2"} and old.input == given
    assert (new.id, old.id) == ("exp-2", "exp-1")
    assert new.criteria == old.criteria == tuple((given.get("criteria") or {}).items()), "in their order"


CHANGES = {
    "candidates": [{"name": "old", "base": True, "parts": {"model": "m1"}},
                   {"name": "build-8", "parts": {"model": "m2"}}],
    "goal": {"kind": "best_under_cost", "score": "quality"},
    "tasks": {"ids": ["t1", "t2", "t4"], "held_back": ["t2", "t4"]},
    "budget": {"runs": 12},
    "sure": 0.8,
    "note": "the second build",
    "seed": 0,
}


@pytest.mark.parametrize("member", [*CHANGES, "all"])
def test_it_reads_back_equal_apart_from_the_changes(shell, member):
    shell.define(FULL)
    changes = copy.deepcopy(CHANGES if member == "all" else {member: CHANGES[member]})
    if member in ("tasks", "all"):
        changes["task_weights"] = None
    from_old(shell, changes)
    stated = {k: v for k, v in {**FULL, **changes, "id": "exp-2"}.items()}
    new = read(shell, "exp-2")
    assert new.input == stated
    assert apart(new) == apart(dataclasses.replace(experiments.read(experiments.from_input(stated)), at=new.at,
                                                   prices=new.prices))
    assert read(shell, "exp-1").input == FULL


def test_the_members_that_a_change_leaves_alone_are_those_of_the_old_one(shell):
    shell.define(FULL)
    from_old(shell, {"candidates": CHANGES["candidates"]})
    old, new = read(shell, "exp-1"), read(shell, "exp-2")
    assert new.names == ("old", "build-8")
    assert apart(dataclasses.replace(new, candidates=())) == apart(dataclasses.replace(old, candidates=()))


def test_a_member_with_null_goes_back_to_what_holds_when_it_is_not_stated(shell):
    shell.define(FULL)
    from_old(shell, {"budget": None, "sure": None, "task_weights": None})
    new = read(shell, "exp-2")
    assert new.sure is None and new.task_weights == () and "usd" not in {k for k, v in new.budget.items() if v}


def test_held_back_tasks_may_be_added(shell):
    shell.define(testing.an_input())
    from_old(shell, {"tasks": {"ids": ["t1", "t2", "t3"], "held_back": ["t2"]}, "held_back_use": "none"})
    held = shell.json("experiment", "show", "exp-2")
    assert held["tasks"] == {"ref": None, "search": ["t1", "t3"], "held_back": ["t2"], "held_back_use": "none"}
    assert "held back   1: t2; they are not used" in shell("experiment", "show", "exp-2").splitlines()


def test_the_text(shell):
    shell.define(testing.an_input())
    argv = ("experiment", "define", "--from", "exp-1", "--id", "exp 2")
    assert shell(*argv) == "exp 2 is defined, from exp-1; ask what to run with: next --experiment 'exp 2'\n"
    assert shell(*argv) == "exp 2 is defined already, from exp-1; ask what to run with: next --experiment 'exp 2'\n"


def test_what_the_old_one_has_beside_its_input_is_told(shell):
    """The new one is made from the input, and a candidate that joined is not in the input."""
    shell.define(testing.an_input())
    line = {"schema": "loopmath.log/0.1", "kind": "experiment", "experiment": "exp-1", "at": START}
    assert shell.app.log.append([
        {**line, "event": "candidate", "id": "e-2", "candidate": {"name": "late", "parts": {"prompt": "v9"}}},
        {**line, "event": "candidate", "id": "e-3", "candidate": {"name": "later"}},
        {**line, "event": "prior", "id": "e-4",
         "statement": {"about": "quality", "candidate": "new", "versus": "old", "value": 0, "sd": 0.1}}]).ok
    said = from_old(shell)
    assert said["left_out"] == {"candidates": ["late", "later"], "priors": 1}
    assert read(shell, "exp-2").names == ("old", "new") and read(shell, "exp-2").priors == ()
    out = shell("experiment", "define", "--from", "exp-1", "--id", "exp-2").splitlines()[1:]
    assert out == ["left out    candidate late, which joined exp-1 later; let it join with: experiment add",
                   "left out    candidate later, which joined exp-1 later; let it join with: experiment add",
                   "left out    1 prior stated for exp-1"]
    named = [*testing.an_input()["candidates"], {"name": "late", "parts": {"prompt": "v9"}}]
    assert from_old(shell, {"candidates": named}, new="exp-3")["left_out"]["candidates"] == ["later"]


def test_an_id_that_is_taken(shell):
    shell.define(testing.an_input())
    first = from_old(shell)
    before = shell.in_the_log
    assert from_old(shell) == {**first, "written": False}
    assert from_old(shell, new="exp-1")["written"] is False, "the old one, unchanged"
    said = from_old(shell, {"sure": 0.8}, code=1)
    assert said["error"] == ("experiment 'exp-2' is defined already, with another input: sure is left out in the log and "
                             "0.8 here")
    assert shell.in_the_log == before


WRONG = {
    "an unknown member": ({"gaol": 1}, "gaol: unknown member (did you mean 'goal'?)"),
    "a member that does not fit": ({"tasks": {"ids": ["t9"]}, "task_weights": {"t1": 2}}, "task_weights"),
    "another id": ({"id": "exp-9"}, 'id: the new experiment is "exp-2", and the changes say "exp-9"'),
    "an id that is no text": ({"id": ["exp-2"]}, 'id: the new experiment is "exp-2", and the changes say ["exp-2"]'),
    "half a character": ('{"note": "\\ud800"}', "note: text with half a character in it"),
    "half a character in the id": ('{"id": "\\ud800"}', "id: text with half a character in it"),
    "no object": ([], "the changes are a JSON object, with members of the input"),
    "not JSON": ("{", "is not JSON"),
}


@pytest.mark.parametrize("case", WRONG)
def test_what_is_refused_and_nothing_is_written(shell, case):
    changes, message = WRONG[case]
    shell.define(testing.an_input())
    before = shell.in_the_log
    assert message in from_old(shell, changes, code=1)["error"]
    assert shell.in_the_log == before


def test_the_same_id_in_the_changes_is_fine(shell):
    shell.define(testing.an_input())
    assert from_old(shell, {"id": "exp-2", "sure": 0.8})["written"]


def test_the_new_id_is_a_name(shell):
    shell.define(testing.an_input())
    assert "id: " in from_old(shell, new="a/b", code=1)["error"]
    assert "id: a name" in from_old(shell, new="", code=1)["error"]


def test_the_old_one_must_be_there(shell):
    assert "there is no experiment 'exp-1'" in from_old(shell, code=2)["error"]
    shell.define(testing.an_input())
    assert "did you mean 'exp-1'?" in from_old(shell, old="exp1", code=2)["error"]


def test_an_experiment_that_was_not_made_from_an_input(shell, monkeypatch):
    shell.define(testing.an_input())
    bare = dataclasses.replace(read(shell, "exp-1"), input={})
    monkeypatch.setattr(define, "source", lambda log, ident: (bare, log.stamp()))
    assert "was not made from an input file" in from_old(shell, code=1)["error"]


@pytest.mark.parametrize("argv, words", [
    ((), "give the input with --file FILE"), (("--from", "exp-1"), "--from ID and --id NEW go together"),
    (("--file", "f", "--id", "exp-2"), "--from ID and --id NEW go together"), (("--id", "exp-2"), "give the input")])
def test_flags_that_do_not_go_together(shell, argv, words):
    shell("experiment", "define", *argv, code=2)
    assert words in shell.err
    assert words in shell.json("experiment", "define", *argv, code=2)["error"]


def test_the_changes_may_come_from_standard_input(shell, monkeypatch):
    import io
    import sys

    shell.define(testing.an_input())
    monkeypatch.setattr(sys, "stdin", type("In", (), {"buffer": io.BytesIO(b'{"sure": 0.8}')})())
    assert shell.json("experiment", "define", "--from", "exp-1", "--id", "exp-2", "--file", "-")["written"]
    assert read(shell, "exp-2").sure == 0.8


def test_each_build_is_checked_against_the_same_frame(shell):
    """Three builds, one after the other, each in an experiment of its own from the first."""
    shell.define(FULL)
    for n in (2, 3):
        from_old(shell, {"candidates": [FULL["candidates"][0], {"name": f"build-{n}", "parts": {"model": f"m{n}"}}]},
                 old=f"exp-{n - 1}", new=f"exp-{n}")
    frames = [apart(dataclasses.replace(read(shell, f"exp-{n}"), candidates=())) for n in (1, 2, 3)]
    assert frames[0] == frames[1] == frames[2]
    assert [read(shell, f"exp-{n}").names[1] for n in (1, 2, 3)] == ["new", "build-2", "build-3"]


def waits_for(shell, given, ident, **more):
    """A define line of `given` in the log, with its document not here yet."""
    line, data = experiments.define_line(given, at="2026-01-01T00:00:00+00:00", prices=prices.load(shell.app.prices))
    shell.app.log.files["laptop.jsonl"] = log_lines.to_bytes({**line, **more})
    return data, line


def test_the_old_one_with_an_earlier_define_that_waits_is_refused(shell):
    """What it says is not here, and it holds when it comes: a clone made now would be of another input."""
    shell.define(testing.an_input(tasks={"ids": ["second"]}))
    data, line = waits_for(shell, testing.an_input(tasks={"ids": ["first"]}), "exp-1")
    before = shell.in_the_log
    said = from_old(shell, code=1)
    assert said["error"].startswith("experiment 'exp-1' has an earlier define line in the log, and what it says is not "
                                    "here") and line["document"]["sha256"] in said["error"]
    assert f"docs/{line['document']['sha256']}.json" in said["hint"] and shell.in_the_log == before
    shell.app.log.attach(data)
    assert from_old(shell)["written"] and read(shell, "exp-2").tasks == ("first",)


def test_a_later_define_that_waits_is_not_in_the_way(shell):
    """A later line never holds."""
    shell.define(testing.an_input(tasks={"ids": ["first"]}))
    waits_for(shell, testing.an_input(tasks={"ids": ["other"]}), "exp-1", at="2031-01-01T00:00:00+00:00")
    assert from_old(shell)["written"] and read(shell, "exp-2").tasks == ("first",)


def test_an_earlier_define_that_comes_while_the_new_one_is_made(shell, monkeypatch):
    """Nothing is written of a source that changed after it was read."""
    shell.define(testing.an_input(tasks={"ids": ["second"]}))
    given = testing.an_input(tasks={"ids": ["first"]})
    real, synced = shell.app.log.append, []

    def append(new, expect=None):
        if not synced:
            synced.append(1)
            data, _ = waits_for(shell, given, "exp-1")
            shell.app.log.attach(data)
        return real(new, expect)

    monkeypatch.setattr(shell.app.log, "append", append)
    said = from_old(shell)
    assert said["written"] and read(shell, "exp-2").tasks == ("first",) == read(shell, "exp-1").tasks
    assert from_old(shell) == {**said, "written": False}


def test_a_log_that_keeps_moving_ends_the_clone(shell, monkeypatch):
    shell.define(testing.an_input())
    real, count = shell.app.log.append, iter(range(99))

    def append(new, expect=None):
        shell.app.log.files["laptop.jsonl"] = log_lines.to_bytes(
            testing.a_row(f"r-{next(count)}", experiment="exp-1", arm="new"))
        return real(new, expect)

    monkeypatch.setattr(shell.app.log, "append", append)
    said = from_old(shell, code=4)
    assert said["error"] == "the log moved 3 times while the line was written, so nothing was written"
    assert read(shell, "exp-1") and "exp-2" not in {e.id for e in shell.app.store.experiments()}


def test_a_candidate_that_the_new_one_has_is_not_told_as_missing(shell):
    shell.define(testing.an_input())
    late = shell.file({"name": "late", "parts": {"prompt": "v9"}})
    shell.json("experiment", "add", "--file", late, "--experiment", "exp-1")
    assert from_old(shell)["left_out"]["candidates"] == ["late"]
    shell.json("experiment", "add", "--file", late, "--experiment", "exp-2")
    assert from_old(shell)["left_out"]["candidates"] == []
    out = shell("experiment", "define", "--from", "exp-1", "--id", "exp-2")
    assert out == "exp-2 is defined already, from exp-1; ask what to run with: next --experiment exp-2\n"
    assert shell.json("experiment", "show", "exp-2")["candidates"][-1]["name"] == "late"
