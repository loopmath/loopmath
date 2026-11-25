"""`experiment define`: what gets in and is read back, what is refused and in which words, and an id that is taken."""

import copy
import json
import re
import shlex

import pytest

from loopmath.contracts import experiment as experiments
from loopmath.contracts import lines, prices, testing
from loopmath.contracts.canon import canonical, sha256
from loopmath.contracts.interfaces import Design
from loopmath.experiment import define
from loopmath.ocp import conformance

LINEAR = [{"name": "quality", "scale": "linear", "range": [1, 5], "better": "higher"}]
GOALS = {
    "quality alone": {"kind": "best_under_cost"},
    "quality under a cap": {"kind": "best_under_cost", "score": "quality", "cost_cap_usd": 0.5},
    "cost within a margin": {"kind": "cheapest_within_margin", "margin": 0.4},
    "cost per accepted": {"kind": "cost_per_accepted", "accept_at": 4},
}
BASES = {"old": [{"name": "old", "base": True, "parts": {"model": "gpt-5.4"}}, {"name": "new"}],
         None: [{"name": "one"}, {"name": "two", "parts": {"prompt": "v3", "agent": "codex"}, "cost_hint_usd": 0.1}]}


def given(**more):
    return {"id": "exp-1", "tasks": {"ids": ["t1", "t2", "t3"], "held_back": ["t3"], "ref": "set-a"},
            "candidates": BASES["old"], "goal": GOALS["quality alone"], "scoring": LINEAR,
            "judges": [{"id": "j1", "by": "model", "score": "quality"}], **more}


def without(member, value):
    return {k: v for k, v in value.items() if k != member}


# What gets in.


@pytest.mark.parametrize("base", BASES)
@pytest.mark.parametrize("goal", GOALS)
def test_one_define_per_goal_is_read_back_with_nothing_lost(shell, goal, base):
    stated = given(goal=GOALS[goal], candidates=BASES[base], budget={"usd": 40, "runs": 61}, usd_per_point=2.5,
                   usd_per_minute=1, sure=0.9, min_runs=4, held_back_use="none", criteria={"tone": 1, "facts": 2.5},
                   task_weights={"t1": 3}, seed=7, note="made up")
    said = shell.define(stated)
    assert said["written"] and said["experiment"] == "exp-1"
    line, = shell.app.log.read(["experiment"])
    data = shell.app.log.attached(line["document"]["sha256"])
    assert said["line"] == line["id"] and said["document"] == line["document"]["sha256"] == sha256(data)
    assert lines.check_line(line) == [] and lines.check_attached(line, data) == []
    document = json.loads(data)
    assert [f for f in conformance.validate_doc(document) if f.level == "error"] == []

    found = experiments.read(document, [line])
    shell.json("experiment", "list")
    assert found == shell.app.store.experiment("exp-1")
    assert found.input == stated
    assert found == experiments.read(experiments.from_input(stated), [line]), "nothing is added by the command"
    assert (found.goal.kind, found.goal.score, found.goal.base) == (GOALS[goal]["kind"], "quality", base)
    assert found.goal.cost_cap_usd == GOALS[goal].get("cost_cap_usd")
    assert found.goal.margin == (0.1 if "margin" in GOALS[goal] else None)
    assert found.goal.accept_at == (0.75 if "accept_at" in GOALS[goal] else None)
    assert [(c.name, c.parts, c.base, c.cost_hint_usd) for c in found.candidates] == \
        [(c["name"], c.get("parts") or {}, bool(c.get("base")), c.get("cost_hint_usd")) for c in BASES[base]]
    assert (found.tasks, found.held_back) == (("t1", "t2"), ("t3",))
    assert found.budget == {"usd": 40, "runs": 61} and found.seed == 7
    assert not found.problems and not found.refused


def test_quality_alone_with_no_cap_is_accepted(shell):
    assert shell.define(given(goal={"kind": "best_under_cost"}))["written"]
    assert shell.json("next", "--experiment", "exp-1")["action"] == "run"


def test_the_least_input(shell):
    shell.define({"id": "e", "tasks": {"ids": ["t1"]}, "candidates": [{"name": "a"}], "goal": {"kind": "best_under_cost"},
                  "scoring": [{"name": "pass", "scale": "fraction"}]})
    shell.json("experiment", "list")
    found = shell.app.store.experiment("e")
    assert [(j.id, j.score) for j in found.judges] == [("outcome", "pass")]
    assert found.budget == {"usd": None, "runs": experiments.BLOCKS} and found.min_runs == experiments.MIN_RUNS


def test_the_line_has_the_digest_of_the_price_table_in_use(shell, tmp_path):
    shell.define(given())
    line, = shell.app.log.read(["experiment"])
    assert line["as_of"] == {"prices": prices.digest(prices.load()), "software": experiments.SOFTWARE}
    shell.app.prices = testing.dearer(tmp_path)
    shell.define(given(id="exp-2"))
    by_id = {x["experiment"]: x["as_of"]["prices"] for x in shell.app.log.read(["experiment"])}
    assert by_id["exp-2"] == prices.digest(prices.load(shell.app.prices)) != by_id["exp-1"]


def test_text_and_standard_input(shell, monkeypatch):
    import io
    from types import SimpleNamespace

    monkeypatch.setattr("sys.stdin", SimpleNamespace(buffer=io.BytesIO(json.dumps(given()).encode())))
    assert shell("experiment", "define", "--file", "-") == \
        "exp-1 is defined; ask what to run with: next --experiment exp-1\n"
    assert shell("experiment", "define", "--file", shell.file(given())) == \
        "exp-1 is defined already; ask what to run with: next --experiment exp-1\n"


@pytest.mark.parametrize("ident", ["exp-1", "quality trial", "it's", "$HOME; ls", 'a "b"', "caf\u00e9", "-x"])
def test_the_command_it_prints_can_be_run(shell, ident):
    said = shell("experiment", "define", "--file", shell.file(given(id=ident)))
    argv = shlex.split(said.partition("what to run with: ")[2])
    assert shell.json(*argv)["experiment"] == ident
    assert argv[0] == "next" and (argv[1:] == ["--experiment", ident] or argv[1:] == [f"--experiment={ident}"])


def test_a_stored_experiment_gives_a_new_one(shell):
    shell.define(given())
    kept = shell.json("experiment", "show", "exp-1")["input"]
    assert kept == given()
    assert shell.define({**kept, "id": "exp-2"})["written"]


# What is refused.


def changed(**more):
    return lambda: given(**more)


REFUSED = {
    "no goal": (lambda: without("goal", given()), "goal: an object"),
    "an unknown member": (changed(gaol={"kind": "x"}), "gaol: unknown member (did you mean 'goal'?)"),
    "an unknown member of the goal": (changed(goal={"kind": "cheapest_within_margin", "margni": 0.4}),
                                      "goal.margni: unknown member (did you mean 'margin'?)"),
    "an unknown member of a candidate": (changed(candidates=[{"name": "a", "prats": {}}]),
                                         "candidates.0.prats: unknown member (did you mean 'parts'?)"),
    "an unknown member of the tasks": (changed(tasks={"ids": ["t1"], "heldback": []}),
                                       "tasks.heldback: unknown member (did you mean 'held_back'?)"),
    "an unknown member of a score": (changed(scoring=[{**LINEAR[0], "bettr": "lower"}]),
                                     "scoring.0.bettr: unknown member (did you mean 'better'?)"),
    "an unknown member of a judge": (changed(judges=[{"id": "j", "scor": "quality"}]),
                                     "judges.0.scor: unknown member (did you mean 'score'?)"),
    "an unknown member of the budget": (changed(budget={"uds": 3}), "budget.uds: unknown member (did you mean 'usd'?)"),
    "an id that is a path": (changed(id="a/b"), "id: "),
    "a goal that is not there": (changed(goal={"kind": "best_under_costs"}), "did you mean 'best_under_cost'?"),
    "a score that is not there": (changed(goal={"kind": "best_under_cost", "score": "qualty"}),
                                  "goal.score: the name of a score in scoring, got 'qualty' (did you mean 'quality'?)"),
    "no margin": (changed(goal={"kind": "cheapest_within_margin"}), "goal.margin: how much quality may be given up"),
    "a margin under another goal": (changed(goal={"kind": "best_under_cost", "margin": 1}),
                                    "goal.margin: only a goal of kind cheapest_within_margin has it"),
    "nothing to accept at": (changed(goal={"kind": "cost_per_accepted"}), "goal.accept_at: the score from which"),
    "accepted off the scale": (changed(goal={"kind": "cost_per_accepted", "accept_at": 6}),
                               "goal.accept_at: a number from 1 to 5, in the units of the score"),
    "two bases": (changed(candidates=[{"name": "a", "base": True}, {"name": "b", "base": True}]),
                  "candidates: at most one is the base"),
    "a name twice": (changed(candidates=[{"name": "a"}, {"name": "a"}]), "candidates.1.name: 'a' is there twice"),
    "held back, and not a task": (changed(tasks={"ids": ["t1", "t2"], "held_back": ["t9"]}),
                                  "tasks.held_back: 't9' is not in tasks.ids"),
    "every task held back": (changed(tasks={"ids": ["t1"], "held_back": ["t1"]}), "at least one task is not held back"),
    "no range": (changed(scoring=[{"name": "quality", "scale": "linear"}]),
                 "scoring.0.range: a linear score needs a list of two numbers"),
    "no budget at all": (changed(budget={"usd": 0}), "budget.usd: a number of dollars above 0"),
    "not sure": (changed(sure=0.5), "sure: a number above 0.5 and below 1"),
    "several at once": (changed(sure=2, min_runs=0), "sure: a number above 0.5 and below 1; min_runs: a whole number"),
    "a list for a score": (changed(goal={"kind": "best_under_cost", "score": ["quality"]}),
                           "goal.score: the name of a score in scoring"),
    "an object for a judge's score": (changed(judges=[{"id": "j1", "score": {"name": "quality"}}]),
                                      "judges.0.score: the name of a score in scoring"),
    "task ids that are numbers": (changed(tasks={"ids": [1, 2]}, task_weights={"1": 2}),
                                  "tasks.ids.0: a task id is text, got 1; tasks.ids.1: a task id is text, got 2"),
    "half a character": (lambda: json.dumps(given()).replace('"t2"', '"t\\ud800"'),
                         "tasks.ids.1: text with half a character in it"),
    "half a character in a name": (lambda: json.dumps(given(note={"\udc00": 1})), "note.'\\udc00': text with half"),
    "a margin of 0": (changed(goal={"kind": "cheapest_within_margin", "margin": 0}),
                      "goal.margin: a margin of 0 cannot be used, because no number of runs can show that nothing at all "
                      "is lost. Write the most you would give up of the score for a lower cost, as a number above 0"),
    "a margin too small": (changed(goal={"kind": "cheapest_within_margin", "margin": 0.001}),
                           "goal.margin: a margin of 0.001 cannot be used, because it is so small a part of the range of "
                           "quality, 1 to 5, that no plan holds enough runs to check it. Write a larger one"),
    "a margin that is no number at all on 0 to 1": (changed(goal={"kind": "cheapest_within_margin", "margin": 5e-324}),
                                                    "goal.margin: a margin of 5e-324 cannot be used, because it is so"),
    "more dollars than can be added up": (changed(usd_per_point=1e15), "usd_per_point: 4000000000000000.0 is greater than"),
    "not an object": (lambda: [], "the input is a JSON object"),
    "not JSON": (lambda: "{", "is not JSON"),
    "a number that is none": (lambda: '{"seed": NaN}', "NaN is not a JSON number"),
}


@pytest.mark.parametrize("case", REFUSED)
def test_each_refusal_names_the_member_and_nothing_is_written(shell, case):
    made, message = REFUSED[case]
    before = shell.in_the_log
    said = shell.define(made(), code=1)
    assert said["schema"] == "loopmath.error/1" and message in said["error"]
    assert "$[" not in said["error"] and "flow" not in said["error"], "in the words of the input"
    shell("experiment", "define", "--file", shell.file(made()), code=1)
    assert shell.err.startswith("error: ")
    assert shell.in_the_log == before == ({}, {})


def test_text_that_cannot_be_printed_is_never_quoted(shell):
    said = shell.define(json.dumps(given(tasks={"ids": [{"\ud800": 1}]})), code=1)["error"]
    assert said == "tasks.ids.0.'\\ud800': text with half a character in it (a lone surrogate)"


def test_no_file_and_no_flag(shell):
    assert "there is no file" in shell.json("experiment", "define", "--file", shell.folder / "none", code=2)["error"]
    shell("experiment", "define", code=2)


@pytest.mark.parametrize("units, least", [([1, 5], 0.002197), ([0, 100], 0.05493), (None, 0.0005493)])
def test_a_small_margin_is_judged_in_the_units_of_the_score(shell, units, least):
    """The OCP check takes a margin from about 0.00055 of the range on, whatever the range is."""
    scoring = [{"name": "quality", "scale": "linear", "range": units} if units else
               {"name": "quality", "scale": "fraction"}]
    for margin, code in ((least * 0.97, 1), (least * 1.03, 0)):
        said = shell.define(given(id=f"e{code}", scoring=scoring, goal={"kind": "cheapest_within_margin",
                                                                       "margin": margin}), code=code)
        assert code == 0 or f"{json.dumps(margin)} cannot be used" in said["error"]
        assert code == 0 or (f"{units[0]} to {units[1]}" if units else "0 to 1") in said["error"]


PLACES = {
    "$['flow']['objective']['margin']": "goal.margin",
    "$['flow']['objective']['cost_cap_usd']": "goal.cost_cap_usd",
    "$['flow']['objective']['score']": "goal.score",
    "$['flow']['objective']": "goal",
    "$['flow']['acceptance_rule']['score']['target']": "goal.accept_at",
    "$['flow']['inputs']['ids'][1]": "tasks.ids.1",
    "$['flow']['inputs']['holdout'][0]": "tasks.held_back.0",
    "$['flow']['inputs']['ref']": "tasks.ref",
    "$['flow']['judges'][1]['id']": "judges.1.id",
    "$['flow']['judges'][1]['kind']": "judges.1.by",
    "$['flow']['judges'][1]['range']": "scoring.1.range",
    "$['flow']['judges'][0]['scale']": "scoring.0.scale",
    "$['flow']['judges']": "judges",
    "$['flow']['configuration']['components'][0]": "candidates",
    "$['flow']['id']": "id",
    "$['flow']['ext']['dev.loopmath.experiment']['budget']['usd']": "budget.usd",
    "$['flow']['ext']['dev.loopmath.experiment']": "the input",
    "$['flow']['digest']": "the input",
    "$['producer']['name']": "the input",
}


@pytest.mark.parametrize("place", PLACES)
def test_a_refusal_of_the_ocp_check_names_the_member_of_the_input(shell, monkeypatch, place):
    """Most of what the check refuses is told before, so its findings are planted here."""
    found = conformance._err("E215", place, "not so")
    monkeypatch.setattr(conformance, "validate_doc", lambda doc: [found])
    stated = given(scoring=[*LINEAR, {"name": "speed", "scale": "linear", "range": [0, 9]}],
                   goal={"kind": "best_under_cost", "score": "quality"},
                   judges=[{"id": "j1"}, {"id": "j2", "score": "speed"}])
    said = shell.define(stated, code=1)["error"]
    assert re.fullmatch(rf"{re.escape(PLACES[place])}: .*not so", said)
    shell.define(without("judges", stated), code=1)
    assert shell.in_the_log == ({}, {})


def test_a_judge_that_the_input_does_not_list_is_one_of_its_score(monkeypatch, shell):
    found = conformance._err("E214", "$['flow']['judges'][0]['range']", "not so")
    monkeypatch.setattr(conformance, "validate_doc", lambda doc: [found])
    assert shell.define(without("judges", given()), code=1)["error"] == "scoring.0.range: not so"


# An id that is taken.


def test_the_same_content_is_unchanged(shell):
    first = shell.define(given(task_weights={"t1": 2}))
    before = shell.in_the_log
    other_order = dict(reversed(given(task_weights={"t1": 2}).items()))
    for same in (given(task_weights={"t1": 2}), other_order, given(task_weights={"t1": 2.0})):
        again = shell.define(same)
        assert again == {**first, "written": False}
    assert shell.in_the_log == before


def test_the_same_content_under_another_loopmath_or_price_table_is_unchanged(shell, monkeypatch, tmp_path):
    first = shell.define(given())
    before = shell.in_the_log
    monkeypatch.setattr(experiments, "SOFTWARE", "9.9.9")
    shell.app.prices = testing.dearer(tmp_path)
    assert shell.define(given()) == {**first, "written": False}
    assert shell.in_the_log == before


DIFFERENT = {
    "a number": (changed(goal={"kind": "best_under_cost", "cost_cap_usd": 2}),
                 "goal.cost_cap_usd is left out in the log and 2 here"),
    "a part": (changed(candidates=[{"name": "old", "base": True, "parts": {"model": "m9"}}, {"name": "new"}]),
               'candidates.0.parts.model is "gpt-5.4" in the log and "m9" here'),
    "one more candidate": (changed(candidates=[*BASES["old"], {"name": "late"}]),
                           "candidates has 2 entries in the log and 3 here"),
    "another base": (changed(candidates=[{"name": "old", "parts": {"model": "gpt-5.4"}}, {"name": "new", "base": True}]),
                     "candidates.0.base is true in the log and left out here; "
                     "candidates.1.base is left out in the log and true here"),
    "another task": (changed(tasks={"ids": ["t1", "t4", "t3"], "held_back": ["t3"], "ref": "set-a"}),
                     'tasks.ids.1 is "t2" in the log and "t4" here'),
    "a truth for a number": (changed(note=True), "note is left out in the log and true here"),
    "a long text": (changed(note="x" * 200), 'note is left out in the log and "' + "x" * 56 + "... here"),
}


@pytest.mark.parametrize("case", DIFFERENT)
def test_other_content_is_refused_and_the_message_says_what_differs(shell, case):
    made, message = DIFFERENT[case]
    shell.define(given())
    before = shell.in_the_log
    said = shell.define(made(), code=1)
    assert said["error"] == f"experiment 'exp-1' is defined already, with another input: {message}"
    assert "id of its own" in said["hint"]
    assert shell.in_the_log == before


def test_many_differences_are_counted():
    before = {f"m{i}": i for i in range(9)}
    said = define.differences(before, {f"m{i}": i + 1 for i in range(9)})
    assert len(said) == 9
    assert define._first(said).endswith("m5 is 5 in the log and 6 here; and 3 differences more")
    assert define.differences(before, copy.deepcopy(before)) == []
    assert define.differences({"a": [1, True]}, {"a": [1.0, 1]}) == ["a.1 is true in the log and 1 here"]


def other_define(stated, at="2026-01-01T00:00:00+00:00"):
    return experiments.define_line(stated, at=at, prices=testing.table())


def test_a_define_line_that_waited_for_its_document_holds_when_it_comes(shell):
    line, _ = other_define(given())
    shell.app.log.files["laptop.jsonl"] = lines.to_bytes(line)
    assert shell.app.log.read(["experiment"]) == []
    said = shell.define(given())
    assert said["line"] == line["id"] and not said["written"]
    assert shell.app.log.read(["experiment"]) == [line]


def test_an_id_is_refused_while_an_earlier_define_line_of_it_waits_for_its_document(shell):
    """Defined here, it would change its tasks and its goal on the day that document arrives."""
    theirs = given(tasks={"ids": ["remote-task"]}, goal={"kind": "cost_per_accepted", "accept_at": 4})
    line, data = other_define(theirs)
    late, _ = other_define(given(note="a clock that is ahead"), "2999-01-01T00:00:00+00:00")
    shell.app.log.files["server.jsonl"] = lines.to_bytes(late)  # a later line never holds, so it keeps nothing out
    shell.app.log.files["laptop.jsonl"] = lines.to_bytes(line)
    before, sha = shell.in_the_log, line["document"]["sha256"]
    said = shell.define(given(), code=1)
    assert said["error"] == ("experiment 'exp-1' is in the log already, and what it says is not here: its define line of "
                             f"2026-01-01T00:00:00+00:00 waits for document {sha}")
    assert said["hint"] == (f"copy docs/{sha}.json from the log it was defined in, then define it again; or give the new "
                            "input an id of its own")
    assert shell.in_the_log == before, "nothing is written, and nothing is attached"
    assert shell.define(given(id="exp-2"))["written"], "another id is free"
    shell.app.log.attach(data)
    assert "is defined already, with another input" in shell.define(given(), code=1)["error"]
    assert shell.define(theirs)["line"] == line["id"]
    assert shell.json("experiment", "show", "exp-1")["tasks"]["search"] == ["remote-task"]


@pytest.mark.xfail(strict=True, reason="contracts: a member given twice")
def test_a_member_given_twice_is_refused(shell):
    """The reader of `cmd/common.py` is where it belongs, for every command."""
    text = json.dumps(given(budget={"usd": 10})).replace('"usd": 10', '"usd": 10, "usd": 100')
    before = shell.in_the_log
    assert json.loads(text)["budget"] == {"usd": 100}
    shell.define(text, code=1)
    assert shell.in_the_log == before


@pytest.mark.parametrize("same", [True, False])
def test_somebody_else_defines_it_in_between(shell, monkeypatch, same):
    line, data = other_define(given() if same else given(note="theirs"))
    real = shell.app.log.append

    def append(new, expect=None):
        shell.app.log.attach(data)
        shell.app.log.files["laptop.jsonl"] = lines.to_bytes(line)
        return real(new, expect)

    monkeypatch.setattr(shell.app.log, "append", append)
    said = shell.define(given(), code=0 if same else 1)
    assert said.get("written") is False if same else 'note is "theirs" in the log and left out here' in said["error"]
    assert shell.app.log.read(["experiment"]) == [line]


def test_of_two_machines_the_earlier_define_holds(shell):
    """Both are in the log, as after two logs are joined. The later one is refused, and is not what an input is held
    against."""
    for name, stated, at in (("b.jsonl", given(note="late"), "2026-02-01T00:00:00+00:00"),
                             ("a.jsonl", given(), "2026-01-01T00:00:00+00:00")):
        line, data = other_define(stated, at)
        shell.app.log.attach(data)
        shell.app.log.files[name] = lines.to_bytes(line)
    assert len(shell.app.log.read(["experiment"])) == 2
    assert shell.define(given())["written"] is False
    assert 'note is left out in the log and "late" here' in shell.define(given(note="late"), code=1)["error"]


def test_a_line_the_log_refuses_is_told(shell, monkeypatch):
    from loopmath.contracts.lines import AppendItem, AppendReport

    refused = AppendReport([AppendItem("experiment", "e_1", "refused", "the disk is full")], False, "s")
    monkeypatch.setattr(shell.app.log, "append", lambda new, expect=None: refused)
    assert shell.define(given(), code=1)["error"] == "the disk is full"


def test_the_design_of_what_was_defined(shell):
    shell.define(given(candidates=BASES[None]))
    shell.json("experiment", "list")
    design = shell.app.designer.design(shell.app.store.experiment("exp-1"), [])
    assert isinstance(design, Design) and design.parts["two"] == {"prompt": "v3", "agent": "codex"}
    assert canonical(dict(design.cost_hints)) == '{"two":0.1}'
