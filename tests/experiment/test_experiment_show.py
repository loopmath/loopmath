"""`experiment show` and `experiment list`: the goal in one sentence, the counts of runs, and the text from the payload."""

import json

import pytest

from loopmath.cmd.common import now
from loopmath.contracts import answers, builders, error_rates, goals, lines, pipeline, testing
from loopmath.contracts import experiment as experiments
from loopmath.contracts.builders import START
from loopmath.contracts.state import loop_state
from loopmath.experiment import show

BASE = [{"name": "old", "base": True}, {"name": "new"}]
NO_BASE = [{"name": "one"}, {"name": "two"}]
QUALITY = {"name": "quality", "scale": "linear", "range": [1, 5]}
ERRORS = {"name": "errors", "scale": "linear", "range": [0, 10], "better": "lower"}
PASS = {"name": "pass", "scale": "fraction"}


def an(goal, scoring=QUALITY, candidates=BASE, **more):
    return experiments.read(experiments.from_input(testing.an_input(
        goal=goal, scoring=[scoring], candidates=candidates, judges=[{"id": "j1"}], **more)))


# The goal in one sentence.

SENTENCES = [
    (({"kind": "best_under_cost"},), "a higher quality than old"),
    (({"kind": "best_under_cost"}, QUALITY, NO_BASE), "the highest quality"),
    (({"kind": "best_under_cost", "cost_cap_usd": 2},), "a higher quality than old at no more than 2 USD a run"),
    (({"kind": "best_under_cost", "cost_cap_usd": 1234567.89}, QUALITY, NO_BASE),
     "the highest quality at no more than 1234567.89 USD a run"),
    (({"kind": "cheapest_within_margin", "margin": 0.4},),
     "a lower cost than old, with quality at most 0.4 lower (on 1 to 5)"),
    (({"kind": "cheapest_within_margin", "margin": 0.4000001}, QUALITY, NO_BASE),
     "the lowest cost, with quality at most 0.4000001 below the highest (on 1 to 5)"),
    (({"kind": "cheapest_within_margin", "margin": 0.05}, PASS),
     "a lower cost than old, with pass at most 0.05 lower (on 0 to 1)"),
    (({"kind": "cost_per_accepted", "accept_at": 4},),
     "a lower cost for each accepted result than old; a run is accepted at quality 4 or more (on 1 to 5)"),
    (({"kind": "cost_per_accepted", "accept_at": 1}, PASS, NO_BASE),
     "the lowest cost for each accepted result; a run is accepted at pass 1 or more (on 0 to 1)"),
    (({"kind": "best_under_cost"}, ERRORS), "a higher quality in errors than old; for errors, lower is better"),
    (({"kind": "cheapest_within_margin", "margin": 1}, ERRORS),
     "a lower cost than old, with quality in errors at most 1 lower (on 0 to 10); for errors, lower is better"),
    (({"kind": "cost_per_accepted", "accept_at": 2}, ERRORS),
     "a lower cost for each accepted result than old; a run is accepted at errors 2 or less (on 0 to 10); "
     "for errors, lower is better"),
]


@pytest.mark.parametrize("given, words", SENTENCES)
def test_the_goal_in_one_sentence_with_the_numbers_as_written(given, words):
    assert show.goal_text(an(*given)) == f"The goal is {words}."


@pytest.mark.parametrize("given, words", SENTENCES)
def test_what_a_goal_means_is_said_in_one_place(monkeypatch, given, words):
    """The sentence is the one of `contracts.goals`, with other numbers in it."""
    monkeypatch.setattr(goals, "describe_goal", lambda found, written=None: "what the contracts say")
    assert show.goal_text(an(*given)).startswith("The goal is what the contracts say")


def test_the_goal_of_a_document_that_names_no_input():
    for stated, words in (({"kind": "cheapest_within_margin", "margin": 0.4}, "at most 0.1 lower (on 0 to 1)."),
                          ({"kind": "cost_per_accepted", "accept_at": 4}, "for each accepted result than old.")):
        doc = experiments.from_input(testing.an_input(goal=stated, scoring=[QUALITY]))
        doc["flow"]["ext"][experiments.EXPERIMENT_KEY]["input"] = {}
        doc["flow"]["digest"] = experiments.flow_digest(doc["flow"])
        assert show.goal_text(experiments.read(doc)).endswith(words)


# One experiment.

TRUTH = testing.a_truth(late=0.4, failed=0.2)


def played(shell, laps=3, **plan):
    """Define an experiment by the command, and make the runs of some answers of `next`."""
    plan = builders.Plan(id="tone-1", goal={"kind": "cheapest_within_margin", "margin": 0.4}, range=(1, 5),
                         held_back=("t3",), **plan)
    shell.define(builders.experiment_input(TRUTH, plan))
    minute = 1
    for _ in range(laps):
        for run in pipeline.next_answer(shell.app, "tone-1")["runs"]:
            assert shell.app.log.append(builders.draw_run(TRUTH, plan, run, 3, minute).lines).ok
            minute += 1
    return plan


def test_the_counts_are_those_of_the_state(shell):
    played(shell, budget={"runs": 61, "usd": 40})
    key = {"experiment": "tone-1", "pair": "t1#1"}
    more = [testing.a_row("stray", arm="box", **key), testing.a_row("twice", arm="new", **key),
            testing.a_row("off", arm="new", task_id="t9", experiment="tone-1", pair="t9#1")]
    assert shell.app.log.append(more).ok
    held = shell.json("experiment", "show", "tone-1")
    found = shell.app.store.experiment("tone-1")
    state = loop_state(shell.app.store, found)
    runs = held["runs"]
    assert runs["made"] == state.made() > 10 and runs["waiting"] == len(state.waiting()) > 0
    assert runs["scored"] + runs["waiting"] == runs["own_runs"] == len(state.filler)
    assert runs["failed"] + runs["replaced"] == state.count("failed") + state.count("replaced") > 0
    assert (runs["undeclared"], runs["extra"], runs["not used"], runs["not_asked_runs"]) == (1, 1, 1, 3)
    assert [c["own_runs"] for c in held["candidates"]] == \
        [sum(state.runs[r].arm == n for r in state.filler.values()) for n in ("old", "new")]
    answer = shell.json("next", "--experiment", "tone-1")
    assert {w: runs[w] for w in runs if w in answer["rests_on"]} == \
        {w: n for w, n in answer["rests_on"].items() if w != "candidates"}
    assert held["spent"] == answer["spent"] and held["left"] == answer["budget"] and held["as_of"] == answer["as_of"]
    assert {w["code"] for w in held["warnings"]} >= {"candidate_not_listed", "task_not_listed", "run_not_asked"}


def test_runs_that_are_taken_and_not_here_yet(shell):
    played(shell, laps=0)
    answer = shell.json("next", "--experiment", "tone-1")
    line = answers.take_line(answer, by="ana", at=now(), now=shell.app.store.as_of, writer=shell.app.log.writer)
    assert shell.app.log.append([line]).ok and len(line["runs"]) > 2
    held = shell.json("experiment", "show", "tone-1")
    assert held["runs"]["handed_out"] == held["runs"]["made"] == len(line["runs"])
    assert f"{len(line['runs'])} not here yet" in shell("experiment", "show", "tone-1")


def test_the_warnings_are_those_of_next_and_not_another_experiments(shell):
    for ident in ("exp-1", "exp-2"):
        shell.define(testing.an_input(id=ident))
    key = {"experiment": "exp-1", "arm": "old", "pair": "t1#1"}
    again = [testing.a_row("r-1", **key), testing.a_row("r-2", replaces="r-1", **key)]  # r-1 did not fail
    assert shell.app.log.append(again).ok
    shell.app.log.files["b.jsonl"] = b"{not a line"
    said = {i: [w["code"] for w in shell.json("experiment", "show", i)["warnings"]] for i in ("exp-1", "exp-2")}
    assert "torn_line" in said["exp-1"] and said["exp-2"] == ["torn_line"] and len(said["exp-1"]) > 2
    for ident in said:
        answered = {w["code"] for w in shell.json("next", "--experiment", ident)["warnings"]}
        assert set(said[ident]) == answered - {"prior_only"}, "that one is the engine's"


def test_other_prices_than_those_of_the_define_line_are_told(shell, tmp_path):
    """Dollars worked out from tokens are in the prices of now, so what is spent moves with them."""
    shell.define(testing.an_input(budget={"usd": 60}))
    row = testing.a_row("r-1", experiment="exp-1", arm="old", pair="t1#1", model="gpt-5.6-sol",
                        cost={"tokens": {"input": 1_000_000}})
    assert shell.app.log.append([row]).ok
    before = shell.json("experiment", "show", "exp-1")
    shell.app.prices = testing.dearer(tmp_path)
    after = shell.json("experiment", "show", "exp-1")
    answer = shell.json("next", "--experiment", "exp-1")
    assert not [w for w in before["warnings"] if w["code"] == "prices_changed"]
    assert [w for w in after["warnings"] if w["code"] == "prices_changed"] == \
        [w for w in answer["warnings"] if w["code"] == "prices_changed"] != []
    assert after["spent"]["runs_usd"] == pytest.approx(3 * before["spent"]["runs_usd"]) and before["spent"]["runs_usd"] > 0
    assert after["left"]["usd_left"] < before["left"]["usd_left"]
    assert "the price table is not the one this experiment was defined with" in shell("experiment", "show", "exp-1")


@pytest.mark.parametrize("candidates, said", [
    (BASE, "verdict     needs to be 0.95 sure, and 6 runs of its own for the candidate it names and for the base"),
    (NO_BASE, "verdict     needs to be 0.95 sure, and 6 runs of its own for the candidate it names"),
])
def test_the_runs_a_verdict_needs_are_not_those_of_every_candidate(shell, candidates, said):
    shell.define(testing.an_input(candidates=[*candidates, {"name": "third"}], sure=0.95, min_runs=6))
    out = shell("experiment", "show", "exp-1")
    assert said in out.splitlines()
    assert "each candidate" not in [x for x in out.splitlines() if x.startswith("verdict")][0]


def test_what_was_defined_is_shown(shell):
    plan = played(shell, laps=0, budget={"runs": 61, "usd": 40})
    held = shell.json("experiment", "show", "tone-1")
    assert held["schema"] == "loopmath.experiment_show/1" and held["experiment"] == "tone-1"
    assert held["input"] == builders.experiment_input(TRUTH, plan)
    assert held["tasks"] == {"ref": None, "search": ["t1", "t2"], "held_back": ["t3"], "held_back_use": "last"}
    assert [(c["name"], c["base"], c["parts"]) for c in held["candidates"]] == \
        [("old", True, {}), ("new", False, {"prompt": "v2"})]
    assert held["budget"] == {"runs": 61, "usd": 40} and held["planned"] == {"runs": 61, "for_each": 30, "over": 1}
    assert held["runs"]["made"] == 0 and held["min_runs"] == 6
    found = shell.app.store.experiment("tone-1")  # no sure stated and no stop: the line is not one number
    assert (held["sure"], held["sure_least"], held["looks"], held["line_from"]) == \
        (None, goals.line_for(found, goals.Looks(1, 1)), None, "table")


def test_with_a_decision_in_force_the_line_is_the_one_next_answers_with(shell):
    """`next` answers with the line and the looks of the stop that the decision in force acted on, and so does `experiment
    show`. That line was read for the looks the policy planned (the fake one plans one), and not for the most looks the
    table holds."""
    plan = builders.Plan(id="line-1")
    stop = testing.play(shell.app, testing.a_truth(), plan)
    assert stop["action"] == "stop" and stop["stop"]["looks"] == {"nth": 1, "planned": 1}
    act = answers.act_line("adopt", stop, by="ana", at=now(), now=shell.app.store.as_of, candidate="new")
    assert shell.app.log.append([act]).ok
    held, answer = shell.json("experiment", "show", "line-1"), shell.json("next", "--experiment", "line-1")
    assert held["sure"] == answer["stop"]["line"] == stop["stop"]["line"]
    assert held["sure"] != goals.line_for(shell.app.store.experiment("line-1"))  # the line of the most looks
    assert held["looks"] == answer["stop"]["looks"] == stop["stop"]["looks"] and held["line_from"] == "stop"
    assert "  line      that of the stop the decision in force acted on, read at look 1 of 1 planned" in \
        shell("experiment", "show", "line-1").splitlines()


def test_a_stop_in_force_comes_before_the_sure_an_earlier_definition_states(make_shell, tmp_path):
    """Two logs define one experiment: the earlier states 0.9, the later 0.98, and in the later log the user kept the
    base on a stop that needed 0.98. Read together, the earlier definition governs, and `next` still answers with the
    line of the stop the decision acted on; so does `experiment show`."""
    shell = make_shell(log="real", store="real")
    one, two = (shell.app.at(tmp_path / name) for name in ("one", "two"))
    testing.define(one, testing.a_truth(), builders.Plan(id="two-logs", more={"sure": 0.9}, start="2026-10-31T00:00:00+00:00"))
    stop = testing.play(two, testing.a_truth(), builders.Plan(id="two-logs", more={"sure": 0.98}))
    assert (stop["action"], stop["stop"]["line"], stop["stop"]["looks"]) == ("stop", 0.98, {"nth": 1, "planned": 1})
    shell.app = two
    shell("next", "act", "--did", "keep", "--by", "ana", "--answer", shell.file(stop))
    shell.app = shell.app.at(tmp_path / "both", [*one.folders(), *two.folders()])
    held, answer = shell.json("experiment", "show", "two-logs"), shell.json("next", "--experiment", "two-logs")
    assert shell.app.store.experiment("two-logs").sure == 0.9  # the earlier definition governs
    assert (answer["action"], answer["stop"]["line"], answer["stop"]["looks"]) == ("stop", 0.98, {"nth": 1, "planned": 1})
    assert (held["sure"], held["sure_least"], held["looks"], held["line_from"]) == \
        (0.98, None, {"nth": 1, "planned": 1}, "stop")
    assert "  line      that of the stop the decision in force acted on, read at look 1 of 1 planned" in \
        shell("experiment", "show", "two-logs").splitlines()


@pytest.mark.parametrize("sure, said", [
    (None, "the table's line at 16 looks, the most it holds, which next states for a decision in force that acted on "
           "no stop"),
    (0.9, "the experiment's own, which next states for a decision in force that acted on no stop"),
])
def test_a_decision_on_an_answer_that_was_no_stop_has_the_line_next_states(shell, sure, said):
    """The user kept the base on the first answer, which said to run. `next` answers with a stop that holds
    `goals.line_for` with no looks: for two candidates and no `sure` stated, the line of the most looks the table holds.
    `experiment show` shows that line, and not the line of an open experiment."""
    shell.define(testing.an_input(**({} if sure is None else {"sure": sure})))
    answer = shell.json("next", "--experiment", "exp-1")
    assert answer["action"] == "run"
    shell("next", "act", "--did", "keep", "--by", "ana", "--answer", shell.file(answer))
    held, after = shell.json("experiment", "show", "exp-1"), shell.json("next", "--experiment", "exp-1")
    assert (after["action"], after["stop"]["line"], after["stop"]["looks"]) == \
        ("stop", goals.line_for(shell.app.store.experiment("exp-1")), None)
    assert after["stop"]["line"] == (0.9868 if sure is None else sure)
    assert (held["sure"], held["sure_least"], held["looks"], held["line_from"]) == \
        (after["stop"]["line"], None, None, "decision")
    assert f"  line      {said}" in shell("experiment", "show", "exp-1").splitlines()


def test_with_no_stop_the_line_is_not_one_number(shell):
    """With no `sure` stated and no stop in force, the table of error rates sets the line by the looks `next` plans,
    which `experiment show` cannot know: it states no one number, but the line at one look as the least, and says that
    it rises with the looks."""
    shell.define(testing.an_input())
    held, found = shell.json("experiment", "show", "exp-1"), shell.app.store.experiment("exp-1")
    assert (held["sure"], held["sure_least"], held["looks"], held["line_from"]) == (None, 0.95, None, "table")
    assert held["sure_least"] == goals.line_for(found, goals.Looks(1, 1)) < goals.line_for(found)
    out = shell("experiment", "show", "exp-1").splitlines()
    assert [x for x in out if x.startswith("verdict")][0].startswith(
        "verdict     needs to be as sure as the table of error rates says for the looks next plans, and 6 runs")
    assert "  line      at least 0.95, the line at one look; it rises with the looks next plans, and its stop states " \
        "the line and the looks" in out


def test_a_stated_sure_is_the_line_for_every_look(shell):
    shell.define(testing.an_input(sure=0.9))
    held = shell.json("experiment", "show", "exp-1")
    assert (held["sure"], held["sure_least"], held["looks"], held["line_from"]) == (0.9, None, None, "stated")
    out = shell("experiment", "show", "exp-1").splitlines()
    assert [x for x in out if x.startswith("verdict")][0].startswith("verdict     needs to be 0.9 sure, and")
    assert "  line      the experiment states it, for every look" in out


@pytest.mark.parametrize("goal", sorted(error_rates.LINES))
def test_the_line_at_one_look_is_the_least_and_rises_with_the_looks(goal):
    """What the text says of the table's line, for every goal and number of candidates, at the error rate the contract
    reads."""
    for candidates in range(2, 2 * error_rates.CANDIDATES[-1]):
        lines = [error_rates.line(goal, candidates, planned) for planned in range(1, 2 * error_rates.LOOKS[-1] + 1)]
        assert lines == sorted(lines) and lines[0] < lines[-1], (goal, candidates)


def test_the_text(shell):
    played(shell, laps=1, budget={"runs": 61, "usd": 40})
    text = shell("experiment", "show", "tone-1")
    for line in ("goal        The goal is a lower cost than old, with quality at most 0.4 lower (on 1 to 5).",
                 "score       quality: linear, 1 to 5, higher is better", "judge       j1 (model) gives quality",
                 "tasks       2: t1, t2", "held back   1: t3; the winner is checked on them last",
                 "candidate   old (base)", "candidate   new: prompt=v2",
                 "budget      40 USD or 61 runs, whichever is reached first",
                 "planned     61 runs, 30 for each of 2 candidates and 1 more"):
        assert line in text.splitlines()
    assert text == show.text(shell.json("experiment", "show", "tone-1")) + "\n", "the text is made from the payload"


@pytest.mark.parametrize("budget, said", [(None, "none is stated"), ({"usd": 12.5}, "12.5 USD"), ({"runs": 9}, "9 runs"),
                                          ({"usd": None, "runs": 9}, "9 runs")])
def test_the_budget_and_the_planned_size(shell, budget, said):
    shell.define(testing.an_input(**({} if budget is None else {"budget": budget})))
    text = shell("experiment", "show", "exp-1").splitlines()
    assert f"budget      {said}" in text
    runs = (budget or {}).get("runs") or 60
    assert f"planned     {runs} runs, {runs // 2} for each of 2 candidates" + (" and 1 more" if runs == 9 else "") in text


def test_a_candidate_that_joined_a_hint_and_parts_of_every_kind(shell):
    parts = {"prompt": "one\ntwo", "tools": ["a", "b"], "deep": {"x": 1.5}, "on": True, "long": "y" * 100}
    shell.define(testing.an_input(candidates=[{"name": "old", "base": True, "cost_hint_usd": 0.25},
                                              {"name": "new", "parts": parts}]))
    line = {"schema": "loopmath.log/0.1", "kind": "experiment", "event": "candidate", "experiment": "exp-1", "id": "e_2",
            "candidate": {"name": "late"}, "at": "2026-12-01T00:00:00+00:00"}
    assert shell.app.log.append([line]).ok
    text = shell("experiment", "show", "exp-1").splitlines()
    assert "candidate   old (base): a run may cost 0.25 USD" in text and "candidate   late (joined later)" in text
    assert "planned     60 runs, 20 for each of 3 candidates" in text
    assert f'candidate   new: deep={{"x": 1.5}}, long={"y" * 57}..., on=true, prompt="one\\ntwo", tools=["a", "b"]' in text
    assert shell.json("experiment", "show", "exp-1")["candidates"][1]["parts"] == parts


def test_many_tasks_are_cut_in_the_text_alone(shell):
    ids = [f"t{i}" for i in range(20)]
    shell.define(testing.an_input(tasks={"ids": ids, "held_back": ids[:2], "ref": "set"}, held_back_use="none"))
    text = shell("experiment", "show", "exp-1").splitlines()
    assert f"tasks       18: {', '.join(ids[2:10])} and 10 more" in text
    assert "held back   2: t0, t1; they are not used" in text
    assert shell.json("experiment", "show", "exp-1")["tasks"]["search"] == ids[2:]


def test_show_and_list_make_no_belief_and_write_nothing(make_shell):
    def no_engine(*given):
        raise AssertionError("no belief is needed")

    shell = make_shell(engine=no_engine, policy=no_engine, scorer=no_engine, describer=no_engine)
    shell.define(testing.an_input())
    assert shell.app.log.append([testing.a_row("r-1", experiment="exp-1", arm="old", pair="t1#1")]).ok
    before = shell.in_the_log
    for argv in (("show", "exp-1"), ("list",)):
        shell("experiment", *argv)
        shell.json("experiment", *argv)
    assert shell.in_the_log == before


def test_an_experiment_that_is_not_there(shell):
    assert "there is no experiment 'exp-1'" in shell.json("experiment", "show", "exp-1", code=2)["error"]
    shell.define(testing.an_input())
    said = shell.json("experiment", "show", "exp1", code=2)
    assert said["schema"] == "loopmath.error/1" and "did you mean 'exp-1'?" in said["error"]
    shell("experiment", "show", code=2)


# Every experiment.


def test_list_is_empty(shell):
    assert "no experiment; define one with: experiment define --file FILE" in shell("experiment", "list")
    held = shell.json("experiment", "list")
    assert held["schema"] == "loopmath.experiment_list/1" and held["experiments"] == [] and held["warnings"] == []


def test_list(shell):
    played(shell, laps=1)
    shell.define(testing.an_input(id="a-first", candidates=NO_BASE, budget={"runs": 7}))
    held = shell.json("experiment", "list")
    first, second = held["experiments"]
    assert (first["experiment"], first["base"], first["candidates"], first["planned"]) == \
        ("a-first", None, ["one", "two"], 7)
    one = shell.json("experiment", "show", "tone-1")
    assert (second["made"], second["scored"], second["goal"], second["at"]) == \
        (one["runs"]["made"], one["runs"]["scored"], one["goal"], one["at"])
    assert (second["tasks"], second["held_back"], second["base"]) == (2, 1, "old")
    text = shell("experiment", "list")
    assert "a-first  2 candidates, 2 tasks, 0 of 7 runs made, 0 scored\n  The goal is the highest quality.\n" in text
    assert "tone-1  2 candidates, 2 tasks and 1 held back, " in text
    assert text == show.list_text(held) + "\n"


def test_list_says_what_was_refused_and_what_waits(shell):
    shell.define(testing.an_input())
    later, data = experiments.define_line(testing.an_input(note="late"), at="2027-01-01T00:00:00+00:00",
                                          prices=testing.table())
    shell.app.log.attach(data)
    waits, _ = experiments.define_line(testing.an_input(id="away"), at=START, prices=testing.table())
    shell.app.log.files["b.jsonl"] = lines.to_bytes(later) + lines.to_bytes(waits)
    held = shell.json("experiment", "list")
    assert [x["experiment"] for x in held["experiments"]] == ["exp-1"]
    said = json.dumps(held["warnings"])
    assert "defined already" in said and waits["id"] in said
    assert shell("experiment", "list").count("warning     ") == 2


# The design.


PARTS = [{"name": "old", "base": True, "parts": {"model": "m1", "prompt": "a", "tools": "none", "check": 1}},
         {"name": "new", "parts": {"prompt": "b", "tools": "web"}},
         {"name": "twin", "parts": {"prompt": "b", "tools": "web"}},
         {"name": "m2", "parts": {"model": "m2"}}, {"name": "both", "parts": {"model": "m2", "check": 2}},
         {"name": "more", "parts": {"model": "m2", "check": 2, "prompt": "b", "tools": "web"}}, {"name": "box"}]


def test_the_design_is_shown(shell):
    shell.define(testing.an_input(candidates=PARTS))
    rows = [testing.a_row(f"r-{arm}", experiment="exp-1", arm=arm, pair="t1#1") for arm in ("old", "stray", "failed")]
    rows[2]["status"] = "failed"
    assert shell.app.log.append(rows).ok
    held = shell.json("experiment", "show", "exp-1")
    assert held["design"] == {
        "pooled": [["new", "twin"]], "not_listed": ["stray"],
        "columns": ["check=2", "model=m2", "prompt=b + tools=web"],
        "merged": [{"parts": ["prompt=b", "tools=web"], "why": "they always change together"},
                   {"parts": ["check=2", "check=2 & model=m2"], "why": "they mark the same candidates"}],
        "known_spread": ["model"]}
    text = shell("experiment", "show", "exp-1").splitlines()
    for line in ("design      3 columns for the parts: check=2, model=m2, prompt=b + tools=web",
                 "  pooled    new, twin: they have the same parts",
                 "  merged    prompt=b, tools=web: they always change together",
                 "  merged    check=2, check=2 & model=m2: they mark the same candidates",
                 "warning     candidates new and twin have the same parts, so their runs are pooled",
                 "warning     parts prompt and tools always change together, so they are fitted as one term"):
        assert line in text
    assert "\n".join(text) == show.text(held)


def test_the_design_that_is_shown_is_the_one_that_is_fitted(shell):
    shell.define(testing.an_input(candidates=PARTS))
    assert shell.app.log.append([testing.a_row("r-1", experiment="exp-1", arm="stray", pair="t1#1")]).ok
    held, seen = shell.json("experiment", "show", "exp-1"), pipeline.look(shell.app, "exp-1")
    assert held["design"]["columns"] == list(seen.design.columns)
    assert held["design"]["not_listed"] == [k for k in seen.design.keys if k not in seen.experiment.names] == ["stray"]
    assert {w["code"] for w in held["warnings"]} >= {w["code"] for w in seen.design.warnings} != set()


def test_a_design_with_no_parts(shell):
    shell.define(testing.an_input(candidates=BASE))
    text = shell("experiment", "show", "exp-1").splitlines()
    assert "design      no part is fitted; each candidate stands for itself" in text
    assert not any(line.startswith(("  pooled", "  merged")) for line in text)
    assert shell.json("experiment", "show", "exp-1")["design"] == {
        "pooled": [], "not_listed": [], "columns": [], "merged": [], "known_spread": []}


def test_much_that_was_merged_is_cut_in_the_text_alone(shell):
    parts = {f"p{i:02}": 1 for i in range(12)}
    late = [{"name": f"c{i}", "parts": {f"p{i:02}": 2, f"q{i:02}": 2}} for i in range(12)]
    shell.define(testing.an_input(candidates=[{"name": "old", "base": True, "parts": parts}, *late]))
    text = shell("experiment", "show", "exp-1").splitlines()
    assert "design      12 columns for the parts: " + ", ".join(f"p{i:02}=2 + q{i:02}=2" for i in range(8)) + \
        " and 4 more" in text
    assert sum(line.startswith("  merged    p") for line in text) == 8 and "  merged    and 4 more" in text
    held = shell.json("experiment", "show", "exp-1")
    assert len(held["design"]["merged"]) == len(held["design"]["columns"]) == 12


def test_held_back_tasks_are_in_no_count_of_the_search(shell):
    """They are shown by name and by how they are used, whatever the design is."""
    for use, words in (("last", "the winner is checked on them last"), ("none", "they are not used")):
        ident = f"e-{use}"
        shell.define(testing.an_input(id=ident, candidates=PARTS, held_back_use=use,
                                      tasks={"ids": ["t1", "t2", "t3"], "held_back": ["t2", "t3"]}))
        text = shell("experiment", "show", ident).splitlines()
        assert "tasks       1: t1" in text and f"held back   2: t2, t3; {words}" in text
        assert shell.json("experiment", "show", ident)["tasks"]["search"] == ["t1"]
