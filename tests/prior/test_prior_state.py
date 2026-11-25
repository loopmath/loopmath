"""`prior state`: one statement, from the customer's units to a line and into the belief."""

import pytest
from prior_shell import Pooling, Shell

from loopmath.contracts import goals, pipeline, testing
from loopmath.prior import state

LINEAR = [{"name": "quality", "scale": "linear", "range": [1, 5]}]
ERRORS = [{"name": "quality", "scale": "linear", "range": [0, 10], "better": "lower"}]


def quality(**more):
    return {"scoring": [{"name": "quality", "scale": "fraction", **more}]}


@pytest.mark.parametrize(("more", "value", "sd", "versus", "held"), [
    ({}, 0.6, 0.1, None, (0.6, 0.1)),
    ({}, -0.2, 0.1, "old", (-0.2, 0.1)),
    ({"scoring": LINEAR}, 4, 0.4, None, (0.75, 0.1)),
    ({"scoring": LINEAR}, -1, 0.4, "old", (-0.25, 0.1)),
    ({"scoring": ERRORS}, 2, 1, None, (0.8, 0.1)),
    ({"scoring": ERRORS}, -2, 1, "old", (0.2, 0.1)),  # two errors fewer is better
    ({"scoring": ERRORS}, 0, 1, "old", (0.0, 0.1)),
])
def test_a_quality_is_held_on_0_to_1_and_higher_is_better(shell, more, value, sd, versus, held):
    shell.define(**more)
    done = shell.state("quality", "new", value, sd, *(("--versus", versus) if versus else ()))
    (line,), (got,) = shell.lines, shell.statements
    assert done["written"] and done["statement"]["line"] == line["id"]
    assert (got["candidate"], got["versus"]) == ("new", versus)
    assert (got["value"], got["sd"]) == pytest.approx(held) and str(got["value"]) != "-0.0"
    assert got["source"]["kind"] == "stated"
    wrote = {"score": "quality", "value": value, "sd": sd, "range": [0, 10] if more["scoring"] is ERRORS else [1, 5],
             "better": "lower" if more["scoring"] is ERRORS else "higher"} if more else None
    assert got["source"].get("given") == wrote


def test_under_cost_per_accepted_a_quality_is_the_share_that_is_accepted(shell):
    shell.define(scoring=LINEAR, goal={"kind": "cost_per_accepted", "score": "quality", "accept_at": 4})
    shell.state("quality", "new", 0.7, 0.1)
    assert (shell.statements[0]["value"], shell.statements[0]["sd"]) == (0.7, 0.1)
    assert "between 0 and 1" in shell.state("quality", "new", 4, 0.1, code=1)["error"]


@pytest.mark.parametrize(("value", "versus"), [(2, None), (0, None), (-0.5, "old"), (12.5, "old")])
def test_a_cost_is_in_dollars_of_a_run(defined, value, versus):
    defined.state("cost", "new", value, 0.5, *(("--versus", versus) if versus else ()))
    (got,) = defined.statements
    assert (got["about"], got["value"], got["sd"], got["versus"]) == ("cost", value, 0.5, versus)
    assert "cost of new" in defined("prior", "show")


@pytest.mark.parametrize(("argv", "why"), [
    (("quality", "nwe", 0.5, 0.1), "candidate: 'nwe' is not a candidate of experiment 'exp-1' (did you mean 'new'?)"),
    (("quality", "new", 0.5, 0.1, "--versus", "odl"), "versus: 'odl' is not a candidate"),
    (("quality", "new", 0.5, 0.1, "--versus", "new"), "versus: the candidate itself"),
    (("quality", "new", 1.5, 0.1), "value: the quality lies between 0 and 1 here, got 1.5"),
    (("quality", "new", -0.1, 0.1), "value: the quality lies between 0 and 1 here, got -0.1"),
    (("quality", "new", 1.5, 0.1, "--versus", "old"), "value: a difference in quality lies between -1 and 1 here"),
    (("quality", "new", 0.5, 0), "sd: a number above 0 is required"),
    (("quality", "new", 0.5, -1), "sd: a number above 0 is required"),
    (("quality", "new", 0.5, "much"), "--sd: 'much' is not a number"),
    (("quality", "new", "NaN", 0.1), "--value: 'NaN' is not a number"),
    (("quality", "new", "true", 0.1), "--value: 'true' is not a number"),
    (("quality", "new", "1e999", 0.1), "--value: '1e999' is not a number"),
    (("quality", "new", "9" * 400, 0.1), "is not a number"),
    (("cost", "new", -1, 0.1), "value: the dollars of a run, 0 or more, got -1"),
    (("cost", "new", 1e16, 0.1, "--versus", "old"), "value: the dollars of a run, got 1e+16"),
    (("quality", "new", 0.5, 0.1, "--by", "a\nb"), "--by: a text of one line is required"),
    (("quality", "new", 0.5, 0.1, "--why", " "), "--why: a text of one line is required"),
    (("quality", "new", 0.5, 0.1, "--why", "\udcff"), "--why: a text of one line is required"),
])
def test_what_cannot_be_stated_is_named_and_nothing_is_written(defined, argv, why):
    assert why in defined.state(*argv, code=1)["error"]
    assert defined.lines == []


def test_a_sd_that_is_nothing_on_0_to_1_is_refused(shell):
    shell.define(scoring=[{"name": "quality", "scale": "linear", "range": [0, 2 ** 53]}])
    assert "sd: a number above 0" in shell.state("quality", "new", 1, 5e-324, code=1)["error"]


def test_every_problem_is_named_at_once(defined):
    said = defined.state("quality", "nwe", 0.5, 0, "--versus", "odl", code=1)["error"]
    assert all(m in said for m in ("candidate: 'nwe'", "versus: 'odl'", "sd: "))


def test_an_experiment_that_is_not_there(defined):
    assert "no experiment 'exp-9'" in defined.state("quality", "new", 0.5, 0.1, "--experiment", "exp-9", code=2)["error"]


def test_names_with_the_same_parts_are_one_candidate(make_shell):
    shell = make_shell(designer=Pooling)
    shell.define(candidates=[{"name": "old", "base": True}, {"name": "new", "parts": {"prompt": "v2"}},
                             {"name": "same", "parts": {"prompt": "v2"}}])
    said = shell.state("quality", "new", 0.1, 0.1, "--versus", "same", code=1)["error"]
    assert "'same' has the parts of 'new', so the two are one candidate" in said


def test_stating_twice_writes_once(defined):
    first = defined.state()
    again = defined.state("quality", "new", "0.60", 0.1, "--by", "bo")
    assert first["written"] and not again["written"] and again["statement"] == first["statement"]
    assert len(defined.lines) == 1
    assert "says this already" in defined("prior", "state", "--about", "quality", "--candidate", "new", "--value", "0.6",
                                          "--sd", "0.1")


def test_another_statement_about_the_same_holds_beside_it_and_is_named(defined):
    first = defined.state()["statement"]["line"]
    assert defined.state()["beside"] == []
    other = defined.state("quality", "new", 0.7, 0.1)
    assert other["written"] and other["beside"] == [first] and len(defined.statements) == 2
    assert defined.state("quality", "new", 0.1, 0.1, "--versus", "old")["beside"] == []
    assert defined.state("quality", "old", 0.7, 0.1)["beside"] == []
    assert f"It holds beside {first}" in defined("prior", "state", "--about", "quality", "--candidate", "new", "--value",
                                                 "0.8", "--sd", "0.1")


def test_a_statement_taken_out_can_be_stated_again(defined):
    first = defined.state()["statement"]["line"]
    defined.json("prior", "remove", first)
    assert defined.statements == []
    again = defined.state()
    assert again["written"] and again["statement"]["line"] != first and len(defined.statements) == 1


def test_the_lines_are_made_again_when_the_log_moved(defined, monkeypatch):
    log, given, calls = defined.app.log, defined.app.log.append, []

    def append(lines, expect=None):
        calls.append(expect)
        if len(calls) == 1:  # someone else states the same in between
            assert given([{**lines[0], "id": "p-other"}]).ok
        return given(lines, expect)

    monkeypatch.setattr(log, "append", append)
    done = defined.state()
    assert not done["written"] and done["statement"]["line"] == "p-other" and len(calls) == 1
    assert len(defined.lines) == 1


def test_a_log_that_keeps_moving_is_told(defined, monkeypatch):
    from loopmath.contracts.lines import AppendReport

    monkeypatch.setattr(defined.app.log, "append", lambda lines, expect=None: AppendReport(moved=True))
    assert "the log moved 10 times" in defined.state(code=4)["error"]


@pytest.mark.parametrize(("sd", "versus", "runs"), [(0.5, None, 1.0), (0.1, None, 25.0), (0.1, "old", 50.0),
                                                    (1e-300, None, 1e15), (5e-324, None, 1e15), (1e300, None, 0.0)])
def test_what_a_statement_weighs(sd, versus, runs):
    assert state.worth({"about": "quality", "candidate": "new", "versus": versus, "value": 0.5, "sd": sd}) == runs
    assert state.worth({"about": "cost", "candidate": "new", "versus": versus, "value": 0.5, "sd": sd}) is None


def test_it_weighs_as_many_runs_as_it_says(defined):
    """A run weighs 1 / (0.25 + 0) at the widest spread, so `worth` runs weigh what the statement does."""
    said = defined.state("quality", "new", 0.6, 0.2)["statement"]
    assert said["runs"] / 0.25 == pytest.approx(1 / said["sd"] ** 2)


# What a statement does.


def test_it_moves_the_belief_and_counts_as_no_run(defined):
    before = pipeline.look(defined.app, "exp-1")
    defined.state("quality", "new", 0.9, 0.001)
    after = pipeline.look(defined.app, "exp-1")
    assert after.engine.q(["new"])[0] > before.engine.q(["new"])[0] + 0.2
    assert after.engine.support("new") == before.engine.support("new") and after.engine.support("new")["prior_only"]
    assert after.engine.support("new")["own_runs"] == 0
    answer = defined.json("next")
    assert answer["action"] == "run" and answer["stop"] is None
    assert not goals.supported(after.engine, after.experiment, "new")


def test_it_never_gives_a_verdict_alone(shell):
    shell.define(min_runs=1)
    shell.state("quality", "new", 1, 1e-6)
    shell.state("quality", "old", 0, 1e-6)
    assert shell.json("next")["action"] == "run"


def test_taken_out_it_moves_nothing(defined):
    before = pipeline.look(defined.app, "exp-1").engine.q(["new"])
    ident = defined.state()["statement"]["line"]
    assert (pipeline.look(defined.app, "exp-1").engine.q(["new"]) != before).all()
    defined.json("prior", "remove", ident)
    assert (pipeline.look(defined.app, "exp-1").engine.q(["new"]) == before).all()


def test_it_is_in_the_log_and_in_no_other_place(tmp_path, capsys, defined):
    defined.state()
    other = Shell(capsys, tmp_path, "other", log=lambda folders: defined.app.log)
    assert other.statements == defined.statements


def test_text(defined):
    argv = ("prior", "state", "--about", "quality", "--candidate", "new", "--value", "0.6", "--sd", "0.1")
    out = defined(*argv).splitlines()
    assert out[0].endswith(" is written")
    assert out[1] == "quality of new: 0.6, give or take 0.1, on 0 to 1; weighs 25 runs at most"
    assert defined.json(*argv)["schema"] == "loopmath.prior_state/1"
    assert "--candidate" in defined("prior", "state", "--help") and all(
        o in defined("prior", "state", "--help") for o in ("--json", "--home", "--log"))


def test_text_is_in_the_units_of_the_customer(shell):
    shell.define(scoring=ERRORS)
    out = shell("prior", "state", "--about", "quality", "--candidate", "new", "--versus", "old", "--value=-2", "--sd", "1")
    assert "quality of new, minus that of old: -2, give or take 1, on 0 to 10; weighs 50 runs at most of each" in out
    assert shell.json("prior", "show")["statements"][0]["value"] == pytest.approx(0.2)
