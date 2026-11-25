"""The command `describe`, as text and as JSON, on the fakes with the describer alone real."""

import json

import pytest

from loopmath import cmd
from loopmath.app import INTERFACES, build
from loopmath.contracts import DESCRIBE_SCHEMA, answers, builders, pipeline, render, testing
from loopmath.contracts.builders import Plan
from loopmath.describe import FullDescriber
from loopmath.describe.text import more


class Shell:
    """Runs `describe` in this process and reads what it prints."""

    def __init__(self, app, capsys):
        self.app, self.capsys = app, capsys

    def __call__(self, *argv, code=0):
        self.capsys.readouterr()
        try:
            got = cmd.main(["describe", *argv], self.app)
        except SystemExit as exc:
            got = exc.code
        out = self.capsys.readouterr()
        assert got == code, (argv, got, out.out, out.err)
        self.err = out.err
        return out.out

    def json(self, *argv):
        report = json.loads(self(*argv, "--json"))
        assert report["schema"] == DESCRIBE_SCHEMA and not answers.describe_problems(report)
        return report


@pytest.fixture
def shell(capsys, tmp_path):
    return Shell(build({**dict.fromkeys(INTERFACES, "fake"), "describer": FullDescriber}, home=tmp_path / "home"),
                 capsys)


@pytest.fixture
def full(shell):
    """A log with everything in it that the report can show."""
    truth = testing.a_truth(criteria={"tone": 0.05, "facts": -0.05}, no_usd=0.3, failed=0.1,
                            tasks={"t1": -0.1, "t2": 0.0, "t3": 0.1, "t4": 0.05})
    for name, quality, cost, parts in (("worse", 0.45, 1.0, {"prompt": "v3"}), ("free", 0.5, 0.0, {"tool": "on"}),
                                       ("unpriced", 0.55, None, {"tool": "off"})):
        truth = builders.with_arm(truth, name, quality=quality, usd=cost, parts=parts)
    plan = Plan(blocks=2, held_back=("t4",), budget={"runs": 90, "usd": 400.0})
    log = shell.app.log
    assert builders.build_log(truth, plan, 1).put(log).ok
    assert log.append([testing.a_row("x-1", experiment="exp-1", arm="stray", cost={"usd": 3.0}),
                       testing.a_score("x-s", "x-1"), testing.a_row("x-2", experiment="exp-1", arm="ghost",
                                                                    status="failed"),
                       testing.a_row("alone"), testing.a_score("waits", "no-run")]).ok
    answer = pipeline.next_answer(shell.app, plan.id)
    assert log.append([answers.act_line("keep", answer, by="ana", at=testing.AT, now=answer["as_of"])]).ok
    return shell


def words(text):
    """The text as pairs of a label and the rest, in order. A line of a candidate has its name before its label."""
    out, over = [], ""
    for line in text.splitlines():
        head, _, rest = line.strip().partition(" ")
        if not line.startswith("  "):
            over = f"{rest.split()[0]} " if head == "candidate" else ""
        out.append((head if not line.startswith("  ") else over + head, rest.strip()))
    return out


def num(value):
    return "unknown" if value is None else f"{value:.3g}"


def usd(value):
    return "unknown" if value is None else f"{value:,.4g} USD"


def ranged(held, show):
    return "unknown" if held is None else f"{show(held['mean'])} ({show(held['lo'])} to {show(held['hi'])})"


def test_the_text_and_the_json_hold_the_same_numbers(full):
    text, report = full("--experiment", "exp-1"), full.json("--experiment", "exp-1")
    assert text == render(report) + more(report)
    held = words(render(report))
    for one in report["candidates"]:
        name = one["name"]
        assert dict(held)[f"{name} quality"] == ranged(one["quality"], num)
        assert dict(held)[f"{name} cost"] == ranged(one["cost_usd"], usd)
        assert dict(held)[f"{name} sure"] == \
            ("the base, which the others are held against" if one["base"] else num(one["sure"]))
    assert [rest for label, rest in held if label == "task"] == [
        f"{t['task']}: " + ("held back, no numbers" if t["means"] is None else
                            ", ".join(f"{n} {num(m)}" for n, m in sorted(t["means"].items()))) for t in report["tasks"]]
    assert [rest for label, rest in held if label == "criterion"] == [
        f"{c['criterion']}: " + ", ".join(f"{n} {num(m)}" for n, m in sorted(c["means"].items()))
        for c in report["criteria"]]
    assert [rest for label, rest in held if label == "lost"] == [
        f"{w['candidate']} by {num(w['lost'])} on {w['by']} {w['where']}" for w in report["lost_where"]]
    assert [rest for label, rest in held if label == "part"] == [
        f"{p['part']}={p['value']}: {num(p['effect'])} ({num(p['lo'])} to {num(p['hi'])})" for p in report["parts"]]
    assert [rest for label, rest in held if label == "decision"] == [
        f"{d['id']}: {d['did']} by {d['by']}" + (", against the answer" if d["against"] else "")
        for d in report["decisions"]]
    assert [rest for label, rest in held if label == "warning"] == [w["text"] for w in report["warnings"]]
    for name, counts in report["rests_on"]["candidates"].items():
        assert f"  {name}: {counts['own_runs']} runs of its own ({counts['priced_runs']} with dollars" in text
    spent, budget = report["spent"], report["budget"]
    assert dict(held)["spent"].startswith(f"{usd(spent['runs_usd'])} on runs, {usd(spent['judging_usd'])} on judging")
    assert f"{spent['unknown']} runs with unknown dollars" in dict(held)["spent"]
    assert dict(held)["left"] == f"{budget['runs_left']} of {budget['runs']} runs, {usd(budget['usd_left'])}"
    assert dict(held)["answer"] == report["id"]


def test_the_log_of_that_test_has_everything_in_it(full):
    report = full.json("--experiment", "exp-1")
    assert all(report[m] for m in ("candidates", "tasks", "criteria", "lost_where", "parts", "decisions", "warnings"))
    costs = {c["name"]: c["cost_usd"] for c in report["candidates"]}
    assert costs["unpriced"] is costs["stray"] is costs["ghost"] is None and costs["free"]["mean"] == 0
    assert [c["name"] for c in report["candidates"] if not c["listed"]] == ["ghost", "stray"]
    assert [t["task"] for t in report["tasks"] if t["held_back"]] == ["t4"]


def test_an_unknown_cost_is_null_in_the_json_and_unknown_in_the_text(full):
    text, report = words(full("--experiment", "exp-1")), full.json("--experiment", "exp-1")
    null = {c["name"] for c in report["candidates"] if c["cost_usd"] is None}
    assert null == {"unpriced", "stray", "ghost"}
    assert {label.split()[0] for label, rest in text if label.endswith(" cost") and rest == "unknown"} == null
    assert dict(text)["free cost"].startswith("0 USD")


def test_what_is_not_listed_and_what_is_held_back_is_marked_in_both(full):
    text, report = full("--experiment", "exp-1"), full.json("--experiment", "exp-1")
    for name in ("stray", "ghost"):
        assert f"candidate   {name} (not listed)" in text.splitlines()
    assert "task        t4: held back, no numbers" in text.splitlines()
    assert next(t for t in report["tasks"] if t["task"] == "t4")["means"] is None


def test_with_no_experiment_it_is_about_everything(full):
    testing.define(full.app, testing.a_truth(), Plan(id="exp-2"))
    text, report = full(), full.json()
    assert text == render(report) + more(report) and text.startswith("experiment  everything in the log\n")
    for one in report["numbers"]["experiments"]:
        assert f"holds       experiment {one['id']}: {one['runs']} runs" in text.splitlines()
    assert [e["id"] for e in report["numbers"]["experiments"]] == ["exp-1", "exp-2"]
    assert f"holds       {report['numbers']['runs']} runs that name no experiment;" in text
    assert report["numbers"]["runs"] == 1
    assert "score 'waits' is waiting for run 'no-run'" in text


def test_on_an_empty_log_it_says_so_and_does_not_fail(shell):
    assert "everything in the log" in shell()
    numbers = shell.json()["numbers"]
    assert (numbers["experiments"], numbers["runs"], numbers["was_right"]["decisions"]) == ([], 0, [])


def test_an_experiment_that_is_not_there_is_refused_with_the_near_one(full):
    assert full("--experiment", "exp-11", code=2) == ""
    assert "'exp-11'" in full.err and "exp-1" in full.err.replace("exp-11", "")


def test_asking_twice_gives_the_same_bytes(full):
    assert full("--experiment", "exp-1", "--json") == full("--experiment", "exp-1", "--json")
    assert full("--experiment", "exp-1") == full("--experiment", "exp-1")


def test_a_thin_engine_is_enough_for_the_command(capsys, tmp_path):
    from loopmath.contracts import fakes

    app = build({**dict.fromkeys(INTERFACES, "fake"), "describer": FullDescriber,
                 "engine": testing.thin(fakes.FakeEngine)}, home=tmp_path / "home")
    assert builders.build_log(testing.a_truth(), Plan(blocks=2), 1).put(app.log).ok
    shell = Shell(app, capsys)
    assert shell.json("--experiment", "exp-1")["parts"] == []
    assert "part " not in shell("--experiment", "exp-1")
