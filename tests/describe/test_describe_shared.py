"""What the report must hold that the shared code of `contracts` decides. Each test is expected to fail until the shared
code is changed, and then fails loudly until its mark is taken away. Everything here runs on the fakes, with the
describer alone real."""

import re

import pytest

from loopmath.app import INTERFACES, build
from loopmath.contracts import answers, fakes, pipeline, render, testing
from loopmath.contracts.builders import Plan
from loopmath.contracts.state import run_rows
from loopmath.describe import ThinDescriber


class Kestrel(fakes.FakeEngine):
    """An engine whose name is in no other line of the text."""

    name = "kestrel"


def an_app(*lines, **use):
    """An application whose log holds the definition of an experiment, and some lines."""
    app = build({**dict.fromkeys(INTERFACES, "fake"), "describer": ThinDescriber, **use})
    testing.define(app, testing.a_truth(criteria={"accuracy": 0.0}), Plan())
    assert app.log.append(list(lines)).ok
    return app


def a_run(ident, arm, value=None, **more):
    """A run of an arm on t1 that nobody asked for, with a reading when a value is given."""
    row = testing.a_row(ident, experiment="exp-1", arm=arm, **more)
    return [row] if value is None else [row, testing.a_score(f"s-{ident}", ident, criterion="accuracy", value=value)]


def some(count, word, *given, **more):
    return [line for i in range(count) for line in a_run(f"{word}-{i}", *given, **more)]


def both(app):
    """The report and its text."""
    report = pipeline.describe_answer(app, "exp-1")
    assert not answers.describe_problems(report)
    return report, render(report)


def whole(text):
    """The whole numbers in a text."""
    return {int(n) for n in re.findall(r"(?<![\w.-])\d+(?![\w.])", text)}


FAILED = a_run("bad", "new", 0.0, status="failed")
NOT_ASKED = [*some(2, "good", "new", 0.8), *some(3, "bad", "new", 0.0, status="failed")]
UNLISTED = [*some(7, "x", "stray", 0.5), *some(5, "y", "ghost", status="failed")]


def test_what_the_tests_below_stand_on():
    seen = pipeline.look(an_app(*a_run("good", "new", 0.8), *FAILED), "exp-1")
    assert seen.state.counted["good"].used and not seen.state.counted["bad"].used
    seen = pipeline.look(an_app(*NOT_ASKED), "exp-1")
    rows = run_rows(seen.state, seen.scores, seen.design, seen.experiment)
    assert seen.state.count("not asked") == 5 and [r.asked for r in rows] == [False, False]
    report, text = both(an_app(engine=Kestrel))
    assert report["fit"] == {"engine": "kestrel", "kind": "quick"} and "exp-1" in text
    report, _ = both(an_app(*UNLISTED))
    assert {c["name"]: c["not_asked_runs"] for c in report["candidates"] if not c["listed"]} == {"ghost": 5, "stray": 7}


@pytest.mark.xfail(strict=True, reason="contracts: review finding 1")
def test_a_failed_run_changes_no_mean_of_a_criterion():
    alone, _ = both(an_app(*a_run("good", "new", 0.8)))
    report, text = both(an_app(*a_run("good", "new", 0.8), *FAILED))
    assert alone["criteria"] == [{"criterion": "accuracy", "means": {"new": 0.8}}]
    assert report["criteria"] == alone["criteria"]
    assert "criterion   accuracy: new 0.8" in text.splitlines()


@pytest.mark.xfail(strict=True, reason="contracts: review finding 2")
def test_the_runs_nobody_asked_for_are_counted_with_how_many_the_belief_uses():
    report, text = both(an_app(*NOT_ASKED))
    warning, = (w for w in report["warnings"] if w["code"] == "run_not_asked")
    assert {5, 2} <= whole(warning["text"]) and f"warning     {warning['text']}" in text.splitlines()


@pytest.mark.xfail(strict=True, reason="contracts: review finding 3")
def test_the_text_says_which_fit_it_came_from():
    report, text = both(an_app(engine=Kestrel))
    assert all(re.search(rf"\b{word}\b", text) for word in report["fit"].values())


@pytest.mark.xfail(strict=True, reason="contracts: review finding 5")
def test_the_text_holds_the_count_of_runs_of_each_candidate_that_is_not_listed():
    report, text = both(an_app(*UNLISTED))
    for one in report["candidates"]:
        if not one["listed"]:
            assert one["not_asked_runs"] in whole(about(text, one["name"])), one["name"]


def about(text, name):
    """The lines of the text about one candidate, without the warnings."""
    out, inside = [], False
    for line in text.splitlines():
        if not line.startswith("  "):
            inside = line.split()[:2] == ["candidate", name]
        if inside or line.strip().startswith(f"{name}:"):
            out.append(line)
    return "\n".join(out)
